"""Combine audio and image predictions into event-level decisions."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.clustering.priority import priority_score


def _json_value(value: Any) -> Any:
    """Parse JSON columns while surfacing malformed contract data."""
    if value is None or value == "":
        return {}
    if isinstance(value, str):
        return json.loads(value)
    return value


def _hour_bin(timestamp: Any) -> Optional[str]:
    """Map ISO timestamps into broad ecological day/night periods."""
    if not timestamp:
        return None
    try:
        hour = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00")).hour
    except ValueError:
        return None
    return "night" if hour < 6 or hour >= 18 else "day"


def _train_context_counts(train_rows: Iterable[Dict[str, Any]]) -> Tuple[Counter, Dict[str, Counter], Counter]:
    """Count habitat/time context globally and by species for smoothed priors."""
    global_counts: Counter = Counter()
    species_counts: Dict[str, Counter] = defaultdict(Counter)
    totals: Counter = Counter()
    for row in train_rows:
        species = row.get("label")
        if not species or row.get("split") not in (None, "train"):
            continue
        habitat = row.get("habitat") or "unknown"
        hour = _hour_bin(row.get("timestamp")) or "unknown"
        context = f"{habitat}|{hour}"
        global_counts[context] += 1
        species_counts[str(species)][context] += 1
        totals[str(species)] += 1
    return global_counts, species_counts, totals


def _plausibility(
    species: Optional[str], observation: Dict[str, Any], global_counts: Counter,
    species_counts: Dict[str, Counter], totals: Counter,
) -> Tuple[float, float]:
    """Return bounded ecological plausibility and a capped Bayesian context multiplier."""
    if not species or not global_counts or species not in species_counts:
        return 0.5, 1.0
    context = f"{observation.get('habitat') or 'unknown'}|{_hour_bin(observation.get('timestamp')) or 'unknown'}"
    contexts = max(len(global_counts), 1)
    global_total = sum(global_counts.values())
    species_total = totals[species]
    conditional = (species_counts[species][context] + 1.0) / (species_total + contexts)
    baseline = (global_counts[context] + 1.0) / (global_total + contexts)
    multiplier = min(2.0, max(0.5, conditional / max(baseline, 1e-12)))
    # Map the multiplier to [0, 1] for the contract field.
    return float((multiplier - 0.5) / 1.5), float(multiplier)


def _taxonomic_conflict(selected: List[Dict[str, Any]]) -> Tuple[bool, str]:
    """Compare biological modalities at the deepest shared lineage rank (order/class)."""
    bio = [
        row for row in selected
        if row.get("verdict") in ("known", "possible_novel")
        and (row.get("top1_species") or row.get("nearest_species"))
    ]
    if len(bio) < 2:
        return False, "single_or_non_bio"
    lineages = [_json_value(row.get("lineage")) for row in bio]
    for rank in ("order", "class"):
        vals = [lin.get(rank) for lin in lineages]
        if all(vals):
            normalized = {str(v).strip().lower() for v in vals}
            return len(normalized) > 1, f"{rank}:{'/'.join(sorted(normalized))}"
    names = {str(row.get("top1_species") or row.get("nearest_species")) for row in bio}
    return len(names) > 1, f"species:{'/'.join(sorted(names))}"


def fuse_events(
    observations: List[Dict[str, Any]],
    train_metadata: Optional[List[Dict[str, Any]]] = None,
    cluster_by_obs: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Confidence-weight available modalities and apply a training-derived context prior."""
    clusters = cluster_by_obs or {}
    global_counts, species_counts, totals = _train_context_counts(train_metadata or [])
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in observations:
        event_id = row.get("event_id")
        if event_id:
            groups[str(event_id)].append(row)
    fused: List[Dict[str, Any]] = []
    for event_id, rows in sorted(groups.items()):
        by_modality: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            modality = str(row.get("modality") or "")
            if modality not in by_modality or float(row.get("confidence") or 0) > float(by_modality[modality].get("confidence") or 0):
                by_modality[modality] = row
        selected = list(by_modality.values())
        if not selected:
            continue
        verdict_weights: Counter = Counter()
        species_weights: Counter = Counter()
        for row in selected:
            confidence = float(row.get("confidence") or 0.0)
            weight = confidence * (0.9 if len(selected) == 1 else 1.0)
            verdict_weights[str(row.get("verdict") or "ambiguous")] += weight
            species = row.get("top1_species") or row.get("nearest_species")
            if species and row.get("verdict") == "known":
                _, multiplier = _plausibility(
                    str(species), row, global_counts, species_counts, totals
                )
                probability = float(row.get("top1_prob") or confidence)
                species_weights[str(species)] += weight * probability * multiplier
        verdict = verdict_weights.most_common(1)[0][0]
        verdict_conflict = len({str(row.get("verdict")) for row in selected}) > 1
        taxon_conflict, taxon_cmp = _taxonomic_conflict(selected)
        conflict = verdict_conflict or taxon_conflict
        species = species_weights.most_common(1)[0][0] if species_weights else None
        if verdict != "known":
            # Do not attach a known species name to a novel/noise/ambiguous event.
            species = None
        lineage_candidates = [row for row in selected if row.get("verdict") == verdict]
        best = max(
            lineage_candidates or selected,
            key=lambda row: float(row.get("confidence") or 0.0),
        )
        dominant = max(selected, key=lambda row: float(row.get("confidence") or 0.0))
        confidence = sum(float(r.get("confidence") or 0.0) for r in selected) / len(selected)
        if len(selected) == 1:
            confidence *= 0.9
        if conflict:
            confidence *= 0.8
        plausibility, _ = _plausibility(
            species, best, global_counts, species_counts, totals
        )
        novelty = max(float(r.get("novelty_score") or 0.0) for r in selected)
        quality = sum(float(r.get("quality") or 0.0) for r in selected) / len(selected)
        linked_clusters = [clusters[r["obs_id"]] for r in selected if r.get("obs_id") in clusters]
        cluster_id = next((c.get("cluster_id") for c in linked_clusters if c.get("cluster_id") is not None), None)
        cluster_coherence = max((float(c.get("coherence") or 0.0) for c in linked_clusters), default=0.0)
        artifact = max((float(c.get("artefact_score") or 0.0) for c in linked_clusters), default=0.0)
        recurrence = min(1.0, len({str(r.get("timestamp", ""))[:10] for r in selected if r.get("timestamp")}) / 3.0)
        eco_anomaly = 1.0 - plausibility
        event_priority = priority_score(
            novelty=novelty,
            cluster_coherence=cluster_coherence,
            recurrence=recurrence,
            ecological_anomaly=eco_anomaly,
            quality=quality,
            artefact_penalty=artifact,
        )
        lineage = _json_value(best.get("lineage"))
        modalities = sorted(by_modality)
        votes_str = ", ".join(f"{k}={v:.2f}" for k, v in verdict_weights.most_common())
        if len(selected) == 1:
            dom_str = (
                f"{dominant.get('modality')} (single modality, 0.9x conf="
                f"{float(dominant.get('confidence') or 0.0):.2f}, qual={float(dominant.get('quality') or 0.0):.2f})"
            )
        else:
            other = [r for r in selected if r is not dominant][0]
            dom_str = (
                f"{dominant.get('modality')} (conf={float(dominant.get('confidence') or 0.0):.2f}, "
                f"qual={float(dominant.get('quality') or 0.0):.2f} vs {other.get('modality')} "
                f"conf={float(other.get('confidence') or 0.0):.2f}, qual={float(other.get('quality') or 0.0):.2f})"
            )
        comps = _json_value(best.get("score_components"))
        comp_str = (
            f"knn={float(comps.get('knn') or 0.0):.2f}, maha={float(comps.get('maha') or 0.0):.2f}, "
            f"energy={float(comps.get('energy') or 0.0):.2f}, msp={float(comps.get('msp') or 0.0):.2f}"
        )
        closest_sp = best.get("top1_species") or best.get("nearest_species") or "none"
        lin_parts = ", ".join(
            f"{r}={lineage[r]}" for r in ("class", "order", "family", "genus") if lineage.get(r)
        ) or "none"
        explanation = (
            f"Verdict={verdict} (votes: {votes_str}; conflict={'yes' if conflict else 'no'} [{taxon_cmp}]); "
            f"dominant={dom_str}; novelty={novelty:.2f} ({comp_str}); "
            f"closest_taxon={closest_sp} ({lin_parts}); "
            f"priority={event_priority:.2f} [novelty={novelty:.2f}, coherence={cluster_coherence:.2f}, "
            f"recurrence={recurrence:.2f}, eco_anomaly={eco_anomaly:.2f}, quality={quality:.2f}, "
            f"artefact_penalty={artifact:.2f}]."
        )
        fused.append({
            "event_id": event_id,
            "verdict": verdict,
            "confidence": float(min(1.0, max(0.0, confidence))),
            "modalities_present": json.dumps(modalities),
            "conflict_flag": bool(conflict),
            "ecological_plausibility": float(plausibility),
            "species": species,
            "lineage": json.dumps(lineage, sort_keys=True),
            "cluster_id": cluster_id,
            "artefact_flag": bool(artifact >= 0.5),
            "priority_score": event_priority,
            "explanation": explanation,
        })
    return fused


if __name__ == "__main__":
    print("Call fuse_events(prediction_rows, training_manifest_rows) to combine modalities.")
