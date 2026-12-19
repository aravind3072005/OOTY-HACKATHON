"""Find recurring novel-looking observations and identify likely field artifacts."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.clustering.priority import priority_score


def _hour(value: Any) -> Optional[str]:
    """Return local hour as a category when timestamp parsing succeeds."""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return f"{parsed.hour:02d}"
    except ValueError:
        return None


def _cluster_labels(features: np.ndarray, min_size: int, seed: int) -> Tuple[np.ndarray, str]:
    """Use UMAP+HDBSCAN when installed, otherwise a documented DBSCAN fallback."""
    if len(features) < min_size:
        return np.full(len(features), -1, dtype=int), "insufficient observations"
    reduced = features
    reducer_name = "normalized embeddings"
    if len(features) > 4:
        try:
            import umap
            neighbors = min(15, len(features) - 1)
            reducer = umap.UMAP(
                n_components=min(10, max(2, min(features.shape[1], len(features) - 2))),
                n_neighbors=neighbors,
                min_dist=0.0,
                metric="cosine",
                random_state=seed,
            )
            reduced = reducer.fit_transform(features)
            reducer_name = "UMAP"
        except ImportError:
            pass
    try:
        import hdbscan
        labels = hdbscan.HDBSCAN(
            min_cluster_size=min_size,
            metric="euclidean",
            allow_single_cluster=len(reduced) <= 20,
            prediction_data=False,
        ).fit_predict(reduced)
        return np.asarray(labels, dtype=int), reducer_name + "+HDBSCAN"
    except ImportError:
        try:
            from sklearn.cluster import DBSCAN
            # The cosine-space fallback radius is intentionally permissive and
            # users should compare its clusters with HDBSCAN once available.
            labels = DBSCAN(eps=0.35, min_samples=min_size, metric="euclidean").fit_predict(reduced)
            return np.asarray(labels, dtype=int), reducer_name + "+DBSCAN fallback"
        except ImportError as exc:
            raise ImportError("Clustering requires scikit-learn, and optionally umap-learn/hdbscan.") from exc


def _dominant_artifact_feature(rows: Sequence[Dict[str, Any]]) -> Tuple[float, Optional[str]]:
    """Return the largest dominant share across recorder, site, hour, and habitat."""
    candidates: List[Tuple[float, str]] = []
    feature_values: Dict[str, List[str]] = {
        "recorder_id": [str(row["recorder_id"]) for row in rows if row.get("recorder_id")],
        "site": [str(row["site"]) for row in rows if row.get("site")],
        "hour": [hour for row in rows if (hour := _hour(row.get("timestamp")))],
        "habitat": [str(row["habitat"]) for row in rows if row.get("habitat")],
    }
    for feature, values in feature_values.items():
        if not values:
            continue
        value, count = Counter(values).most_common(1)[0]
        share = count / len(values)
        candidates.append((share, f"{feature}={value}, {share:.0%}"))
    if not candidates:
        return 0.0, None
    share, description = max(candidates)
    return (share if share >= 0.7 else 0.0), (description if share >= 0.7 else None)


def _cluster_quality(
    labels: np.ndarray, truth: Sequence[Optional[str]]
) -> Dict[str, Optional[float]]:
    """Measure purity and normalized mutual information on labeled test_unknown items."""
    selected = [(int(pred), str(actual)) for pred, actual in zip(labels, truth)
                if pred >= 0 and actual]
    if not selected:
        return {"cluster_purity": None, "cluster_nmi": None}
    pred = np.asarray([item[0] for item in selected])
    actual = np.asarray([item[1] for item in selected])
    purity = 0.0
    for cluster in sorted(set(pred.tolist())):
        members = actual[pred == cluster]
        purity += max(Counter(members.tolist()).values())
    purity /= len(actual)
    try:
        from sklearn.metrics import normalized_mutual_info_score
        nmi = float(normalized_mutual_info_score(actual, pred))
    except ImportError:
        nmi = None
    return {"cluster_purity": float(purity), "cluster_nmi": nmi}


def _ecological_anomaly(
    members: Sequence[Dict[str, Any]], train_metadata: Sequence[Dict[str, Any]]
) -> float:
    """Score rare habitat/day-night contexts using training metadata only."""
    counts: Counter = Counter()
    for row in train_metadata:
        if row.get("split") not in (None, "train"):
            continue
        habitat = row.get("habitat") or "unknown"
        hour = _hour(row.get("timestamp"))
        period = "unknown" if hour is None else ("night" if int(hour) < 6 or int(hour) >= 18 else "day")
        counts[f"{habitat}|{period}"] += 1
    if not counts:
        return 0.5
    total = sum(counts.values())
    context_count = len(counts)
    scores = []
    for row in members:
        habitat = row.get("habitat") or "unknown"
        hour = _hour(row.get("timestamp"))
        period = "unknown" if hour is None else ("night" if int(hour) < 6 or int(hour) >= 18 else "day")
        probability = (counts[f"{habitat}|{period}"] + 1.0) / (total + context_count)
        scores.append(float(np.clip(1.0 - probability * context_count, 0.0, 1.0)))
    return float(np.mean(scores)) if scores else 0.5


def cluster_novel_observations(
    predictions: List[Dict[str, Any]],
    embeddings_by_modality: Mapping[str, Mapping[str, np.ndarray]],
    min_cluster_size: int = 5,
    seed: int = 42,
    train_metadata: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Cluster possible_novel items independently per embedding space.

    Audio and image vectors are not directly comparable, so clustering is kept
    within each modality. Linked event IDs can still be joined during fusion.
    """
    if min_cluster_size < 2:
        raise ValueError("min_cluster_size must be at least 2.")
    rows_by_modality: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in predictions:
        if row.get("verdict") == "possible_novel":
            rows_by_modality[str(row.get("modality") or "")].append(row)

    output: List[Dict[str, Any]] = []
    mapping: Dict[str, Dict[str, Any]] = {}
    metric_parts: Dict[str, Any] = {}
    cluster_counter = 0
    for modality, rows in sorted(rows_by_modality.items()):
        vectors = embeddings_by_modality.get(modality, {})
        included = [row for row in rows if row.get("obs_id") in vectors]
        if not included:
            metric_parts[modality] = {
                "cluster_purity": None, "cluster_nmi": None,
                "algorithm": "no embeddings available",
            }
            continue
        matrix = np.asarray([vectors[row["obs_id"]] for row in included], dtype=np.float32)
        if matrix.ndim != 2 or not np.isfinite(matrix).all():
            raise ValueError(f"{modality} embeddings must be a finite 2D matrix.")
        matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        labels, algorithm = _cluster_labels(matrix, min_cluster_size, seed)
        truth = [
            row.get("label") if row.get("split") == "test_unknown" else None
            for row in included
        ]
        quality = _cluster_quality(labels, truth)
        metric_parts[modality] = dict(quality, algorithm=algorithm)
        for raw_cluster in sorted(set(labels.tolist())):
            if raw_cluster < 0:
                continue
            indices = np.flatnonzero(labels == raw_cluster)
            members = [included[int(i)] for i in indices]
            member_ids = [str(row["obs_id"]) for row in members]
            cluster_counter += 1
            cluster_id = f"{modality}_{cluster_counter:04d}"
            artifact_score, explained_by = _dominant_artifact_feature(members)
            centroid = matrix[indices].mean(axis=0)
            centroid /= max(float(np.linalg.norm(centroid)), 1e-12)
            coherence = float(np.clip(np.dot(matrix[indices], centroid).mean(), 0.0, 1.0))
            novelty = float(np.mean([float(row.get("novelty_score") or 0.0) for row in members]))
            q = float(np.mean([float(row.get("quality") or 0.0) for row in members]))
            dates = {
                str(row.get("timestamp", ""))[:10] for row in members
                if row.get("timestamp")
            }
            recurrence = min(1.0, len(dates) / 3.0)
            priority = priority_score(
                novelty=novelty,
                cluster_coherence=coherence,
                recurrence=recurrence,
                ecological_anomaly=_ecological_anomaly(members, train_metadata or []),
                quality=q,
                artefact_penalty=artifact_score,
            )
            output.append({
                "cluster_id": cluster_id,
                "size": len(members),
                "member_obs_ids": json.dumps(member_ids),
                "modality_mix": json.dumps({modality: len(members)}),
                "explained_by": explained_by,
                "artefact_score": artifact_score,
                "coherence": coherence,
                "priority_score": priority,
            })
            for member in members:
                mapping[str(member["obs_id"])] = {
                    "cluster_id": cluster_id,
                    "coherence": coherence,
                    "artefact_score": artifact_score,
                    "priority_score": priority,
                }
    aggregate_purity = [
        item["cluster_purity"] for item in metric_parts.values()
        if item.get("cluster_purity") is not None
    ]
    aggregate_nmi = [
        item["cluster_nmi"] for item in metric_parts.values()
        if item.get("cluster_nmi") is not None
    ]
    metrics = {
        "cluster_purity": float(np.mean(aggregate_purity)) if aggregate_purity else None,
        "cluster_nmi": float(np.mean(aggregate_nmi)) if aggregate_nmi else None,
        "by_modality": metric_parts,
    }
    return output, mapping, metrics


if __name__ == "__main__":
    print("Call cluster_novel_observations(predictions, embeddings_by_modality).")
