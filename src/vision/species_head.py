"""Train a known-species head and turn its output into open-set predictions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.openset import OpenSetModel

VERDICTS = {"known", "possible_novel", "noise", "ambiguous"}


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Convert logits to stable temperature-scaled class probabilities."""
    scaled = logits / max(float(temperature), 1e-4)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)


def _fit_temperature(logits: np.ndarray, truth: np.ndarray) -> float:
    """Choose a simple temperature by minimizing validation negative log-likelihood."""
    if len(truth) == 0:
        return 1.0
    candidates = np.exp(np.linspace(np.log(0.05), np.log(10.0), 160))
    losses = []
    for temperature in candidates:
        probabilities = _softmax(logits, float(temperature))
        losses.append(float(-np.log(np.maximum(probabilities[np.arange(len(truth)), truth], 1e-12)).mean()))
    return float(candidates[int(np.argmin(losses))])


def load_known_classes(model_path: Path) -> List[str]:
    """Read the fitted class vocabulary so BioCLIP can score unlabeled images."""
    try:
        import joblib
    except ImportError as exc:
        raise ImportError("Loading the saved species vocabulary requires joblib.") from exc
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"Fitted image model does not exist: {model_path}")
    return [str(label) for label in joblib.load(model_path)["class_names"]]


def _serialize(value: Any) -> str:
    """Serialize nested values for the contract's JSON-valued parquet columns."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def compute_hierarchical_novelty(
    class_probabilities: np.ndarray,
    class_families: Sequence[Optional[str]],
) -> np.ndarray:
    """Return P_family_max * (1 - P_species_max), high when family is clear but species is not."""
    probs = np.asarray(class_probabilities, dtype=float)
    if probs.ndim != 2 or probs.shape[1] != len(class_families):
        raise ValueError("class_probabilities columns must align with class_families")
    family_groups: Dict[str, List[int]] = {}
    for idx, fam in enumerate(class_families):
        key = str(fam) if fam else f"__unknown_fam_{idx}"
        family_groups.setdefault(key, []).append(idx)
    family_probs = np.column_stack([
        probs[:, indices].sum(axis=1) for indices in family_groups.values()
    ])
    p_family_max = np.max(family_probs, axis=1)
    p_species_max = np.max(probs, axis=1)
    return np.clip(p_family_max * (1.0 - p_species_max), 0.0, 1.0)


def calibrate_quality_and_noise_thresholds(
    val_quality: np.ndarray,
    val_noise: np.ndarray,
) -> Tuple[float, float]:
    """Choose quality and empty-scene cutoffs from validation observations only."""
    q_cutoff = (
        float(np.clip(np.quantile(val_quality, 0.02), 0.25, 0.65))
        if len(val_quality) > 0
        else 0.35
    )
    n_cutoff = (
        float(np.clip(max(float(np.quantile(val_noise, 0.995)) * 2.0, 0.50), 0.50, 0.85))
        if len(val_noise) > 0
        else 0.50
    )
    return q_cutoff, n_cutoff


def predict_images(
    rows: List[Dict[str, Any]],
    embeddings: np.ndarray,
    taxonomy_predictions: List[Dict[str, Any]],
    backbone: str = "bioclip",
    top_k: int = 5,
    quality_threshold: Optional[float] = None,
    noise_threshold: Optional[float] = None,
    model_path: Optional[Path] = None,
    taxonomy_by_label: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Fit on train only or load that fitted head for unlabelled observations."""
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import LabelEncoder
    except ImportError as exc:
        raise ImportError("Species head requires scikit-learn.") from exc
    if len(rows) != len(embeddings) or len(rows) != len(taxonomy_predictions):
        raise ValueError("Manifest, embeddings, and taxonomy predictions must have equal lengths.")

    is_unlabeled = not any(row.get("label") for row in rows)
    train_idx = [i for i, row in enumerate(rows) if row.get("split") == "train" and row.get("label")]
    val_idx = [i for i, row in enumerate(rows) if row.get("split") == "val_known" and row.get("label")]
    unknown_val_idx = [i for i, row in enumerate(rows) if row.get("split") == "val_unknown"]
    normalized = np.asarray(embeddings, dtype=np.float32)
    normalized /= np.maximum(np.linalg.norm(normalized, axis=1, keepdims=True), 1e-12)
    if is_unlabeled:
        if model_path is None or not Path(model_path).is_file():
            raise FileNotFoundError(
                "Unlabeled inference needs a fitted model; run labeled mode first or supply its model path."
            )
        try:
            import joblib
            bundle = joblib.load(model_path)
        except ImportError as exc:
            raise ImportError("Loading a saved species head requires joblib.") from exc
        classifier = bundle["classifier"]
        class_names = np.asarray(bundle["class_names"])
        temperature = float(bundle["temperature"])
        model = bundle["open_set"]
        head_info = dict(bundle.get("head_info", {}))
        if head_info.get("backbone") and head_info["backbone"] != backbone:
            raise ValueError(
                f"Saved head uses {head_info['backbone']}, but inference requested {backbone}."
            )
        if normalized.shape[1] != int(classifier.n_features_in_):
            raise ValueError("Inference embedding dimension does not match the saved species head.")
        quality_threshold = float(head_info.get("quality_threshold", getattr(model, "quality_threshold", 0.35)))
        noise_threshold = float(head_info.get("noise_threshold", getattr(model, "noise_threshold", 0.50)))
        weight_hier = float(bundle.get("weight_hier", 0.0))
        ref_hier = bundle.get("ref_hier")
        novelty_cutoff = bundle.get("novelty_cutoff")
        class_families = bundle.get("class_families")
    else:
        if not train_idx:
            raise ValueError("Labeled mode needs training observations; use class folders or a label CSV.")
        encoder = LabelEncoder()
        train_labels = [str(rows[i]["label"]) for i in train_idx]
        encoder.fit(sorted(set(train_labels)))
        if len(encoder.classes_) < 2:
            raise ValueError("At least two known species are required to train the species head.")
        y_train = encoder.transform(train_labels)
        classifier = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
        classifier.fit(normalized[train_idx], y_train)
        class_names = np.asarray(encoder.classes_)
        val_logits = classifier.decision_function(normalized[val_idx]) if val_idx else np.empty((0, len(class_names)))
        if val_logits.ndim == 1:
            val_logits = np.column_stack([-val_logits, val_logits])
        temperature = (
            _fit_temperature(
                val_logits,
                LabelEncoder().fit(class_names).transform([str(rows[i]["label"]) for i in val_idx]),
            )
            if val_idx else 1.0
        )
        val_all_idx = val_idx + unknown_val_idx
        val_q = np.asarray([float(rows[i].get("quality") or 0.0) for i in val_all_idx])
        val_n = np.asarray([float(taxonomy_predictions[i].get("empty_scene_prob") or 0.0) for i in val_all_idx])
        auto_q, auto_n = calibrate_quality_and_noise_thresholds(val_q, val_n)
        if quality_threshold is None:
            quality_threshold = auto_q
        if noise_threshold is None:
            noise_threshold = auto_n
        model = OpenSetModel(
            noise_threshold=noise_threshold,
            quality_threshold=quality_threshold,
        )
        head_info = {
            "backbone": backbone,
            "temperature": temperature,
            "known_classes": [str(label) for label in class_names],
            "open_set_implementation": "shared",
            "quality_threshold": float(quality_threshold),
            "noise_threshold": float(noise_threshold),
            "train_observations": len(train_idx),
            "val_known_observations": len(val_idx),
            "val_unknown_observations": len(unknown_val_idx),
        }
    logits = classifier.decision_function(normalized)
    if logits.ndim == 1:
        logits = np.column_stack([-logits, logits])

    if not is_unlabeled:
        model.fit(
            normalized[train_idx],
            np.asarray(train_labels),
            normalized[val_idx],
            normalized[unknown_val_idx],
            val_known_logits=logits[val_idx],
            val_unknown_logits=logits[unknown_val_idx],
        )
    batch_size = 512
    score_parts: Dict[str, List[np.ndarray]] = {
        "knn": [], "maha": [], "energy": [], "msp": [], "combined": [],
    }
    decide_parts: List[np.ndarray] = []
    quality = np.asarray([float(row.get("quality") or 0.0) for row in rows])
    noise = np.asarray([float(item.get("empty_scene_prob") or 0.0) for item in taxonomy_predictions])
    for start in range(0, len(normalized), batch_size):
        end = start + batch_size
        batch_scores = model.score(normalized[start:end], logits=logits[start:end])
        for key in score_parts:
            score_parts[key].append(np.asarray(batch_scores[key], dtype=float))
        decide_parts.append(
            np.asarray(
                model.decide(
                    normalized[start:end],
                    noise[start:end],
                    quality[start:end],
                    logits=logits[start:end],
                )
            )
        )
    open_scores = {key: np.concatenate(parts) for key, parts in score_parts.items()}
    combined = np.clip(open_scores["combined"], 0.0, 1.0)
    decided = np.concatenate(decide_parts)
    class_probabilities = _softmax(logits, temperature)
    class_probabilities = class_probabilities[:, :len(class_names)]

    if not is_unlabeled:
        weight_hier = 0.0
        ref_hier = None
        novelty_cutoff = None
        class_families = (
            [taxonomy_by_label.get(str(c), {}).get("family") for c in class_names]
            if taxonomy_by_label else None
        )
        if class_families and any(class_families) and val_idx and unknown_val_idx:
            from sklearn.metrics import f1_score as _sk_f1
            hier_raw = compute_hierarchical_novelty(class_probabilities, class_families)
            val_all = val_idx + unknown_val_idx
            ref_hier = np.sort(hier_raw[val_all])
            grid = np.linspace(0.0, 1.0, len(ref_hier))
            hier_norm = np.interp(hier_raw, ref_hier, grid)
            val_y = np.concatenate([np.zeros(len(val_idx), dtype=int), np.ones(len(unknown_val_idx), dtype=int)])
            best_f1, best_w, best_cut = -1.0, 0.0, float(model.lower_threshold)
            for w in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
                vk_s = (1.0 - w) * combined[val_idx] + w * hier_norm[val_idx]
                vu_s = (1.0 - w) * combined[unknown_val_idx] + w * hier_norm[unknown_val_idx]
                v_s = np.concatenate([vk_s, vu_s])
                for tpr in (0.98, 0.95, 0.92, 0.90, 0.85, 0.80, 0.75, 0.70):
                    cut = float(np.quantile(vk_s, tpr))
                    f1_v = float(_sk_f1(val_y, (v_s >= cut).astype(int), average="macro", zero_division=0))
                    if f1_v > best_f1:
                        best_f1, best_w, best_cut = f1_v, float(w), cut
            weight_hier, novelty_cutoff = best_w, best_cut
            head_info["weight_hier"] = weight_hier
            head_info["novelty_cutoff"] = novelty_cutoff
        if model_path is not None:
            try:
                import joblib
            except ImportError as exc:
                raise ImportError("Saving a reusable species head requires joblib.") from exc
            Path(model_path).parent.mkdir(parents=True, exist_ok=True)
            joblib.dump({
                "classifier": classifier,
                "class_names": class_names.tolist(),
                "temperature": temperature,
                "open_set": model,
                "head_info": head_info,
                "weight_hier": weight_hier,
                "ref_hier": ref_hier,
                "novelty_cutoff": novelty_cutoff,
                "class_families": class_families,
            }, model_path)

    if weight_hier > 0.0 and ref_hier is not None and class_families is not None and novelty_cutoff is not None:
        hier_raw = compute_hierarchical_novelty(class_probabilities, class_families)
        hier_norm = np.interp(hier_raw, ref_hier, np.linspace(0.0, 1.0, len(ref_hier)))
        combined = np.clip((1.0 - weight_hier) * combined + weight_hier * hier_norm, 0.0, 1.0)
        decided = np.where(
            noise >= noise_threshold,
            "noise",
            np.where(
                quality < quality_threshold,
                "ambiguous",
                np.where(combined >= novelty_cutoff, "possible_novel", "known"),
            ),
        )

    predictions: List[Dict[str, Any]] = []
    taxonomy_by_id = {item["obs_id"]: item for item in taxonomy_predictions}
    known_lineages = taxonomy_by_label or {}
    for index, row in enumerate(rows):
        item = taxonomy_by_id[row["obs_id"]]
        probs = class_probabilities[index]
        order = np.argsort(probs)[::-1][:max(top_k, 1)]
        label = str(class_names[int(order[0])])
        top1_prob = float(probs[order[0]])
        verdict = str(decided[index])
        if verdict not in VERDICTS:
            raise ValueError(f"Open-set model returned unsupported verdict: {verdict!r}")
        if noise[index] >= noise_threshold:
            verdict = "noise"
        elif quality[index] < quality_threshold:
            verdict = "ambiguous"

        lineage = item.get("lineage") or {}
        if verdict == "possible_novel":
            # Novel observations retain their nearest taxonomy suggestion but are
            # never relabeled as a known species.
            nearest_species = item.get("taxon_suggestion")
            top1_species = None
            match_level = next(
                (rank for rank in ("family", "order", "class") if lineage.get(rank)),
                None,
            )
            if match_level:
                explanation = (
                    f"This image is biological-looking, falls outside the known-species "
                    f"boundary, and is closest to {match_level} {lineage[match_level]}."
                )
            else:
                explanation = "This image is biological-looking but falls outside the known-species boundary."
        elif verdict == "noise":
            nearest_species, top1_species = None, None
            match_level = item.get("lineage_match_level")
            explanation = "The image resembles an empty scene or contains no confident animal detection."
        elif verdict == "ambiguous":
            nearest_species, top1_species = label, None
            lineage = known_lineages.get(label, lineage)
            match_level = next(
                (rank for rank in ("genus", "family", "order", "class") if lineage.get(rank)),
                None,
            )
            explanation = "Image quality is too low for a reliable species or novelty decision."
        else:
            nearest_species, top1_species = label, label
            lineage = known_lineages.get(label, lineage)
            match_level = next(
                (rank for rank in ("genus", "family", "order", "class") if lineage.get(rank)),
                None,
            )
            explanation = f"The known-species head most strongly supports {label}."
        components = {
            name: float(np.asarray(open_scores[name])[index])
            for name in ("knn", "maha", "energy", "msp")
        }
        if verdict == "known":
            confidence = top1_prob * (1.0 - combined[index]) * (1.0 - noise[index])
        elif verdict == "possible_novel":
            confidence = combined[index] * (1.0 - noise[index]) * quality[index]
        elif verdict == "noise":
            confidence = noise[index]
        else:
            confidence = 1.0 - quality[index]
        predictions.append({
            "obs_id": row["obs_id"],
            "modality": "image",
            "verdict": verdict,
            "confidence": float(np.clip(confidence, 0.0, 1.0)),
            "top1_species": top1_species,
            "top1_prob": top1_prob,
            "topk": _serialize([
                {"species": str(class_names[int(k)]), "probability": float(probs[k])}
                for k in order
            ]),
            "novelty_score": float(combined[index]),
            "score_components": _serialize(components),
            "noise_prob": float(noise[index]),
            "quality": float(quality[index]),
            "nearest_species": nearest_species,
            "nearest_dist": float(np.asarray(open_scores["knn"])[index]),
            "lineage": _serialize(lineage),
            "lineage_match_level": match_level,
            "explanation": explanation,
        })
    return predictions, head_info


if __name__ == "__main__":
    print("Call predict_images(rows, embeddings, taxonomy_predictions) after embedding.")
