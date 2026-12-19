"""Train a known-species head and turn its output into open-set predictions."""

from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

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


class KNNOpenSetStub:
    """Local fallback used only until Laptop 1's shared OpenSetModel is available."""

    def __init__(self) -> None:
        self.train: Optional[np.ndarray] = None
        self.threshold: float = 0.5

    def fit(
        self, train_emb: np.ndarray, train_labels: Sequence[str],
        val_known_emb: np.ndarray, val_unknown_emb: np.ndarray,
    ) -> "KNNOpenSetStub":
        del train_labels
        self.train = self._normalize(train_emb)
        known = self._distances(val_known_emb)
        unknown = self._distances(val_unknown_emb)
        if len(known):
            self.threshold = float(np.quantile(known, 0.95))
        if len(unknown) and len(known):
            # Keep the calibrated known-class operating point; unknown data is
            # used only to ensure the score has a usable range.
            self.threshold = max(self.threshold, float(np.quantile(known, 0.90)))
        return self

    @staticmethod
    def _normalize(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32)
        return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)

    def _distances(self, values: np.ndarray) -> np.ndarray:
        if self.train is None or len(self.train) == 0:
            return np.ones(len(values), dtype=np.float32)
        similarities = self._normalize(values) @ self.train.T
        k = min(10, similarities.shape[1])
        return 1.0 - np.partition(similarities, -k, axis=1)[:, -k:].mean(axis=1)

    def score(self, emb: np.ndarray, logits: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        del logits
        distance = self._distances(emb)
        scale = max(float(np.std(distance)), 1e-6)
        combined = 1.0 / (1.0 + np.exp(-np.clip((distance - self.threshold) / scale, -30, 30)))
        zeros = np.zeros_like(combined)
        return {
            "knn": distance.astype(np.float32),
            "maha": zeros.copy(),
            "energy": zeros.copy(),
            "msp": zeros.copy(),
            "combined": combined.astype(np.float32),
        }

    def decide(self, emb: np.ndarray, noise_prob: np.ndarray, quality: np.ndarray) -> np.ndarray:
        scores = self.score(emb)["combined"]
        return np.asarray([
            "noise" if noise >= 0.8 else
            "ambiguous" if q < 0.25 else
            "possible_novel" if score >= 0.5 else "known"
            for score, noise, q in zip(scores, noise_prob, quality)
        ])


def _load_shared_model() -> Optional[Any]:
    """Use Laptop 1's implementation if this checkout provides it."""
    openset = import_module("src.openset")
    model_class = getattr(openset, "OpenSetModel", None)
    if model_class is None:
        return None
    return model_class()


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


def predict_images(
    rows: List[Dict[str, Any]],
    embeddings: np.ndarray,
    taxonomy_predictions: List[Dict[str, Any]],
    backbone: str = "bioclip",
    top_k: int = 5,
    quality_threshold: float = 0.25,
    noise_threshold: float = 0.8,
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
        model = _load_shared_model() or KNNOpenSetStub()
        head_info = {
            "backbone": backbone,
            "temperature": temperature,
            "known_classes": [str(label) for label in class_names],
            "open_set_implementation": "shared" if not isinstance(model, KNNOpenSetStub) else "knn_stub",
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
        )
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
            }, model_path)
    open_scores = model.score(normalized, logits=logits)
    combined = np.clip(np.asarray(open_scores["combined"], dtype=float), 0.0, 1.0)
    quality = np.asarray([float(row.get("quality") or 0.0) for row in rows])
    noise = np.asarray([float(item.get("empty_scene_prob") or 0.0) for item in taxonomy_predictions])
    decided = np.asarray(model.decide(normalized, noise, quality))
    class_probabilities = _softmax(logits, temperature)
    class_probabilities = class_probabilities[:, :len(class_names)]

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
        if quality[index] < quality_threshold:
            verdict = "ambiguous"
        elif noise[index] >= noise_threshold:
            verdict = "noise"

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
