"""WHAT: Train known-species and noise classifiers on embeddings."""
from __future__ import annotations
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from scipy.special import expit


class SpeciesHead:
    """Multi-class logistic head with sigmoid probabilities for overlapping calls."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.encoder = LabelEncoder()
        self.model = LogisticRegression(
            max_iter=1000, random_state=seed, class_weight="balanced")
        self.temperature = 1.0

    def fit(self, emb: np.ndarray, labels: np.ndarray,
            val_emb: np.ndarray | None = None,
            val_labels: np.ndarray | None = None) -> "SpeciesHead":
        y = self.encoder.fit_transform(np.asarray(labels).astype(str))
        self.model.fit(np.asarray(emb, dtype=np.float32), y)
        if val_emb is not None and val_labels is not None:
            # Temperature scaling is fit on class probability confidence only.
            logits = self.model.predict_proba(np.asarray(val_emb, dtype=np.float32))
            yv = self.encoder.transform(np.asarray(val_labels).astype(str))
            correct = logits[np.arange(len(yv)), yv]
            confidence = np.clip(correct, 1e-6, 1 - 1e-6)
            self.temperature = float(max(0.05, -np.log((1/confidence).mean()-1)))
        return self

    def predict(self, emb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raw = self.model.predict_proba(np.asarray(emb, dtype=np.float32))
        temperature = max(self.temperature, 1e-3)
        scaled = np.power(raw, 1.0 / temperature)
        scaled /= scaled.sum(axis=1, keepdims=True) + 1e-12
        top = np.argmax(scaled, axis=1)
        names = self.encoder.inverse_transform(top)
        return names, scaled
