"""WHAT: Implement the Laptop 1 OpenSetModel contract.
WHY: Known, novel, noise, and ambiguous decisions use shared validation rules.
"""
from __future__ import annotations
from pathlib import Path
import json
import pickle
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from scipy.special import softmax, logsumexp


def l2(emb: np.ndarray) -> np.ndarray:
    emb = np.asarray(emb, dtype=np.float32)
    return emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)


class OpenSetModel:
    """Combine kNN, Mahalanobis, energy, and max-softmax novelty signals."""

    def __init__(self, k_neighbors: int = 10, seed: int = 42):
        self.k_neighbors = k_neighbors
        self.seed = seed
        self.labels = None
        self.knn = None
        self.classes = None
        self.centroids = None
        self.shared_cov_inv = None
        self.combiner = None
        self.lower_threshold = 0.5
        self.upper_threshold = 0.75
        self.nearest_species = None

    def fit(self, train_emb, train_labels, val_known_emb, val_unknown_emb) -> "OpenSetModel":
        x = l2(np.asarray(train_emb, dtype=np.float32))
        y = np.asarray(train_labels).astype(str)
        self.labels = y
        self.nearest_species = y
        self.knn = NearestNeighbors(n_neighbors=min(self.k_neighbors, len(x))).fit(x)
        self.classes = np.unique(y)
        self.centroids = np.vstack([x[y == c].mean(axis=0) for c in self.classes])
        residual = np.vstack([x[y == c] - x[y == c].mean(axis=0) for c in self.classes])
        covariance = np.cov(residual.T) if residual.shape[0] > 1 else np.eye(residual.shape[1])
        if covariance.ndim == 0:
            covariance = np.array([[covariance]])
        covariance += np.eye(covariance.shape[0]) * 1e-5
        self.shared_cov_inv = np.linalg.pinv(covariance)

        vk = l2(np.asarray(val_known_emb, dtype=np.float32))
        vu = l2(np.asarray(val_unknown_emb, dtype=np.float32))
        vk_score = self._raw_scores(vk, logits=None)
        vu_score = self._raw_scores(vu, logits=None)
        x_train = np.vstack([vk_score, vu_score])
        y_train = np.concatenate([np.zeros(len(vk)), np.ones(len(vu))])
        self.combiner = LogisticRegression(
            class_weight="balanced", random_state=self.seed, max_iter=1000
        ).fit(x_train, y_train)
        val_known_combined = self.combiner.predict_proba(vk_score)[:, 1]
        val_unknown_combined = self.combiner.predict_proba(vu_score)[:, 1]
        # This lower bound keeps at least 95% of known validation items below it.
        self.lower_threshold = float(np.quantile(val_known_combined, 0.95))
        self.upper_threshold = float(np.quantile(val_unknown_combined, 0.25))
        if self.upper_threshold <= self.lower_threshold:
            self.upper_threshold = max(
                self.lower_threshold + 0.02,
                float(np.quantile(val_unknown_combined, 0.50)),
            )
        return self

    def _raw_scores(self, emb: np.ndarray, logits: np.ndarray | None = None):
        x = l2(emb)
        distances, _ = self.knn.kneighbors(x)
        knn = distances.mean(axis=1)
        deltas = x[:, None, :] - self.centroids[None, :, :]
        maha = np.min(np.einsum(
            "ncd,de,nce->nc", deltas, self.shared_cov_inv, deltas), axis=1)
        maha = np.sqrt(np.maximum(maha, 0.0))
        if logits is None:
            energy = knn
            msp = knn
        else:
            probs = softmax(logits, axis=1)
            msp = 1.0 - probs.max(axis=1)
            energy = -logsumexp(logits, axis=1)
            energy = -energy  # Higher now means more novel.
        def scale(a):
            lo, hi = np.percentile(a, [5, 95])
            return np.clip((a - lo) / (hi - lo + 1e-12), 0.0, 1.0)
        return np.column_stack([scale(knn), scale(maha), scale(energy), scale(msp)])

    def score(self, emb, logits=None) -> dict:
        """Return all per-observation novelty components and learned combined score."""
        x = l2(np.asarray(emb, dtype=np.float32))
        raw = self._raw_scores(x, logits)
        combined = self.combiner.predict_proba(raw)[:, 1]
        combined = np.clip(combined, 0.0, 1.0)
        return {
            "knn": raw[:, 0], "maha": raw[:, 1],
            "energy": raw[:, 2], "msp": raw[:, 3],
            "combined": combined,
        }

    def decide(self, emb, noise_prob, quality) -> np.ndarray:
        """Apply the contract verdict priority: noise, quality, novel, known, ambiguous."""
        score = self.score(emb)["combined"]
        noise_prob = np.asarray(noise_prob)
        quality = np.asarray(quality)
        verdict = np.full(len(score), "ambiguous", dtype=object)
        verdict[(noise_prob >= 0.5)] = "noise"
        low_quality = (quality < 0.35)
        verdict[low_quality & (noise_prob < 0.5)] = "ambiguous"
        safe = ~low_quality & (noise_prob < 0.5)
        verdict[safe & (score >= self.upper_threshold)] = "possible_novel"
        verdict[safe & (score <= self.lower_threshold)] = "known"
        return verdict

    def nearest(self, emb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return nearest known species names and distances."""
        x = l2(np.asarray(emb, dtype=np.float32))
        dist, idx = self.knn.kneighbors(x)
        nearest = np.asarray([self.labels[i] for i in idx[:, 0]])
        return nearest, dist[:, 0]

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> "OpenSetModel":
        with open(path, "rb") as f:
            return pickle.load(f)
