"""Fit and apply validation-calibrated open-set scores for audio embeddings."""
from __future__ import annotations

from pathlib import Path
import pickle

import numpy as np
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import f1_score


def l2(emb: np.ndarray) -> np.ndarray:
    """L2-normalize embedding rows before all distance calculations."""
    values = np.asarray(emb, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("embeddings must be a finite two-dimensional array")
    return values / (np.linalg.norm(values, axis=1, keepdims=True) + 1e-12)


class OpenSetModel:
    """Combine kNN, shared-covariance Mahalanobis, energy, and MSP scores."""

    def __init__(
        self,
        k_neighbors: int = 10,
        seed: int = 42,
        target_tpr: float = 0.95,
        noise_threshold: float = 0.5,
        quality_threshold: float = 0.35,
    ):
        if not 0 < target_tpr < 1:
            raise ValueError("target_tpr must be between zero and one")
        self.k_neighbors = k_neighbors
        self.seed = seed
        self.target_tpr = target_tpr
        self.noise_threshold = noise_threshold
        self.quality_threshold = quality_threshold
        self.labels = None
        self.knn = None
        self.classes = None
        self.centroids = None
        self.shared_cov_inv = None
        self.component_min = None
        self.component_max = None
        self.combiner = None
        self.lower_threshold = 0.5
        self.upper_threshold = 0.75

    def fit(
        self,
        train_emb,
        train_labels,
        val_known_emb,
        val_unknown_emb,
        val_known_logits=None,
        val_unknown_logits=None,
    ) -> "OpenSetModel":
        """Fit class geometry and a novelty combiner using validation only."""
        x = l2(train_emb)
        y = np.asarray(train_labels).astype(str)
        if len(x) != len(y) or len(y) == 0:
            raise ValueError("train_emb and train_labels must have equal non-zero length")
        self.labels = y
        self.classes = np.unique(y)
        self.knn = NearestNeighbors(
            n_neighbors=min(self.k_neighbors, len(x)), metric="euclidean"
        ).fit(x)
        self.centroids = np.vstack([x[y == label].mean(axis=0) for label in self.classes])
        residuals = np.vstack([
            x[y == label] - x[y == label].mean(axis=0) for label in self.classes
        ])
        # A diagonal shared covariance keeps Mahalanobis scoring tractable for
        # 2,048-dimensional PANNs vectors while still modeling pooled variance.
        pooled_variance = np.var(residuals, axis=0, ddof=1)
        self.shared_cov_inv = 1.0 / np.maximum(pooled_variance, 1e-5)

        known_x = l2(val_known_emb)
        unknown_x = l2(val_unknown_emb)
        if len(known_x) == 0 or len(unknown_x) == 0:
            raise ValueError("validation must contain known and unknown observations")
        known_logits = self._optional_logits(val_known_logits, len(known_x))
        unknown_logits = self._optional_logits(val_unknown_logits, len(unknown_x))
        raw_known = self._unscaled_scores(known_x, known_logits)
        raw_unknown = self._unscaled_scores(unknown_x, unknown_logits)
        raw_validation = np.vstack([raw_known, raw_unknown])
        validation_labels = np.concatenate([
            np.zeros(len(raw_known), dtype=int),
            np.ones(len(raw_unknown), dtype=int),
        ])

        # Fit fixed component ranges on validation data. Test batches never set
        # their own scale, so a score does not change with its batch companions.
        self.component_min = np.percentile(raw_validation, 5, axis=0)
        self.component_max = np.percentile(raw_validation, 95, axis=0)
        scaled_validation = self._scale(raw_validation)

        self.combiner = LogisticRegression(
            class_weight="balanced",
            random_state=self.seed,
            max_iter=1000,
        )
        self.combiner.fit(scaled_validation, validation_labels)

        # Out-of-fold validation probabilities reduce threshold overfitting.
        class_counts = np.bincount(validation_labels, minlength=2)
        folds = min(5, int(class_counts.min()))
        if folds >= 2:
            cross_validation = StratifiedKFold(
                n_splits=folds, shuffle=True, random_state=self.seed
            )
            validation_novelty = cross_val_predict(
                LogisticRegression(
                    class_weight="balanced", random_state=self.seed, max_iter=1000
                ),
                scaled_validation,
                validation_labels,
                cv=cross_validation,
                method="predict_proba",
            )[:, 1]
        else:
            validation_novelty = self.combiner.predict_proba(scaled_validation)[:, 1]

        known_novelty = validation_novelty[validation_labels == 0]
        self.lower_threshold = float(np.quantile(
            known_novelty, self.target_tpr
        ))
        candidates = np.unique(np.concatenate([
            validation_novelty, np.array([0.0, 1.0])
        ]))
        f1_by_threshold = [
            f1_score(
                validation_labels,
                validation_novelty >= threshold,
                zero_division=0,
            )
            for threshold in candidates
        ]
        best_f1 = max(f1_by_threshold)
        best_threshold = max(
            float(threshold)
            for threshold, score in zip(candidates, f1_by_threshold)
            if score == best_f1
        )
        self.upper_threshold = max(self.lower_threshold, best_threshold)
        return self

    @staticmethod
    def _optional_logits(logits, expected_rows: int):
        if logits is None:
            return None
        values = np.asarray(logits, dtype=np.float32)
        if values.ndim != 2 or values.shape[0] != expected_rows:
            raise ValueError("logits must be a 2D array aligned with embeddings")
        return values

    def _unscaled_scores(self, emb: np.ndarray, logits=None) -> np.ndarray:
        distances, _ = self.knn.kneighbors(emb)
        knn = distances.mean(axis=1)
        delta = emb[:, None, :] - self.centroids[None, :, :]
        squared_maha = np.sum(
            delta * delta * self.shared_cov_inv[None, None, :], axis=2
        )
        squared_maha = np.maximum(squared_maha, 0.0)
        maha = np.sqrt(np.min(squared_maha, axis=1))
        if logits is None:
            # Class distances provide stable fallback logits, not a feature
            # extractor fallback: all vectors still come from PANNs.
            class_logits = -0.5 * squared_maha
        else:
            if logits.shape[1] != len(self.classes):
                raise ValueError(
                    f"logits have {logits.shape[1]} classes; expected {len(self.classes)}"
                )
            class_logits = logits
        probabilities = softmax(class_logits, axis=1)
        msp = 1.0 - probabilities.max(axis=1)
        energy = -logsumexp(class_logits, axis=1)
        return np.column_stack([knn, maha, energy, msp])

    def _scale(self, raw_scores: np.ndarray) -> np.ndarray:
        width = self.component_max - self.component_min
        scaled = (raw_scores - self.component_min) / (width + 1e-12)
        return np.clip(scaled, 0.0, 1.0)

    def score(self, emb, logits=None) -> dict:
        """Return kNN, Mahalanobis, energy, MSP, and combined novelty arrays."""
        values = l2(emb)
        aligned_logits = self._optional_logits(logits, len(values))
        raw = self._unscaled_scores(values, aligned_logits)
        scaled = self._scale(raw)
        combined = self.combiner.predict_proba(scaled)[:, 1]
        return {
            "knn": scaled[:, 0],
            "maha": scaled[:, 1],
            "energy": scaled[:, 2],
            "msp": scaled[:, 3],
            "combined": np.clip(combined, 0.0, 1.0),
        }

    def decide(self, emb, noise_prob, quality, logits=None) -> np.ndarray:
        """Apply noise, quality, validation-threshold, and ambiguous priorities."""
        score = self.score(emb, logits=logits)["combined"]
        noise_prob = np.asarray(noise_prob, dtype=float)
        quality = np.asarray(quality, dtype=float)
        if noise_prob.shape != score.shape or quality.shape != score.shape:
            raise ValueError("noise_prob and quality must match the embedding rows")
        verdict = np.full(len(score), "ambiguous", dtype=object)
        is_noise = noise_prob >= self.noise_threshold
        verdict[is_noise] = "noise"
        acceptable_quality = quality >= self.quality_threshold
        safe = ~is_noise & acceptable_quality
        verdict[safe & (score >= self.upper_threshold)] = "possible_novel"
        verdict[safe & (score <= self.lower_threshold)] = "known"
        return verdict

    def nearest(self, emb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return nearest known training species and its Euclidean distance."""
        values = l2(emb)
        distance, indices = self.knn.kneighbors(values)
        return self.labels[indices[:, 0]], distance[:, 0]

    def save(self, path: str | Path) -> None:
        """Persist the fitted model for later predictions."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as stream:
            pickle.dump(self, stream)

    @staticmethod
    def load(path: str | Path) -> "OpenSetModel":
        """Load a model saved by :meth:`save`."""
        with Path(path).open("rb") as stream:
            return pickle.load(stream)
