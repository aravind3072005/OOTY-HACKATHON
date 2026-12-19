"""Fit a one-vs-rest species classifier that can score overlapping calls."""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score


class SpeciesHead:
    """One-vs-rest logistic heads with validation-fitted temperature scaling."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.encoder = LabelEncoder()
        self.model = OneVsRestClassifier(
            LogisticRegression(
                max_iter=1000, random_state=seed, class_weight="balanced"
            )
        )
        self.temperature = 1.0
        self.multi_label_threshold = 0.5

    def _targets(self, labels: Iterable) -> np.ndarray:
        target = np.zeros((len(labels), len(self.encoder.classes_)), dtype=np.float32)
        for row, value in enumerate(labels):
            names = [value] if isinstance(value, str) else list(value)
            for name in names:
                target[row, self.encoder.transform([str(name)])[0]] = 1.0
        return target

    def fit(
        self,
        emb: np.ndarray,
        labels: np.ndarray,
        val_emb: np.ndarray | None = None,
        val_labels: np.ndarray | None = None,
    ) -> "SpeciesHead":
        """Fit only training classes and calibrate probabilities on val_known."""
        label_rows = list(labels)
        flattened = sorted({
            str(name)
            for value in label_rows
            for name in ([value] if isinstance(value, str) else list(value))
        })
        if len(flattened) < 2:
            raise ValueError("Species head training requires at least two classes")
        self.encoder.fit(flattened)
        target_matrix = self._targets(label_rows)
        self.model.fit(np.asarray(emb, dtype=np.float32), target_matrix)

        if val_emb is not None and val_labels is not None:
            validation_labels = list(val_labels)
            validation_target = self._targets(validation_labels)
            logits = self._raw_logits(np.asarray(val_emb, dtype=np.float32))

            def binary_cross_entropy(log_temperature: float) -> float:
                temperature = np.exp(log_temperature)
                probabilities = expit(logits / temperature)
                probabilities = np.clip(probabilities, 1e-8, 1 - 1e-8)
                return float(-np.mean(
                    validation_target * np.log(probabilities)
                    + (1 - validation_target) * np.log(1 - probabilities)
                ))

            if len(validation_labels):
                result = minimize_scalar(
                    binary_cross_entropy, bounds=(-3.0, 3.0), method="bounded"
                )
                self.temperature = float(np.exp(result.x))
                calibrated = expit(logits / self.temperature)
                candidates = np.unique(np.concatenate([
                    calibrated.ravel(), np.array([0.5])
                ]))
                f1_values = [
                    f1_score(
                        validation_target.ravel(),
                        calibrated.ravel() >= threshold,
                        zero_division=0,
                    )
                    for threshold in candidates
                ]
                best_f1 = max(f1_values)
                best_index = max(
                    i for i, score in enumerate(f1_values) if score == best_f1
                )
                self.multi_label_threshold = float(candidates[best_index])
        return self

    def _raw_logits(self, emb: np.ndarray) -> np.ndarray:
        logits = np.asarray(self.model.decision_function(emb), dtype=np.float32)
        if logits.ndim == 1:
            logits = np.column_stack([-0.5 * logits, 0.5 * logits])
        return logits

    def predict_logits(self, emb: np.ndarray) -> np.ndarray:
        """Return calibrated one-vs-rest logits for novelty energy/MSP scores."""
        return self._raw_logits(np.asarray(emb, dtype=np.float32)) / max(
            self.temperature, 1e-6
        )

    def predict(self, emb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return top species and independent sigmoid probabilities per species."""
        probabilities = expit(self.predict_logits(emb))
        top = np.argmax(probabilities, axis=1)
        names = self.encoder.inverse_transform(top)
        return names, probabilities

    def predict_multi_label(self, emb: np.ndarray) -> list[list[str]]:
        """Return all class labels above the validation-calibrated probability threshold."""
        probabilities = expit(self.predict_logits(emb))
        predicted = []
        for row in probabilities:
            selected = np.flatnonzero(row >= self.multi_label_threshold)
            if selected.size == 0:
                selected = np.array([int(np.argmax(row))])
            predicted.append(self.encoder.inverse_transform(selected).tolist())
        return predicted
