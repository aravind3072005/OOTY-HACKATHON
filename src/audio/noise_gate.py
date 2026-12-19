"""Train and validation-calibrate the biological-versus-noise audio gate."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score


class NoiseGate:
    """Binary logistic noise gate with a threshold selected on validation data."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.model = LogisticRegression(max_iter=1000, random_state=seed)
        self.calibrator = None
        self.threshold = 0.5
        self.validation_f1 = None

    def fit(
        self,
        emb: np.ndarray,
        is_noise: np.ndarray,
        val_emb: np.ndarray | None = None,
        val_is_noise: np.ndarray | None = None,
    ) -> "NoiseGate":
        """Fit on training embeddings, then calibrate probability and F1 threshold."""
        labels = np.asarray(is_noise).astype(int)
        if len(np.unique(labels)) != 2:
            raise ValueError("Noise gate training data must include noise and biological audio")
        self.model.fit(np.asarray(emb, dtype=np.float32), labels)
        if val_emb is not None and val_is_noise is not None:
            validation = np.asarray(val_emb, dtype=np.float32)
            validation_labels = np.asarray(val_is_noise).astype(int)
            if len(np.unique(validation_labels)) != 2:
                raise ValueError("Noise gate validation must include both classes")
            decisions = self.model.decision_function(validation).reshape(-1, 1)
            # Platt scaling corrects the class-prior shift from the training set.
            self.calibrator = LogisticRegression(
                random_state=self.seed, max_iter=1000
            ).fit(decisions, validation_labels)
            probabilities = self._probability_from_decisions(decisions)
            candidates = np.unique(np.concatenate([
                probabilities, np.array([0.0, 0.5, 1.0])
            ]))
            f1_values = [
                f1_score(validation_labels, probabilities >= threshold,
                         zero_division=0)
                for threshold in candidates
            ]
            best_f1 = max(f1_values)
            best_index = max(
                i for i, score in enumerate(f1_values) if score == best_f1
            )
            self.threshold = float(candidates[best_index])
            self.validation_f1 = float(best_f1)
        return self

    def predict_noise_prob(self, emb: np.ndarray) -> np.ndarray:
        values = np.asarray(emb, dtype=np.float32)
        decisions = self.model.decision_function(values).reshape(-1, 1)
        if self.calibrator is not None:
            return self._probability_from_decisions(decisions)
        return self.model.predict_proba(values)[:, list(self.model.classes_).index(1)]

    def _probability_from_decisions(self, decisions: np.ndarray) -> np.ndarray:
        probabilities = self.calibrator.predict_proba(decisions)
        return probabilities[:, list(self.calibrator.classes_).index(1)]
