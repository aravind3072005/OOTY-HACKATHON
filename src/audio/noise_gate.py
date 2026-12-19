"""WHAT: Calibrate an embedding classifier for biological versus noise clips."""
import numpy as np
from sklearn.linear_model import LogisticRegression


class NoiseGate:
    """Binary logistic regression that outputs a calibrated-looking noise probability."""

    def __init__(self, seed: int = 42):
        self.model = LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=seed)

    def fit(self, emb: np.ndarray, is_noise: np.ndarray) -> "NoiseGate":
        self.model.fit(np.asarray(emb, dtype=np.float32),
                       np.asarray(is_noise).astype(int))
        return self

    def predict_noise_prob(self, emb: np.ndarray) -> np.ndarray:
        prob = self.model.predict_proba(np.asarray(emb, dtype=np.float32))
        return prob[:, list(self.model.classes_).index(1)] if 1 in self.model.classes_ else np.zeros(len(emb))
