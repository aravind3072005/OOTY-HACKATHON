"""WHAT: Open-set and clustering metrics. WHY: One consistent metric implementation."""
from typing import Dict, Iterable
import numpy as np
from sklearn.metrics import (
    auc, average_precision_score, f1_score, roc_auc_score,
    roc_curve, normalized_mutual_info_score,
)
from sklearn.metrics.cluster import contingency_matrix


def novelty_metrics(labels: np.ndarray, novelty: np.ndarray) -> Dict[str, float]:
    """Compute novelty AUROC, AUPR, FPR at 95% known TPR, and recall."""
    y = np.asarray(labels).astype(int)
    s = np.asarray(novelty).astype(float)
    if len(np.unique(y)) < 2:
        return {"novelty_auroc": 0.0, "novelty_aupr": 0.0,
                "fpr_at_95_tpr": 1.0, "unknown_recall": 0.0}
    fpr, tpr, thresholds = roc_curve(y, s)
    target = 0.95
    idx = np.where(tpr >= target)[0]
    fpr95 = float(fpr[idx[0]]) if len(idx) else 1.0
    threshold = thresholds[idx[0]] if len(idx) else -np.inf
    pred_unknown = s >= threshold
    unknown_recall = float(np.mean(pred_unknown[y == 1])) if np.any(y == 1) else 0.0
    return {
        "novelty_auroc": float(roc_auc_score(y, s)),
        "novelty_aupr": float(average_precision_score(y, s)),
        "fpr_at_95_tpr": fpr95,
        "unknown_recall": unknown_recall,
    }


def open_set_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Macro F1 across known and unknown decisions."""
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def purity_and_nmi(true_labels: np.ndarray, cluster_labels: np.ndarray) -> Dict[str, float]:
    """Return clustering purity and normalized mutual information."""
    contingency = contingency_matrix(true_labels, cluster_labels)
    purity = float(np.sum(np.max(contingency, axis=0)) / np.sum(contingency))
    nmi = float(normalized_mutual_info_score(true_labels, cluster_labels))
    return {"cluster_purity": purity, "cluster_nmi": nmi}


def known_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Accuracy for known-class samples."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mask = y_true != "__unknown__"
    return float(np.mean(y_true[mask] == y_pred[mask])) if np.any(mask) else 0.0
