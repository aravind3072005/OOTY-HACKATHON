"""Shared, bounded priority formula for cluster and event review queues."""

from __future__ import annotations


def priority_score(
    novelty: float,
    cluster_coherence: float,
    recurrence: float,
    ecological_anomaly: float,
    quality: float,
    artefact_penalty: float,
) -> float:
    """Combine interpretable [0,1] inputs using fixed weights and an artifact penalty.

    Weights: novelty .25, coherence .15, recurrence .15, ecological anomaly .15,
    quality .15, then subtract artifact penalty at .15. The final score is clipped.
    """
    values = (novelty, cluster_coherence, recurrence, ecological_anomaly, quality, artefact_penalty)
    if any(not 0.0 <= float(value) <= 1.0 for value in values):
        raise ValueError("Priority inputs must all be between 0 and 1.")
    score = (
        0.25 * novelty
        + 0.15 * cluster_coherence
        + 0.15 * recurrence
        + 0.15 * ecological_anomaly
        + 0.15 * quality
        - 0.15 * artefact_penalty
    )
    return float(min(1.0, max(0.0, score)))


if __name__ == "__main__":
    print(priority_score(0.8, 0.7, 0.3, 0.6, 0.9, 0.1))
