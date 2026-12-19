import numpy as np

from src.vision.hierarchical_novelty import compute_hierarchical_novelty


def test_hierarchical_novelty_high_when_family_confident_but_species_uncertain():
    # Two species in FamilyA (indices 0, 1) and one in FamilyB (index 2).
    # Sample 0: confident in FamilyA (0.45 + 0.45 = 0.90), uncertain at species (max=0.45).
    # Sample 1: confident at species (0.95) in FamilyB.
    probs = np.array([
        [0.45, 0.45, 0.10],
        [0.03, 0.02, 0.95],
    ])
    scores = compute_hierarchical_novelty(probs, ["FamilyA", "FamilyA", "FamilyB"])
    assert abs(scores[0] - 0.90 * (1.0 - 0.45)) < 1e-6
    assert abs(scores[1] - 0.95 * (1.0 - 0.95)) < 1e-6
    assert scores[0] > scores[1]
