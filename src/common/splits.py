"""WHAT: Deterministic class and sample splits. WHY: Unknown species must never leak."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Iterable
import numpy as np
import pandas as pd


def make_splits(labels: Iterable[str | None], seed: int = 42,
                unknown_fraction: float = 0.25) -> Dict[str, str]:
    """Create per-observation splits for known classes, unknown classes, and noise.

    The function accepts a manifest-like sequence of labels. Class names are
    sorted so random choices do not depend on input folder ordering.
    """
    rng = np.random.default_rng(seed)
    rows = list(labels)
    species = sorted({str(x) for x in rows if x is not None and str(x) != "noise"})
    unknown_count = max(1, int(round(len(species) * unknown_fraction)))
    rng.shuffle(species)
    test_unknown = set(species[:unknown_count // 2])
    val_unknown = set(species[unknown_count // 2:unknown_count])
    known = set(species[unknown_count:])

    result: Dict[str, str] = {}
    for i, label in enumerate(rows):
        label = None if label is None else str(label)
        if label == "noise":
            noise_idx = [j for j, x in enumerate(rows) if str(x) == "noise"]
            pos = noise_idx.index(i)
            cut1 = int(0.70 * len(noise_idx))
            cut2 = int(0.85 * len(noise_idx))
            result[str(i)] = "train" if pos < cut1 else ("val_known" if pos < cut2 else "test_known")
        elif label in val_unknown:
            result[str(i)] = "val_unknown"
        elif label in test_unknown:
            result[str(i)] = "test_unknown"
        elif label in known:
            indices = [j for j, x in enumerate(rows) if str(x) == label]
            pos = indices.index(i)
            cut1 = int(0.70 * len(indices))
            cut2 = int(0.85 * len(indices))
            result[str(i)] = "train" if pos < cut1 else ("val_known" if pos < cut2 else "test_known")
        else:
            result[str(i)] = "val_unknown"
    return result


def split_manifest(frame: pd.DataFrame, modality: str, seed: int = 42,
                   unknown_fraction: float = 0.25) -> pd.DataFrame:
    """Attach deterministic split names to an audio/image manifest."""
    if "label" not in frame:
        frame = frame.copy()
        frame["label"] = None
    else:
        frame = frame.copy()
    split_map = make_splits(frame["label"].tolist(), seed, unknown_fraction)
    frame["split"] = [split_map[str(i)] for i in range(len(frame))]
    return frame


def save_splits(frame: pd.DataFrame, modality: str, path: str | Path) -> None:
    """Save splits keyed by obs_id so consumers do not rely on row order."""
    payload = {
        "modality": modality,
        "obs_ids": {str(row.obs_id): str(row.split)
                    for row in frame.itertuples(index=False)},
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _assign_split_map(
    rows: list[str | None],
    known: set[str],
    val_unknown: set[str],
    test_unknown: set[str],
) -> Dict[str, str]:
    """Assign train/val/test splits for known, unknown, and noise rows."""
    class_positions: dict[str, list[int]] = {}
    for idx, raw in enumerate(rows):
        key = "__none__" if raw is None else str(raw)
        class_positions.setdefault(key, []).append(idx)

    result: Dict[str, str] = {}
    for label_key, indices in class_positions.items():
        if label_key == "noise" or label_key in known:
            cut1 = int(0.70 * len(indices))
            cut2 = int(0.85 * len(indices))
            for pos, idx in enumerate(indices):
                result[str(idx)] = (
                    "train" if pos < cut1 else ("val_known" if pos < cut2 else "test_known")
                )
        elif label_key in val_unknown:
            for idx in indices:
                result[str(idx)] = "val_unknown"
        elif label_key in test_unknown:
            for idx in indices:
                result[str(idx)] = "test_unknown"
        else:
            for idx in indices:
                result[str(idx)] = "val_unknown"
    return result


def make_rotation_splits(
    labels: Iterable[str | None],
    k_unknown_test: int = 3,
    val_unknown_count: int = 2,
    repeats: int = 2,
    seed: int = 42,
) -> list[dict]:
    """Generate repeated leave-k-classes-out rotations for open-set evaluation.

    In each repeat, biological species are shuffled deterministically and
    partitioned into disjoint test_unknown folds of size k_unknown_test so every
    species is evaluated as unseen without leaking into training or validation.
    """
    rows = [None if x is None else str(x) for x in labels]
    species = sorted({x for x in rows if x is not None and x != "noise"})
    if k_unknown_test < 1 or val_unknown_count < 1 or repeats < 1:
        raise ValueError("k_unknown_test, val_unknown_count, and repeats must be >= 1")
    if len(species) < k_unknown_test + val_unknown_count + 2:
        raise ValueError(
            f"Need at least {k_unknown_test + val_unknown_count + 2} species "
            f"for rotation splits; found {len(species)}"
        )

    rotations: list[dict] = []
    n_folds = max(1, len(species) // k_unknown_test)
    for repeat_idx in range(repeats):
        rng = np.random.default_rng(seed + repeat_idx)
        shuffled = list(species)
        rng.shuffle(shuffled)
        # Partition into n_folds disjoint groups; extra remainder classes stay in known.
        folds = [
            shuffled[i * k_unknown_test:(i + 1) * k_unknown_test]
            for i in range(n_folds)
        ]
        for fold_idx, test_unk_list in enumerate(folds):
            test_unknown = set(test_unk_list)
            # Pick val_unknown from the remaining species in deterministic cyclic order.
            start = (fold_idx + 1) * k_unknown_test
            ordered_rest = [
                shuffled[(start + offset) % len(shuffled)]
                for offset in range(len(shuffled))
                if shuffled[(start + offset) % len(shuffled)] not in test_unknown
            ]
            val_unknown = set(ordered_rest[:val_unknown_count])
            known = set(ordered_rest[val_unknown_count:])
            rotations.append({
                "rotation": len(rotations),
                "repeat": repeat_idx,
                "fold": fold_idx,
                "test_unknown_classes": sorted(test_unknown),
                "val_unknown_classes": sorted(val_unknown),
                "known_classes": sorted(known),
                "split_map": _assign_split_map(rows, known, val_unknown, test_unknown),
            })
    return rotations


def apply_split_map(frame: pd.DataFrame, split_map: Dict[str, str]) -> pd.DataFrame:
    """Return a copy of frame with the given row-index split_map applied."""
    updated = frame.copy()
    updated["split"] = [split_map[str(i)] for i in range(len(updated))]
    return updated
