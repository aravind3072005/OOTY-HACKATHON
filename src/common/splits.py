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
