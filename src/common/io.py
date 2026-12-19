"""WHAT: Read and write parquet/NPZ files. WHY: Keep storage behavior consistent."""
from pathlib import Path
from typing import Iterable
import numpy as np
import pandas as pd


def read_parquet(path: str | Path) -> pd.DataFrame:
    """Read a parquet table while preserving missing values."""
    return pd.read_parquet(path)


def write_parquet(frame: pd.DataFrame, path: str | Path) -> None:
    """Write a parquet table, creating parent directories as needed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(target, index=False)


def read_npz(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read embedding ids and the float32 embedding matrix."""
    with np.load(path, allow_pickle=False) as data:
        return data["ids"].astype(str), data["emb"].astype(np.float32)


def write_npz(path: str | Path, ids: Iterable[str], emb: np.ndarray) -> None:
    """Cache embeddings with stable string ids and float32 values."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, ids=np.asarray([str(x) for x in ids], dtype=np.str_),
                        emb=np.asarray(emb, dtype=np.float32))
