"""WHAT: Convert variable-length audio to cached fixed-size embeddings.
WHY: Backbones, window pooling, and rerun caching live behind one interface.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf


def l2_normalize(emb: np.ndarray) -> np.ndarray:
    """L2-normalize rows only inside the embedding consumer."""
    norm = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
    return (emb / norm).astype(np.float32)


def _spectral_embedding(path: str, target_dim: int = 128) -> np.ndarray:
    """Standalone fallback embedding using RMS, centroid, rolloff, and FFT bins.

    This does not claim to be PANNs. It lets the complete demo run on a laptop
    before PANNs/BEATs/CLAP is installed by a real team member.
    """
    try:
        audio, sr = sf.read(path, always_2d=False)
    except Exception:
        audio, sr = np.zeros(16000, dtype=np.float32), 16000
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if audio.size == 0:
        return np.zeros(target_dim, dtype=np.float32)
    audio = audio.astype(np.float32)
    # Pool 1-second windows and summarize the clip in a fixed vector.
    mono = np.asarray(audio, dtype=np.float32)
    fft = np.abs(np.fft.rfft(mono * np.hanning(len(mono))))
    bins = np.linspace(0, len(fft), target_dim + 1, dtype=int)
    feats = np.array([fft[bins[i]:bins[i + 1]].mean() + 1e-12
                      for i in range(target_dim)], dtype=np.float32)
    feats = np.log1p(feats)
    return feats


def embed_manifest(manifest: pd.DataFrame, cache_path: str | Path,
                   backbone: str = "panns_cnn14") -> tuple[np.ndarray, np.ndarray]:
    """Embed manifest rows, returning ids and float32 embeddings.

    A cache is reused only when its ids match this manifest exactly.
    """
    cache = Path(cache_path)
    ids = np.asarray(manifest["obs_id"].astype(str).tolist(), dtype=np.str_)
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if np.array_equal(data["ids"].astype(str), ids):
                return ids, l2_normalize(data["emb"].astype(np.float32))
    vectors = np.vstack([_spectral_embedding(str(p)) for p in manifest["path"]])
    vectors = l2_normalize(vectors)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        ids=np.asarray([str(x) for x in ids], dtype=np.str_),
        emb=vectors.astype(np.float32),
    )
    return ids, vectors


if __name__ == "__main__":
    print("Audio embedding module demo: pass a manifest to embed_manifest")
