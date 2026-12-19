"""Generate real PANNs CNN14 embeddings; never substitute a hand-crafted vector."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlretrieve

import librosa
import numpy as np
import pandas as pd


PANN_SAMPLE_RATE = 32_000
PANN_EMBEDDING_DIM = 2_048
PANN_LABELS_URL = (
    "https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/"
    "class_labels_indices.csv"
)
PANN_CHECKPOINT_URL = (
    "https://zenodo.org/record/3987831/files/"
    "Cnn14_mAP%3D0.431.pth?download=1"
)


def l2_normalize(emb: np.ndarray) -> np.ndarray:
    """L2-normalize embedding rows in the consumer, not in the NPZ file."""
    values = np.asarray(emb, dtype=np.float32)
    return values / (np.linalg.norm(values, axis=1, keepdims=True) + 1e-12)


def _download_file(url: str, target: Path) -> None:
    """Download a model asset into a temporary file before publishing it."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".partial")
    try:
        urlretrieve(url, temporary)
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise RuntimeError(f"Download produced an empty file: {target.name}")
        temporary.replace(target)
    except (OSError, URLError) as exc:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download required PANNs asset {target.name}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


@lru_cache(maxsize=2)
def _cached_panns_model(model_dir: str):
    """Ensure official labels and checkpoint exist, then load the PANNs model."""
    model_dir = Path(model_dir)
    labels_path = Path.home() / "panns_data" / "class_labels_indices.csv"
    checkpoint_path = model_dir / "Cnn14_mAP=0.431.pth"

    # panns-inference 0.1.1 uses `wget` internally, which is not on Windows.
    # Download these assets explicitly so setup failures are reported accurately.
    if not labels_path.is_file():
        _download_file(PANN_LABELS_URL, labels_path)
    if not checkpoint_path.is_file() or checkpoint_path.stat().st_size < 300_000_000:
        _download_file(PANN_CHECKPOINT_URL, checkpoint_path)
    if checkpoint_path.stat().st_size < 300_000_000:
        raise RuntimeError(
            f"PANNs checkpoint is incomplete ({checkpoint_path.stat().st_size} bytes)."
        )

    try:
        import torch
        from panns_inference import AudioTagging
    except Exception as exc:
        raise RuntimeError(
            "PANNs could not be imported after installing panns-inference. "
            f"Original error: {type(exc).__name__}: {exc}"
        ) from exc
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        return AudioTagging(checkpoint_path=str(checkpoint_path), device=device)
    except Exception as exc:
        raise RuntimeError(
            f"PANNs CNN14 could not load its checkpoint: {type(exc).__name__}: {exc}"
        ) from exc


def _load_panns_model(model_dir: str | Path):
    """Reuse the loaded model while keeping a predictable string cache key."""
    return _cached_panns_model(str(Path(model_dir).resolve()))


def _window_audio(audio: np.ndarray, window_seconds: int = 10,
                  stride_seconds: int = 5) -> list[np.ndarray]:
    """Split any-length mono waveform into padded, overlapping model windows."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1 or audio.size == 0:
        raise ValueError("Audio must be a non-empty mono waveform")
    window_size = window_seconds * PANN_SAMPLE_RATE
    stride = stride_seconds * PANN_SAMPLE_RATE
    if len(audio) <= window_size:
        return [np.pad(audio, (0, window_size - len(audio)))]
    starts = list(range(0, len(audio) - window_size + 1, stride))
    final_start = len(audio) - window_size
    if starts[-1] != final_start:
        starts.append(final_start)
    return [audio[start:start + window_size] for start in starts]


def _panns_embeddings(manifest: pd.DataFrame, model_dir: str | Path,
                      batch_size: int = 4) -> np.ndarray:
    """Decode, resample, window, and mean-pool each file's PANNs embeddings."""
    if manifest.empty:
        raise ValueError("Cannot create PANNs embeddings for an empty manifest")
    model = _load_panns_model(model_dir)
    sums = np.zeros((len(manifest), PANN_EMBEDDING_DIM), dtype=np.float64)
    window_counts = np.zeros(len(manifest), dtype=np.int64)
    pending_windows: list[np.ndarray] = []
    pending_owners: list[int] = []

    def flush_batch() -> None:
        if not pending_windows:
            return
        _, embedding = model.inference(np.stack(pending_windows))
        if embedding.ndim != 2 or embedding.shape[1] != PANN_EMBEDDING_DIM:
            raise ValueError(
                "PANNs returned an unexpected embedding shape "
                f"{embedding.shape}; expected [N, {PANN_EMBEDDING_DIM}]."
            )
        for owner, vector in zip(pending_owners, embedding):
            sums[owner] += vector
            window_counts[owner] += 1
        pending_windows.clear()
        pending_owners.clear()

    for row_index, path_value in enumerate(manifest["path"]):
        path = str(path_value)
        try:
            audio, _ = librosa.load(
                path, sr=PANN_SAMPLE_RATE, mono=True, dtype=np.float32
            )
        except Exception as exc:
            raise RuntimeError(
                f"Could not decode audio file {path!r}: {type(exc).__name__}: {exc}"
            ) from exc
        for window in _window_audio(audio):
            pending_windows.append(window)
            pending_owners.append(row_index)
            if len(pending_windows) >= batch_size:
                flush_batch()
    flush_batch()
    if np.any(window_counts == 0):
        raise RuntimeError("PANNs did not return embeddings for every audio file")
    return (sums / window_counts[:, None]).astype(np.float32)


def embed_audio_waveforms(
    waveforms: list[np.ndarray],
    model_dir: str | Path = "data/models/panns",
    batch_size: int = 8,
) -> np.ndarray:
    """Embed already-resampled waveforms with the same PANNs CNN14 checkpoint."""
    if not waveforms:
        raise ValueError("At least one waveform is required")
    model = _load_panns_model(model_dir)
    windows_by_clip = [_window_audio(wave) for wave in waveforms]
    all_windows = [window for windows in windows_by_clip for window in windows]
    all_embeddings = []
    for start in range(0, len(all_windows), batch_size):
        batch = np.stack(all_windows[start:start + batch_size])
        _, embedding = model.inference(batch)
        if embedding.ndim != 2 or embedding.shape[1] != PANN_EMBEDDING_DIM:
            raise ValueError(f"PANNs returned an unexpected embedding shape {embedding.shape}")
        all_embeddings.append(np.asarray(embedding, dtype=np.float32))
    combined = np.concatenate(all_embeddings, axis=0)
    output = np.empty((len(waveforms), PANN_EMBEDDING_DIM), dtype=np.float32)
    offset = 0
    for index, windows in enumerate(windows_by_clip):
        output[index] = combined[offset:offset + len(windows)].mean(axis=0)
        offset += len(windows)
    return output


def embed_manifest(
    manifest: pd.DataFrame,
    cache_path: str | Path,
    backbone: str = "panns_cnn14",
    model_dir: str | Path = "data/models/panns",
) -> tuple[np.ndarray, np.ndarray]:
    """Return real PANNs embeddings, reusing a matching cache when available."""
    if backbone != "panns_cnn14":
        raise ValueError(
            f"Unsupported audio backbone {backbone!r}; only panns_cnn14 is configured."
        )
    if not {"obs_id", "path"}.issubset(manifest.columns):
        raise ValueError("Audio manifest must contain obs_id and path columns")
    ids = np.asarray(manifest["obs_id"].astype(str).tolist(), dtype=np.str_)
    cache = Path(cache_path)
    if cache.exists():
        try:
            with np.load(cache, allow_pickle=False) as data:
                cache_ids = data["ids"].astype(str)
                cache_backbone = (
                    str(data["backbone"].item()) if "backbone" in data.files else ""
                )
                cached_emb = data["emb"].astype(np.float32)
            if (
                np.array_equal(cache_ids, ids)
                and cache_backbone == backbone
                and cached_emb.ndim == 2
                and cached_emb.shape[1] == PANN_EMBEDDING_DIM
            ):
                return ids, l2_normalize(cached_emb)
        except (OSError, ValueError, KeyError):
            # Invalid old caches are recomputed by the configured real model.
            pass

    vectors = _panns_embeddings(manifest, model_dir)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        ids=ids,
        emb=vectors.astype(np.float32),
        backbone=np.asarray(backbone, dtype=np.str_),
    )
    return ids, l2_normalize(vectors)


if __name__ == "__main__":
    print("Provide a real audio manifest to embed_manifest; FFT fallback is disabled.")
