"""WHAT: Discover labelled or unlabelled audio and build a manifest.
WHY: Real folders, ESC-50, and synthetic stand-ins share one interface.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np


def _guess_species(path: Path) -> str:
    """Infer a label from a folder name, or return noise for common noise folders."""
    name = path.parent.name.lower()
    noise_names = {"noise", "rain", "wind", "thunderstorm", "engine", "esc_noise"}
    return "noise" if name in noise_names or "noise" in name else path.parent.name


def load_audio_folder(folder: str | Path, csv_path: str | Path | None = None,
                      unlabelled: bool = False) -> pd.DataFrame:
    """Scan wav/mp3/flac files and optional CSV labels.

    CSV is expected to contain path and label columns. Missing metadata is
    represented with null values as required by the shared contract.
    """
    root = Path(folder)
    paths = sorted([p for p in root.rglob("*")
                    if p.suffix.lower() in {".wav", ".mp3", ".flac"}])
    labels = None
    if csv_path:
        labels = pd.read_csv(csv_path)
        if "path" not in labels:
            raise ValueError("Label CSV must contain a 'path' column")

    rows = []
    for i, path in enumerate(paths):
        label = None
        if not unlabelled:
            if labels is not None:
                hit = labels.loc[labels["path"].astype(str).apply(
                    lambda x: str((root / x).resolve()) == str(path.resolve()))]
                label = hit.iloc[0].get("label") if len(hit) else _guess_species(path)
            else:
                label = _guess_species(path)
        rows.append({
            "obs_id": f"a_{i:06d}", "modality": "audio", "path": str(path),
            "label": label, "split": None, "site": None, "recorder_id": None,
            "timestamp": None, "habitat": None, "event_id": None,
            "quality": 0.5,
        })
    return pd.DataFrame(rows)


def estimate_quality(wave: np.ndarray, sample_rate: int) -> float:
    """Estimate quality from signal-to-noise ratio; no audio should crash."""
    if wave.size == 0:
        return 0.0
    wave = np.asarray(wave, dtype=np.float64)
    power = float(np.mean(wave * wave)) + 1e-12
    noise = float(np.mean((wave - np.median(wave)) ** 2))
    snr = 10.0 * np.log10(power / (noise + 1e-12))
    # A 10 dB or higher signal is a good quality clip; negative SNR is poor.
    return float(np.clip((snr + 5.0) / 15.0, 0.0, 1.0))


if __name__ == "__main__":
    print(load_audio_folder("data/raw/audio", unlabelled=True).head())
