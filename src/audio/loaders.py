"""WHAT: Discover labelled or unlabelled audio and build a manifest.
WHY: Real folders, ESC-50, and synthetic stand-ins share one interface.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
import soundfile as sf
from src.common.fake_metadata import make_fake_metadata


ESC50_ANIMAL_CLASSES = {
    "dog", "rooster", "pig", "cow", "frog", "cat", "hen", "sheep",
    "insects", "crickets", "chirping_birds", "crow",
}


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
            "quality": estimate_file_quality(path),
        })
    return pd.DataFrame(rows)


def estimate_quality(wave: np.ndarray, sample_rate: int) -> float:
    """Estimate normalized SNR from low/high short-frame RMS percentiles."""
    if wave.size == 0:
        return 0.0
    wave = np.asarray(wave, dtype=np.float64)
    frame_size = max(1, int(sample_rate * 0.1))
    frame_powers = [
        float(np.mean(wave[start:start + frame_size] ** 2))
        for start in range(0, len(wave), frame_size)
        if len(wave[start:start + frame_size]) > 0
    ]
    noise_floor = float(np.percentile(frame_powers, 20)) + 1e-12
    signal_power = float(np.percentile(frame_powers, 90)) + 1e-12
    snr_db = 10 * np.log10(signal_power / noise_floor)
    return float(np.clip((snr_db + 5.0) / 25.0, 0.0, 1.0))


def estimate_file_quality(path: str | Path) -> float:
    """Decode a real audio file and estimate its SNR-based quality."""
    try:
        wave, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception as exc:
        # MP3 and less common codecs may not be available in libsndfile.
        try:
            import librosa
            wave, sample_rate = librosa.load(
                str(path), sr=None, mono=True, dtype=np.float32
            )
        except Exception as librosa_exc:
            raise RuntimeError(
                f"Could not decode audio for quality estimation at {path!s}: "
                f"{type(librosa_exc).__name__}: {librosa_exc}"
            ) from librosa_exc
    if np.asarray(wave).ndim > 1:
        wave = np.asarray(wave).mean(axis=1)
    return estimate_quality(wave, sample_rate)


def load_esc50_manifest(root: str | Path) -> pd.DataFrame:
    """Load real ESC-50 files and map animal classes versus environmental noise."""
    root = Path(root)
    csv_candidates = list(root.rglob("esc50.csv"))
    if not csv_candidates:
        raise FileNotFoundError(f"Could not find esc50.csv below {root}")
    metadata_csv = csv_candidates[0]
    dataset_root = metadata_csv.parent.parent
    labels = pd.read_csv(metadata_csv)
    rows = []
    for row in labels.itertuples(index=False):
        relative = Path("audio") / str(row.filename)
        path = dataset_root / relative
        if not path.is_file():
            raise FileNotFoundError(f"ESC-50 recording is missing: {path}")
        category = str(row.category)
        rows.append({
            "path": str(path),
            "label": category if category in ESC50_ANIMAL_CLASSES else "noise",
            "source_label": category,
        })
    frame = _attach_synthetic_metadata(rows, "a")
    frame["quality"] = [estimate_file_quality(path) for path in frame["path"]]
    return frame.drop(columns=["source_label"])


def load_xenocanto_manifest(metadata_csv: str | Path) -> pd.DataFrame:
    """Load downloaded Xeno-canto paths while keeping their real species labels."""
    source = pd.read_csv(metadata_csv)
    required = {"path", "label"}
    missing = required - set(source.columns)
    if missing:
        raise ValueError(f"Xeno-canto metadata is missing columns: {sorted(missing)}")
    if not source["path"].map(lambda p: Path(str(p)).is_file()).all():
        raise FileNotFoundError("One or more downloaded Xeno-canto audio paths are missing")
    frame = _attach_synthetic_metadata(
        [{"path": str(row.path), "label": str(row.label),
          "source_label": str(row.label)}
         for row in source.itertuples(index=False)],
        "a",
    )
    frame["quality"] = [estimate_file_quality(path) for path in frame["path"]]
    return frame.drop(columns=["source_label"])


def build_real_audio_manifest(
    esc50_root: str | Path,
    xenocanto_csv: str | Path | None = None,
    image_count: int = 0,
    seed: int = 42,
) -> pd.DataFrame:
    """Combine real ESC-50 and Xeno-canto labels with synthetic metadata only."""
    esc = load_esc50_manifest(esc50_root)
    parts = [esc]
    if xenocanto_csv is not None:
        parts.append(load_xenocanto_manifest(xenocanto_csv))
    frame = pd.concat(parts, ignore_index=True)
    # Rebuild metadata together so shared event IDs can pair with image manifests.
    metadata = make_fake_metadata(len(frame), image_count, seed=seed)[0]
    measured_quality = frame["quality"].to_numpy()
    frame["obs_id"] = metadata["obs_id"].to_numpy()
    for column in ["site", "recorder_id", "timestamp", "habitat", "event_id"]:
        frame[column] = metadata[column].to_numpy()
    frame["quality"] = measured_quality
    frame["modality"] = "audio"
    frame["split"] = None

    # Keep real labels while making one synthetic recorder a detectable artefact.
    bird_labels = frame.loc[frame["label"] != "noise", "label"]
    if not bird_labels.empty:
        dominant_species = str(bird_labels.value_counts().index[0])
        target_indices = frame.index[frame["label"] == dominant_species].tolist()
        dominant_count = round(0.8 * len(target_indices))
        artifact_recorder = "synthetic_recorder_artefact"
        frame.loc[target_indices[:dominant_count], "recorder_id"] = artifact_recorder
        other_rows = frame.index[
            (frame["recorder_id"] == artifact_recorder)
            & (frame["label"] != dominant_species)
        ]
        frame.loc[other_rows, "recorder_id"] = "synthetic_recorder_other"
    return frame[[
        "obs_id", "modality", "path", "label", "split", "site", "recorder_id",
        "timestamp", "habitat", "event_id", "quality",
    ]]


def _attach_synthetic_metadata(rows: list[dict], prefix: str) -> pd.DataFrame:
    """Attach explicitly synthetic metadata without changing source labels."""
    metadata = make_fake_metadata(len(rows), 0)[0]
    frame = pd.DataFrame(rows)
    frame["obs_id"] = [f"{prefix}_{i:06d}" for i in range(len(rows))]
    frame["modality"] = "audio"
    frame["split"] = None
    for column in ["site", "recorder_id", "timestamp", "habitat", "event_id", "quality"]:
        frame[column] = metadata[column].to_numpy()
    return frame


if __name__ == "__main__":
    print(load_audio_folder("data/raw/audio", unlabelled=True).head())
