"""Stress-test real evaluation recordings with explicitly synthetic mixtures."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import librosa
from sklearn.metrics import f1_score
from src.audio.embeddings import PANN_SAMPLE_RATE, embed_audio_waveforms
from src.common.metrics import novelty_metrics


def mix_at_snr(signal: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Mix two wave arrays at a requested signal-to-noise ratio."""
    signal = np.asarray(signal, dtype=np.float64)
    noise = np.asarray(noise, dtype=np.float64)
    noise = np.resize(noise, len(signal))
    signal_power = np.mean(signal ** 2) + 1e-12
    noise_power = np.mean(noise ** 2) + 1e-12
    scale = np.sqrt(signal_power / (noise_power * (10 ** (snr_db / 10))))
    mixed = signal + scale * noise
    peak = np.max(np.abs(mixed))
    return (mixed / max(peak, 1.0)).astype(np.float32)


def _load_wave(path: str) -> np.ndarray:
    """Decode a real source clip at PANNs' required sample rate."""
    wave, _ = librosa.load(path, sr=PANN_SAMPLE_RATE, mono=True, dtype=np.float32)
    if wave.size == 0:
        raise ValueError(f"Audio file is empty: {path}")
    return wave


def robustness_report(
    test_manifest: pd.DataFrame,
    unknown_flags: np.ndarray,
    test_noise_manifest: pd.DataFrame,
    openset,
    species_head,
    noise_gate,
    model_dir: str | Path = "data/models/panns",
    projection=None,
) -> dict:
    """Measure novelty AUROC after adding held-out ESC-50 noise to test clips.

    All input recordings are real and held out. The mixed waveforms are
    synthetic augmentations, reported separately from headline test metrics.
    """
    if test_manifest.empty or test_noise_manifest.empty:
        raise ValueError("SNR robustness needs test clips and held-out noise clips")
    if len(unknown_flags) != len(test_manifest):
        raise ValueError("unknown_flags must align with test_manifest")

    snrs = [20, 10, 5, 0]
    rng = np.random.default_rng(42)
    test_waves = [_load_wave(str(path)) for path in test_manifest["path"]]
    noise_waves = [_load_wave(str(path)) for path in test_noise_manifest["path"]]
    snr_curve: dict[str, dict[str, float]] = {}
    for snr in snrs:
        mixtures = [
            mix_at_snr(wave, noise_waves[index % len(noise_waves)], snr)
            for index, wave in enumerate(test_waves)
        ]
        embeddings = embed_audio_waveforms(mixtures, model_dir=model_dir)
        logits = species_head.predict_logits(embeddings)
        open_embeddings = (
            projection.transform(embeddings) if projection is not None else embeddings
        )
        novelty = openset.score(open_embeddings, logits=logits)["combined"]
        noise_prob = noise_gate.predict_noise_prob(embeddings)
        snr_curve[str(snr)] = {
            **novelty_metrics(
            np.asarray(unknown_flags), novelty
            ),
            "biological_false_noise_rate": float(np.mean(
                noise_prob >= noise_gate.threshold
            )),
        }

    # Pair different known test species to test whether both calls remain visible.
    known_mask = np.asarray(unknown_flags) == 0
    known_indices = np.flatnonzero(known_mask)
    known_labels = test_manifest.iloc[known_indices]["label"].astype(str).to_numpy()
    pairs = []
    pair_labels = []
    for left in range(len(known_indices)):
        for right in range(left + 1, len(known_indices)):
            if known_labels[left] != known_labels[right]:
                pairs.append(mix_at_snr(
                    test_waves[known_indices[left]],
                    test_waves[known_indices[right]],
                    0,
                ))
                pair_labels.append((known_labels[left], known_labels[right]))
                if len(pairs) == 32:
                    break
        if len(pairs) == 32:
            break
    overlap_report = {"pair_count": len(pairs)}
    if pairs:
        overlap_embeddings = embed_audio_waveforms(pairs, model_dir=model_dir)
        predicted_sets = species_head.predict_multi_label(overlap_embeddings)
        hit_count = sum(
            set(labels).intersection(predicted) != set()
            for labels, predicted in zip(pair_labels, predicted_sets)
        )
        exact_count = sum(
            set(labels) == set(predicted)
            for labels, predicted in zip(pair_labels, predicted_sets)
        )
        overlap_report.update({
            "at_least_one_species_recalled": hit_count / len(pairs),
            "both_species_exactly_recalled": exact_count / len(pairs),
        })

    output = Path("outputs")
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics").mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(
        snrs,
        [snr_curve[str(s)]["novelty_auroc"] for s in snrs],
        marker="o",
    )
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Novelty AUROC")
    ax.set_title("Synthetic noise mixtures on real held-out clips")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / "metrics" / "noise_snr_robustness.png", dpi=150)
    plt.close(fig)
    return {
        "synthetic_augmentation_stress": {
            "source_audio": "real test_known/test_unknown and test-split ESC-50 noise",
            "headline_metrics_include_augmentation": False,
            "snr_db": snr_curve,
            "overlapping_calls": overlap_report,
        }
    }


if __name__ == "__main__":
    print("Run robustness_report from the real-data audio pipeline.")
