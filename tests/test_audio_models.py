"""Focused tests for calibrated heads and explicit embedding backends."""
import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from src.audio.noise_gate import NoiseGate
from src.audio.species_head import SpeciesHead
from src.audio.embeddings import embed_manifest
from src.audio.loaders import load_esc50_manifest


def test_noise_gate_calibrates_and_selects_threshold_on_validation():
    rng = np.random.default_rng(9)
    train = rng.normal(size=(80, 5)).astype(np.float32)
    train_labels = np.array([0] * 40 + [1] * 40)
    train[40:, 0] += 3
    val = rng.normal(size=(40, 5)).astype(np.float32)
    val_labels = np.array([0] * 20 + [1] * 20)
    val[20:, 0] += 3

    gate = NoiseGate(seed=9).fit(train, train_labels, val, val_labels)
    probabilities = gate.predict_noise_prob(val)

    assert np.isfinite(probabilities).all()
    assert np.all((0 <= probabilities) & (probabilities <= 1))
    assert 0 <= gate.threshold <= 1
    assert gate.validation_f1 is not None


def test_species_head_exposes_sigmoid_multi_label_probabilities():
    rng = np.random.default_rng(10)
    emb = rng.normal(size=(60, 6)).astype(np.float32)
    labels = np.array([f"species_{i % 3}" for i in range(len(emb))])
    val_emb = rng.normal(size=(18, 6)).astype(np.float32)
    val_labels = np.array([f"species_{i % 3}" for i in range(len(val_emb))])

    head = SpeciesHead(seed=10).fit(emb, labels, val_emb, val_labels)
    top1, probabilities = head.predict(val_emb)
    multi_label = head.predict_multi_label(val_emb)

    assert probabilities.shape == (len(val_emb), 3)
    assert np.all((0 <= probabilities) & (probabilities <= 1))
    assert head.predict_logits(val_emb).shape == probabilities.shape
    assert len(top1) == len(multi_label) == len(val_emb)


def test_embedding_backend_does_not_silently_fall_back():
    manifest = pd.DataFrame(
        {"obs_id": ["a_000001"], "path": ["not-audio.wav"]}
    )
    with pytest.raises(ValueError, match="only panns_cnn14"):
        embed_manifest(manifest, "unused.npz", backbone="fft_fallback")


def test_esc50_animals_remain_species_and_other_classes_become_noise(tmp_path):
    root = tmp_path / "ESC-50"
    audio_dir = root / "audio"
    meta_dir = root / "meta"
    audio_dir.mkdir(parents=True)
    meta_dir.mkdir()
    categories = ["insects", "crickets", "sheep", "chirping_birds", "rain"]
    filenames = [f"sample_{i}.wav" for i in range(len(categories))]
    for filename in filenames:
        sf.write(audio_dir / filename, np.zeros(8_000, dtype=np.float32), 8_000)
    pd.DataFrame({"filename": filenames, "category": categories}).to_csv(
        meta_dir / "esc50.csv", index=False
    )

    manifest = load_esc50_manifest(root)

    assert manifest["label"].tolist() == [
        "insects", "crickets", "sheep", "chirping_birds", "noise"
    ]
