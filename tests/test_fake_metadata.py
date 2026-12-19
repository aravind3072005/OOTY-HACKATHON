"""Tests for fake metadata structure and cross-modal event relationships."""
from datetime import datetime

import pandas as pd

from src.common.fake_metadata import make_fake_metadata
from src.common.schema import validate_manifest


def test_fake_metadata_obeys_manifest_and_preserves_requested_counts():
    audio, image = make_fake_metadata(100, 80, seed=7)

    assert len(audio) == 100
    assert len(image) == 80
    validate_manifest(audio)
    validate_manifest(image)
    assert audio["obs_id"].is_unique
    assert image["obs_id"].is_unique
    assert set(audio["modality"]) == {"audio"}
    assert set(image["modality"]) == {"image"}


def test_fake_metadata_has_shared_events_and_device_artefact():
    audio, image = make_fake_metadata(100, 100, seed=42)
    audio_shared = audio[audio["event_id"].isin(image["event_id"])]
    image_shared = image[image["event_id"].isin(audio["event_id"])]

    assert len(audio_shared) == len(image_shared)
    shared_event_fraction = len(audio_shared) / (
        len(audio) + len(image) - len(audio_shared)
    )
    assert abs(shared_event_fraction - 0.4) < 0.02
    paired = audio_shared.merge(
        image_shared, on="event_id", suffixes=("_audio", "_image")
    )
    assert (paired["site_audio"] == paired["site_image"]).all()
    for audio_time, image_time in zip(
        paired["timestamp_audio"], paired["timestamp_image"]
    ):
        a = datetime.fromisoformat(audio_time.replace("Z", "+00:00"))
        i = datetime.fromisoformat(image_time.replace("Z", "+00:00"))
        assert abs((a - i).total_seconds()) <= 10 * 60

    biased = pd.concat([audio, image], ignore_index=True)
    device_rows = biased[biased["recorder_id"] == "device_site_01_00"]
    assert len(device_rows) > 0
    assert (device_rows["label"] == "synthetic_species_00").mean() >= 0.75


def test_fake_metadata_is_deterministic_and_accepts_empty_modality():
    first = make_fake_metadata(12, 0, seed=12)[0]
    second = make_fake_metadata(12, 0, seed=12)[0]
    assert first.equals(second)
    assert first["event_id"].is_unique

