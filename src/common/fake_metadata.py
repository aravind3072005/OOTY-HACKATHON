"""Generate entirely synthetic audio/image metadata for pipeline development.

Every timestamp, site, device, species label, quality value, and event
relationship made here is synthetic. Do not treat this data as field evidence.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd


MANIFEST_COLUMNS = [
    "obs_id",
    "modality",
    "path",
    "label",
    "split",
    "site",
    "recorder_id",
    "timestamp",
    "habitat",
    "event_id",
    "quality",
]


def make_fake_metadata(
    n_audio: int,
    n_image: int,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return fake contract-shaped manifests with aligned cross-modal events.

    About 40% of events are shared between modalities when the requested counts
    allow it. Paired observations have the same site, event id, and timestamp.
    A synthetic device is intentionally dominated by one synthetic class to
    make downstream artefact checks testable.
    """
    if not isinstance(n_audio, int) or isinstance(n_audio, bool) or n_audio < 0:
        raise ValueError("n_audio must be a non-negative integer")
    if not isinstance(n_image, int) or isinstance(n_image, bool) or n_image < 0:
        raise ValueError("n_image must be a non-negative integer")

    rng = np.random.default_rng(seed)
    sites = [f"site_{i:02d}" for i in range(1, 7)]
    habitats = ["shola", "grassland", "wetland", "evergreen_forest"]
    # Six sites with a reproducible mix of two and three synthetic devices.
    devices = {
        site: [f"device_{site}_{i:02d}" for i in range(2 + (index % 2))]
        for index, site in enumerate(sites)
    }

    total = n_audio + n_image
    paired_count = min(round(2 * total / 7), n_audio, n_image)
    event_specs: list[tuple[str, bool, bool]] = []
    event_specs.extend(
        (f"event_{i:06d}", True, True) for i in range(paired_count)
    )
    event_specs.extend(
        (f"event_{i:06d}", True, False)
        for i in range(paired_count, paired_count + n_audio - paired_count)
    )
    image_start = paired_count + n_audio - paired_count
    event_specs.extend(
        (f"event_{i:06d}", False, True)
        for i in range(image_start, image_start + n_image - paired_count)
    )

    # Several nights of timestamps are useful for testing time-aware fusion.
    first_night = datetime(2025, 6, 1, 20, 0, tzinfo=timezone.utc)
    audio_rows: list[dict] = []
    image_rows: list[dict] = []

    def create_row(event_id: str, modality: str, site: str, timestamp: datetime,
                   row_index: int) -> dict:
        device_list = devices[site]
        # Ensure the intentionally biased device has some observations.
        recorder = (
            "device_site_01_00"
            if row_index == 0
            else str(rng.choice(device_list))
        )
        return {
            "obs_id": f"{'a' if modality == 'audio' else 'v'}_{row_index:06d}",
            "modality": modality,
            "path": f"data/raw/{modality}/{modality}_{row_index:06d}",
            "label": f"synthetic_species_{int(rng.integers(0, 8)):02d}",
            "split": None,
            "site": site,
            "recorder_id": recorder,
            "timestamp": timestamp.isoformat().replace("+00:00", "Z"),
            "habitat": str(rng.choice(habitats)),
            "event_id": event_id,
            "quality": float(rng.uniform(0.25, 1.0)),
        }

    for event_number, (event_id, has_audio, has_image) in enumerate(event_specs):
        site = sites[event_number % len(sites)]
        night = int(rng.integers(0, 6))
        minute = int(rng.integers(0, 8 * 60))
        timestamp = first_night + timedelta(days=night, minutes=minute)
        if has_audio:
            audio_rows.append(create_row(
                event_id, "audio", site, timestamp, len(audio_rows)
            ))
        if has_image:
            # A shared event is deliberately within 10 minutes (here, exactly).
            image_rows.append(create_row(
                event_id, "image", site, timestamp, len(image_rows)
            ))

    combined = audio_rows + image_rows
    biased_rows = [
        row for row in combined if row["recorder_id"] == "device_site_01_00"
    ]
    # Set exactly about 80% of this synthetic device's records to one class.
    dominant_count = round(0.8 * len(biased_rows))
    for row in biased_rows[:dominant_count]:
        row["label"] = "synthetic_species_00"

    return (
        pd.DataFrame(audio_rows, columns=MANIFEST_COLUMNS),
        pd.DataFrame(image_rows, columns=MANIFEST_COLUMNS),
    )


if __name__ == "__main__":
    audio, image = make_fake_metadata(100, 100)
    print(f"synthetic audio={len(audio)}, image={len(image)}")
