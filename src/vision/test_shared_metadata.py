from src.run_pipeline import _apply_shared_fake_metadata


def test_shared_helper_supplies_aligned_context_without_changing_labels():
    images = [
        {
            "obs_id": f"v_{i}",
            "label": "bird",
            "site": float("nan") if i == 0 else None,
            "event_id": None,
        }
        for i in range(3)
    ]
    audio = [{"obs_id": f"a_{i}", "label": "call", "event_id": None} for i in range(3)]

    fields = _apply_shared_fake_metadata(images, audio, seed=42)

    assert set(fields) == {"site", "recorder_id", "timestamp", "habitat", "event_id"}
    assert {row["event_id"] for row in images} & {row["event_id"] for row in audio}
    assert all(row["label"] == "bird" for row in images)
    assert all(row["label"] == "call" for row in audio)


def test_existing_event_ids_are_not_replaced_or_fabricated_for_missing_rows():
    images = [{"obs_id": "v_1", "event_id": "real-event"}]
    audio = [{"obs_id": "a_1", "event_id": None}]

    _apply_shared_fake_metadata(images, audio, seed=42)

    assert images[0]["event_id"] == "real-event"
    assert audio[0]["event_id"] is None
