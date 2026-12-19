from pathlib import Path

from src.fusion.scripted_demo import build_and_run_scripted_demo


def test_scripted_demo_30_events(tmp_path: Path):
    summary = build_and_run_scripted_demo(tmp_path / "demo_data")
    assert summary["label"] == "scripted fusion test"
    assert summary["event_count"] == 30
    assert summary["image_count"] == 50
    assert summary["agreement_events"] == 8
    assert summary["conflict_events"] == 6
    assert summary["audio_only_events"] == 5
    assert summary["image_only_events"] == 5
    assert summary["novel_cluster_events"] == 6
    assert summary["cluster_count"] >= 1
    assert all(row["explanation"] for row in summary["fused_events"])
