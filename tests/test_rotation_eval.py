"""Tests for repeated leave-k-classes-out rotation splits and aggregation."""
import numpy as np
import pandas as pd

from src.common.splits import make_rotation_splits
from src.evaluation.rotation import (
    HEADLINE_METRIC_KEYS,
    aggregate_rotation_metrics,
    evaluate_single_rotation,
)
from src.evaluation.rotation_eval import (
    _extract_unknown_class_records,
    aggregate_rotation_eval,
    plot_rotation_summary,
)


def test_make_rotation_splits_covers_all_species_disjointly():
    labels = [f"sp_{i:02d}" for i in range(12) for _ in range(10)] + ["noise"] * 40
    rotations_a = make_rotation_splits(
        labels, k_unknown_test=3, val_unknown_count=2, repeats=2, seed=42
    )
    rotations_b = make_rotation_splits(
        labels, k_unknown_test=3, val_unknown_count=2, repeats=2, seed=42
    )
    assert rotations_a == rotations_b
    assert len(rotations_a) == 8

    for repeat_idx in range(2):
        repeat_rots = [r for r in rotations_a if r["repeat"] == repeat_idx]
        assert len(repeat_rots) == 4
        covered = []
        for rot in repeat_rots:
            test_unk = set(rot["test_unknown_classes"])
            val_unk = set(rot["val_unknown_classes"])
            known = set(rot["known_classes"])
            assert len(test_unk) == 3
            assert len(val_unk) == 2
            assert len(known) == 7
            assert test_unk.isdisjoint(val_unk)
            assert test_unk.isdisjoint(known)
            assert val_unk.isdisjoint(known)
            covered.extend(rot["test_unknown_classes"])
        assert sorted(covered) == [f"sp_{i:02d}" for i in range(12)]


def test_rotation_evaluation_and_aggregation():
    rng = np.random.default_rng(7)
    species = [f"sp_{i:02d}" for i in range(8)]
    rows = []
    embs = []
    for sp_idx, sp in enumerate(species):
        center = np.zeros(16, dtype=np.float32)
        center[sp_idx] = 4.0
        for j in range(15):
            rows.append({
                "obs_id": f"a_{len(rows):06d}",
                "label": sp,
                "quality": 0.9,
            })
            embs.append(center + rng.normal(scale=0.3, size=16).astype(np.float32))
    for j in range(30):
        rows.append({
            "obs_id": f"a_{len(rows):06d}",
            "label": "noise",
            "quality": 0.8,
        })
        embs.append(rng.normal(scale=0.5, size=16).astype(np.float32))

    manifest = pd.DataFrame(rows)
    ids = manifest["obs_id"].to_numpy()
    emb = np.vstack(embs)
    rotations = make_rotation_splits(
        manifest["label"].tolist(),
        k_unknown_test=2,
        val_unknown_count=2,
        repeats=1,
        seed=42,
    )
    assert len(rotations) == 4
    config = {"seed": 42, "k_neighbors": 3, "target_tpr": 0.95, "quality_threshold": 0.35}
    results = [
        evaluate_single_rotation(manifest, ids, emb, rot, config, run_ablation=True)[0]
        for rot in rotations
    ]
    summary = aggregate_rotation_metrics(results)
    assert summary["evaluation_protocol"] == "repeated_leave_k_classes_out"
    assert summary["num_rotations"] == 4
    for key in HEADLINE_METRIC_KEYS:
        assert key in summary["headline_metrics"]
        assert "mean" in summary["headline_metrics"][key]
        assert "std" in summary["headline_metrics"][key]
    assert len(summary["ablation"]["table"]) == 12


def test_rotation_eval_aggregation_min_max_and_plot(tmp_path):
    rng = np.random.default_rng(11)
    species = [f"sp_{i:02d}" for i in range(8)]
    rows = []
    embs = []
    for sp_idx, sp in enumerate(species):
        center = np.zeros(16, dtype=np.float32)
        center[sp_idx] = 4.0
        for _ in range(15):
            rows.append({"obs_id": f"a_{len(rows):06d}", "label": sp, "quality": 0.9})
            embs.append(center + rng.normal(scale=0.3, size=16).astype(np.float32))
    for _ in range(30):
        rows.append({"obs_id": f"a_{len(rows):06d}", "label": "noise", "quality": 0.8})
        embs.append(rng.normal(scale=0.5, size=16).astype(np.float32))

    manifest = pd.DataFrame(rows)
    ids = manifest["obs_id"].to_numpy()
    emb = np.vstack(embs)
    rotations = make_rotation_splits(
        manifest["label"].tolist(), k_unknown_test=2, val_unknown_count=2, repeats=1, seed=42
    )
    config = {"seed": 42, "k_neighbors": 3, "target_tpr": 0.95, "quality_threshold": 0.35}
    results = []
    unknown_records = []
    for rot in rotations:
        rot_m, artifacts = evaluate_single_rotation(manifest, ids, emb, rot, config, run_ablation=True)
        results.append(rot_m)
        unknown_records.append(_extract_unknown_class_records(artifacts))

    summary = aggregate_rotation_eval(results, unknown_records)
    for key in HEADLINE_METRIC_KEYS:
        stats = summary["headline_metrics"][key]
        assert stats["min"] <= stats["mean"] <= stats["max"]
    assert "conclusion" in summary["ablation"]
    assert "verdict_confusion_mean" in summary
    assert "metric_definitions" in summary
    assert len(summary["per_unknown_class"]) == 8
    assert len(summary["hardest_unknown_classes"]) == 3

    plot_path = tmp_path / "rotation.png"
    plot_rotation_summary(results, plot_path)
    assert plot_path.is_file() and plot_path.stat().st_size > 0
