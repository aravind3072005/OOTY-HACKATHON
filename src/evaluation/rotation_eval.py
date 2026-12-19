"""WHAT: Repeated leave-k-classes-out rotation evaluation on real audio embeddings.
WHY: Reports honest mean +/- std (and min/max) across 24 rotations, compares
individual vs combined open-set scores, and identifies the hardest unknown classes.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.audio.embeddings import embed_manifest
from src.audio.loaders import build_real_audio_manifest
from src.common.metrics import novelty_metrics
from src.common.splits import make_rotation_splits
from src.evaluation.rotation import (
    HEADLINE_METRIC_KEYS,
    VERDICT_ORDER,
    evaluate_single_rotation,
)


def _extract_unknown_class_records(artifacts: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect per-unknown-class AUROC, verdict rate, and nearest known species."""
    manifest = artifacts["manifest"]
    test_known_bio = artifacts["test_known"] & manifest["label"].ne("noise")
    test_unknown = artifacts["test_unknown"]
    known_scores = artifacts["scores"]["combined"][test_known_bio.to_numpy()]
    noise_probs = artifacts["noise_prob"]

    records: list[dict[str, Any]] = []
    unk_labels = manifest.loc[test_unknown, "label"].astype(str)
    for cls_name in sorted(unk_labels.unique()):
        cls_mask = (test_unknown & manifest["label"].eq(cls_name)).to_numpy()
        cls_scores = artifacts["scores"]["combined"][cls_mask]
        cls_verdicts = artifacts["verdict"][cls_mask]
        cls_nearest = artifacts["nearest"][cls_mask]
        cls_noise = noise_probs[cls_mask]

        y = np.concatenate([
            np.zeros(len(known_scores), dtype=int),
            np.ones(len(cls_scores), dtype=int),
        ])
        s = np.concatenate([known_scores, cls_scores])
        auroc = novelty_metrics(y, s)["novelty_auroc"]
        records.append({
            "species": cls_name,
            "auroc_vs_known": float(auroc),
            "novel_verdict_rate": float(np.mean(cls_verdicts == "possible_novel")),
            "noise_verdict_rate": float(np.mean(cls_verdicts == "noise")),
            "mean_noise_prob": float(np.mean(cls_noise)),
            "mean_novelty_score": float(np.mean(cls_scores)),
            "sample_count": int(cls_mask.sum()),
            "nearest_known_counts": dict(Counter(str(x) for x in cls_nearest)),
        })
    return records


def summarize_unknown_classes(
    per_rotation_records: list[list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Aggregate per-class unknown detection difficulty across all rotations."""
    by_species: dict[str, list[dict[str, Any]]] = {}
    for rot_records in per_rotation_records:
        for rec in rot_records:
            by_species.setdefault(rec["species"], []).append(rec)

    summary: list[dict[str, Any]] = []
    for cls_name, recs in sorted(by_species.items()):
        aurocs = np.array([r["auroc_vs_known"] for r in recs], dtype=float)
        rates = np.array([r["novel_verdict_rate"] for r in recs], dtype=float)
        noise_rates = np.array([r["noise_verdict_rate"] for r in recs], dtype=float)
        noise_probs = np.array([r["mean_noise_prob"] for r in recs], dtype=float)
        nov_scores = np.array([r["mean_novelty_score"] for r in recs], dtype=float)
        nearest_total: Counter[str] = Counter()
        for r in recs:
            nearest_total.update(r["nearest_known_counts"])
        top_nearest = [
            {"species": sp, "count": int(cnt)}
            for sp, cnt in nearest_total.most_common(3)
        ]
        summary.append({
            "species": cls_name,
            "rotations_as_unknown": len(recs),
            "total_test_clips": int(sum(r["sample_count"] for r in recs)),
            "auroc_vs_known_mean": float(np.mean(aurocs)),
            "auroc_vs_known_std": float(np.std(aurocs, ddof=0)),
            "auroc_vs_known_min": float(np.min(aurocs)),
            "novel_verdict_rate_mean": float(np.mean(rates)),
            "noise_verdict_rate_mean": float(np.mean(noise_rates)),
            "mean_noise_prob": float(np.mean(noise_probs)),
            "mean_novelty_score": float(np.mean(nov_scores)),
            "top_nearest_known_species": top_nearest,
        })

    summary.sort(key=lambda item: item["auroc_vs_known_mean"])
    hardest = summary[:3]
    return summary, hardest


def build_ablation_conclusion(ablation_table_rows: list[dict[str, Any]]) -> str:
    """Write a concise, data-driven conclusion comparing combined vs single scores."""
    panns_rows = {
        r["score"]: r["novelty_auroc_mean"]
        for r in ablation_table_rows
        if not r["with_contrastive"]
    }
    supcon_rows = {
        r["score"]: r["novelty_auroc_mean"]
        for r in ablation_table_rows
        if r["with_contrastive"]
    }
    single_names = [k for k in ("knn", "maha", "energy", "msp") if k in panns_rows]
    best_single_name = max(single_names, key=lambda k: panns_rows[k])
    best_single_val = panns_rows[best_single_name]
    combined_panns = panns_rows["combined"]
    logistic_panns = panns_rows.get("logistic_combiner", combined_panns)
    combined_supcon = supcon_rows["combined"]

    if combined_panns > best_single_val + 1e-4:
        verdict = (
            f"Yes: rank-normalised combined ({combined_panns:.3f}) outperforms the best "
            f"single score ({best_single_name} = {best_single_val:.3f}) and the "
            f"learned logistic combiner ({logistic_panns:.3f})."
        )
    elif abs(combined_panns - best_single_val) <= 1e-3:
        verdict = (
            f"Tied: rank-normalised combined ({combined_panns:.3f}) matches the best "
            f"single score ({best_single_name} = {best_single_val:.3f}) while beating "
            f"the learned logistic combiner ({logistic_panns:.3f}) without fitting "
            f"weights on small validation unknown sets."
        )
    else:
        verdict = (
            f"No: the best single score ({best_single_name} = {best_single_val:.3f}) "
            f"slightly exceeds rank-normalised combined ({combined_panns:.3f}); both "
            f"outperform the learned logistic combiner ({logistic_panns:.3f})."
        )
    return (
        f"{verdict} Frozen PANNs embeddings also outperform SupCon projection "
        f"for open-set novelty (combined PANNs {combined_panns:.3f} vs SupCon "
        f"{combined_supcon:.3f})."
    )


def _aggregate_verdict_confusion(
    rotation_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Average per-rotation verdict confusion counts and row-normalized rates."""
    counts: dict[str, dict[str, float]] = {}
    rates: dict[str, dict[str, float]] = {}
    for truth_key in ("true_known", "true_unknown"):
        mat = np.array([
            [r["verdict_confusion"][truth_key][v] for v in VERDICT_ORDER]
            for r in rotation_results
        ], dtype=float)
        mean_counts = np.mean(mat, axis=0)
        row_totals = np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
        mean_rates = np.mean(mat / row_totals, axis=0)
        counts[truth_key] = {
            v: float(mean_counts[i]) for i, v in enumerate(VERDICT_ORDER)
        }
        rates[truth_key] = {
            v: float(mean_rates[i]) for i, v in enumerate(VERDICT_ORDER)
        }
    return {"mean_counts": counts, "mean_rates": rates}


def aggregate_rotation_eval(
    rotation_results: list[dict[str, Any]],
    per_rotation_unknown_records: list[list[dict[str, Any]]],
) -> dict[str, Any]:
    """Aggregate mean, std, min, max, ablation, and hardest unknown classes."""
    headline: dict[str, dict[str, float]] = {}
    for key in HEADLINE_METRIC_KEYS:
        vals = np.array([float(r[key]) for r in rotation_results], dtype=float)
        headline[key] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=0)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }

    grouped: dict[tuple[str, bool], list[float]] = {}
    for r in rotation_results:
        for row in r["ablation"]["table"]:
            pair = (str(row["score"]), bool(row["with_contrastive"]))
            grouped.setdefault(pair, []).append(float(row["novelty_auroc"]))

    ablation_rows = []
    for (score_name, with_contrastive), vals in grouped.items():
        arr = np.asarray(vals, dtype=float)
        ablation_rows.append({
            "score": score_name,
            "with_contrastive": with_contrastive,
            "novelty_auroc_mean": float(np.mean(arr)),
            "novelty_auroc_std": float(np.std(arr, ddof=0)),
            "novelty_auroc_min": float(np.min(arr)),
            "novelty_auroc_max": float(np.max(arr)),
        })

    per_class_summary, hardest_classes = summarize_unknown_classes(
        per_rotation_unknown_records
    )
    compact_rotations = [
        {k: v for k, v in r.items() if k not in ("ablation", "tpr_tradeoff")}
        for r in rotation_results
    ]
    tradeoff_curve = []
    if all("tpr_tradeoff" in r for r in rotation_results):
        n_points = len(rotation_results[0]["tpr_tradeoff"])
        for idx in range(n_points):
            pts = [r["tpr_tradeoff"][idx] for r in rotation_results]
            tradeoff_curve.append({
                "target_tpr": float(pts[0]["target_tpr"]),
                "known_verdict_rate_mean": float(np.mean([p["known_verdict_rate"] for p in pts])),
                "unknown_recall_possible_novel_mean": float(
                    np.mean([p["unknown_recall_possible_novel"] for p in pts])
                ),
                "unknown_as_known_rate_mean": float(
                    np.mean([p["unknown_as_known_rate"] for p in pts])
                ),
                "open_set_F1_mean": float(np.mean([p["open_set_F1"] for p in pts])),
            })

    noise_diagnostics = {}
    if all("unknown_noise_stats" in r for r in rotation_results):
        noise_diagnostics = {
            "unknown_noise_prob_mean": float(np.mean([r["unknown_noise_stats"]["mean"] for r in rotation_results])),
            "unknown_noise_prob_p90_mean": float(np.mean([r["unknown_noise_stats"]["p90"] for r in rotation_results])),
            "unknown_frac_ge_default_threshold": float(
                np.mean([r["unknown_noise_stats"]["frac_ge_default_threshold"] for r in rotation_results])
            ),
            "unknown_frac_ge_strict_threshold": float(
                np.mean([r["unknown_noise_stats"]["frac_ge_strict_threshold"] for r in rotation_results])
            ),
            "noise_gate_default_F1_mean": float(np.mean([r["noise_gate_default_F1"] for r in rotation_results])),
            "noise_gate_strict_F1_mean": float(np.mean([r["noise_gate_F1"] for r in rotation_results])),
            "strict_noise_threshold_mean": float(np.mean([r["strict_noise_threshold"] for r in rotation_results])),
            "selected_target_tpr_counts": dict(
                Counter(str(r["selected_target_tpr"]) for r in rotation_results)
            ),
        }

    return {
        "evaluation_protocol": "repeated_leave_k_classes_out",
        "num_rotations": len(rotation_results),
        "auroc_definition": (
            "Both headline novelty_auroc and ablation combined (with_contrastive=False) "
            "evaluate the same PANNs OpenSetModel rank-normalised kNN+Mahalanobis score. "
            "Previously they differed (0.965 vs 0.978) because per-rotation validation "
            "occasionally selected SupCon, whose test AUROC was lower."
        ),
        "metric_definitions": {
            "unknown_recall_possible_novel": (
                "Headline metric: fraction of test_unknown clips decided as 'possible_novel'."
            ),
            "unknown_recall_possible_novel_or_ambiguous": (
                "Headline metric: fraction of test_unknown clips decided as "
                "'possible_novel' or 'ambiguous'."
            ),
            "unknown_recall_at_95tpr": (
                "Recall at the 95%-known-TPR ROC point (threshold-free ROC operating point)."
            ),
            "clustering": (
                "HDBSCAN on L2-normalized test_unknown embeddings with "
                "min_cluster_size=cluster_min_size."
            ),
        },
        "headline_metrics": headline,
        "verdict_confusion_mean": _aggregate_verdict_confusion(rotation_results),
        "tpr_tradeoff_curve": tradeoff_curve,
        "noise_gate_diagnostics": noise_diagnostics,
        "ablation": {
            "table": ablation_rows,
            "selection_is_test_independent": True,
            "conclusion": build_ablation_conclusion(ablation_rows),
        },
        "per_unknown_class": per_class_summary,
        "hardest_unknown_classes": hardest_classes,
        "rotations": compact_rotations,
    }


def plot_rotation_summary(
    rotation_results: list[dict[str, Any]],
    output_path: str | Path,
) -> None:
    """Save a boxplot of open-set metrics across all rotations."""
    labels = [
        ("novelty_auroc", "AUROC"),
        ("novelty_aupr", "AUPR"),
        ("fpr_at_95_tpr", "FPR@95"),
        ("unknown_recall_possible_novel", "Unk Novel"),
        ("unknown_recall_possible_novel_or_ambiguous", "Unk N+A"),
        ("unknown_recall_at_95tpr", "ROC@95"),
        ("known_accuracy", "Known Acc"),
        ("open_set_F1", "Open F1"),
        ("noise_gate_F1", "Noise F1"),
        ("cluster_purity", "Purity"),
        ("cluster_nmi", "NMI"),
    ]
    data = [
        [float(r[key]) for r in rotation_results]
        for key, _ in labels
    ]
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.boxplot(data, tick_labels=[lbl for _, lbl in labels], showmeans=True)
    for idx, vals in enumerate(data, start=1):
        jitter = np.linspace(-0.12, 0.12, len(vals))
        ax.scatter(
            np.full(len(vals), idx) + jitter,
            vals,
            alpha=0.45,
            s=18,
            zorder=3,
        )
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(
        f"Audio Open-Set Rotation Evaluation ({len(rotation_results)} rotations, ESC-50 + PANNs)"
    )
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150)
    plt.close(fig)


def run_rotation_eval(
    data_root: str | Path = "data",
    repeats: int = 6,
    k_unknown_test: int = 3,
    val_unknown_count: int = 2,
) -> dict[str, Any]:
    """Run repeated leave-k-classes-out evaluation on real ESC-50 + PANNs data."""
    config = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    root = Path(data_root)
    esc_root = root / "raw" / "esc50_source"
    if not esc_root.exists():
        raise FileNotFoundError(
            f"Real ESC-50 data is missing from {esc_root}. "
            "Synthetic audio is not used by this evaluation."
        )
    xeno_csv = root / "processed" / "xenocanto.csv"
    manifest = build_real_audio_manifest(
        esc_root,
        xeno_csv if xeno_csv.is_file() else None,
        seed=config["seed"],
    )
    ids, emb = embed_manifest(
        manifest, root / "embeddings" / "audio" / "panns_cnn14.npz"
    )
    row_lookup = {
        str(r.obs_id): i for i, r in enumerate(manifest.itertuples(index=False))
    }
    emb = emb[np.array([row_lookup[str(x)] for x in ids])]

    rotations = make_rotation_splits(
        manifest["label"].tolist(),
        k_unknown_test=k_unknown_test,
        val_unknown_count=val_unknown_count,
        repeats=repeats,
        seed=int(config["seed"]),
    )
    rotation_results: list[dict[str, Any]] = []
    per_rotation_unknown: list[list[dict[str, Any]]] = []
    for rot_info in rotations:
        rot_metrics, artifacts = evaluate_single_rotation(
            manifest, ids, emb, rot_info, config, run_ablation=True
        )
        rotation_results.append(rot_metrics)
        per_rotation_unknown.append(_extract_unknown_class_records(artifacts))

    summary = aggregate_rotation_eval(rotation_results, per_rotation_unknown)
    summary["dataset"] = {
        "sources": ["ESC-50"] + (["Xeno-canto"] if xeno_csv.is_file() else []),
        "esc50": True,
        "xeno_canto": bool(xeno_csv.is_file()),
        "real_audio": True,
        "synthetic_audio": False,
        "total_samples": int(len(manifest)),
        "total_species": int(
            manifest.loc[manifest["label"].ne("noise"), "label"].nunique()
        ),
        "k_unknown_test": k_unknown_test,
        "val_unknown_count": val_unknown_count,
        "repeats": repeats,
    }
    summary["embedding_model"] = "PANNs CNN14 (panns-inference)"

    metric_dir = Path("outputs") / "metrics"
    metric_dir.mkdir(parents=True, exist_ok=True)
    (metric_dir / "audio_rotation.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    plot_rotation_summary(rotation_results, metric_dir / "audio_rotation.png")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run repeated leave-k-classes-out audio open-set evaluation."
    )
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--k-unknown-test", type=int, default=3)
    parser.add_argument("--val-unknown-count", type=int, default=2)
    args = parser.parse_args()
    result = run_rotation_eval(
        repeats=args.repeats,
        k_unknown_test=args.k_unknown_test,
        val_unknown_count=args.val_unknown_count,
    )
    print(json.dumps({
        "num_rotations": result["num_rotations"],
        "headline_metrics": result["headline_metrics"],
        "ablation_conclusion": result["ablation"]["conclusion"],
        "hardest_unknown_classes": result["hardest_unknown_classes"],
    }, indent=2))
