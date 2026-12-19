"""WHAT: Repeated leave-k-classes-out rotation evaluation and aggregation.
WHY: A single unknown-class split can look artificially easy; rotating held-out
species across all classes gives an honest mean +/- std open-set benchmark.
"""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder

from src.audio.contrastive import SupConHead
from src.audio.noise_gate import NoiseGate
from src.audio.species_head import SpeciesHead
from src.common.metrics import (
    known_accuracy,
    novelty_metrics,
    open_set_f1,
    purity_and_nmi,
)
from src.common.splits import apply_split_map
from src.evaluation.ablation import ablation_table
from src.openset.model import OpenSetModel, l2


VERDICT_ORDER = ("known", "possible_novel", "ambiguous", "noise")

HEADLINE_METRIC_KEYS = (
    "novelty_auroc",
    "novelty_aupr",
    "fpr_at_95_tpr",
    "unknown_recall",
    "unknown_recall_possible_novel",
    "unknown_recall_possible_novel_or_ambiguous",
    "known_accuracy",
    "open_set_F1",
    "noise_gate_F1",
    "cluster_purity",
    "cluster_nmi",
)


def evaluate_single_rotation(
    manifest: pd.DataFrame,
    ids: np.ndarray,
    emb: np.ndarray,
    rotation_info: dict[str, Any],
    config: dict[str, Any],
    run_ablation: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train and evaluate one leave-k-classes-out rotation on cached embeddings."""
    seed = int(config["seed"]) + int(rotation_info["rotation"])
    rot_manifest = apply_split_map(manifest, rotation_info["split_map"])

    train = rot_manifest["split"].eq("train")
    val_known = rot_manifest["split"].eq("val_known")
    val_unknown = rot_manifest["split"].eq("val_unknown")
    test_known = rot_manifest["split"].eq("test_known")
    test_unknown = rot_manifest["split"].eq("test_unknown")

    train_species = train & rot_manifest["label"].ne("noise")
    val_known_species = val_known & rot_manifest["label"].ne("noise")
    train_labels = rot_manifest.loc[train_species, "label"].astype(str).to_numpy()
    train_emb = emb[train_species.to_numpy()]
    val_known_emb = emb[val_known_species.to_numpy()]
    val_known_labels = rot_manifest.loc[val_known_species, "label"].astype(str).to_numpy()
    val_unknown_emb = emb[val_unknown.to_numpy()]

    species = SpeciesHead(seed).fit(
        train_emb, train_labels, val_known_emb, val_known_labels
    )
    top1, probs = species.predict(emb)
    species_logits = species.predict_logits(emb)

    validation_rows = val_known | val_unknown
    validation_noise = (
        rot_manifest.loc[validation_rows, "label"].eq("noise").astype(int).to_numpy()
    )
    noise_labels = rot_manifest["label"].eq("noise").astype(int).to_numpy()
    noise_gate = NoiseGate(seed).fit(
        emb[train.to_numpy()],
        noise_labels[train.to_numpy()],
        emb[validation_rows.to_numpy()],
        validation_noise,
    )
    noise_prob = noise_gate.predict_noise_prob(emb)

    val_known_logits = species.predict_logits(val_known_emb)
    val_unknown_logits = species.predict_logits(val_unknown_emb)
    original_openset = OpenSetModel(
        config["k_neighbors"],
        seed,
        target_tpr=config["target_tpr"],
        noise_threshold=noise_gate.threshold,
        quality_threshold=config.get("quality_threshold", 0.35),
    ).fit(
        train_emb,
        train_labels,
        val_known_emb,
        val_unknown_emb,
        val_known_logits,
        val_unknown_logits,
    )

    validation_flags = np.concatenate([
        np.zeros(len(val_known_emb), dtype=int),
        np.ones(len(val_unknown_emb), dtype=int),
    ])
    original_val_scores = original_openset.score(
        np.vstack([val_known_emb, val_unknown_emb]),
        np.vstack([val_known_logits, val_unknown_logits]),
    )["combined"]
    original_val_auroc = novelty_metrics(
        validation_flags, original_val_scores
    )["novelty_auroc"]

    projection = SupConHead(
        dim=64, seed=seed, epochs=10
    ).fit(train_emb, LabelEncoder().fit_transform(train_labels))
    projected_train = projection.transform(train_emb)
    projected_known = projection.transform(val_known_emb)
    projected_unknown = projection.transform(val_unknown_emb)
    contrastive_openset = OpenSetModel(
        config["k_neighbors"],
        seed,
        target_tpr=config["target_tpr"],
        noise_threshold=noise_gate.threshold,
        quality_threshold=config.get("quality_threshold", 0.35),
    ).fit(
        projected_train,
        train_labels,
        projected_known,
        projected_unknown,
        val_known_logits,
        val_unknown_logits,
    )
    contrastive_val_scores = contrastive_openset.score(
        np.vstack([projected_known, projected_unknown]),
        np.vstack([val_known_logits, val_unknown_logits]),
    )["combined"]
    contrastive_val_auroc = novelty_metrics(
        validation_flags, contrastive_val_scores
    )["novelty_auroc"]

    use_contrastive = contrastive_val_auroc > original_val_auroc
    if use_contrastive:
        openset = contrastive_openset
        open_emb = projection.transform(emb)
    else:
        openset = original_openset
        open_emb = emb

    scores = openset.score(open_emb, species_logits)
    nearest, nearest_dist = openset.nearest(open_emb)
    verdict = openset.decide(
        open_emb,
        noise_prob,
        rot_manifest["quality"].fillna(0.5).to_numpy(),
        logits=species_logits,
    )

    test_mask = (test_known & rot_manifest["label"].ne("noise")) | test_unknown
    test_true_unknown = test_unknown[test_mask].to_numpy().astype(int)
    test_indices = np.flatnonzero(test_mask.to_numpy())
    nov = novelty_metrics(test_true_unknown, scores["combined"][test_indices])

    known_mask = test_known & rot_manifest["label"].ne("noise")
    known_indices = np.flatnonzero(known_mask.to_numpy())
    true_known = rot_manifest.loc[known_mask, "label"].astype(str).to_numpy()
    pred_known = top1[known_indices]
    known_acc = known_accuracy(true_known, pred_known)

    verdict_binary = np.where(
        verdict[test_indices] == "possible_novel", "__unknown__", "known"
    )
    true_binary = np.where(test_true_unknown == 1, "__unknown__", "known")
    open_f1 = open_set_f1(true_binary, verdict_binary)

    unknown_indices = np.flatnonzero(test_unknown.to_numpy())
    unknown_verdicts = verdict[unknown_indices]
    unknown_recall_novel = float(np.mean(unknown_verdicts == "possible_novel"))
    unknown_recall_novel_or_ambig = float(
        np.mean(np.isin(unknown_verdicts, ["possible_novel", "ambiguous"]))
    )

    known_verdicts = verdict[known_indices]
    verdict_confusion = {
        "true_known": {
            v: int(np.sum(known_verdicts == v)) for v in VERDICT_ORDER
        },
        "true_unknown": {
            v: int(np.sum(unknown_verdicts == v)) for v in VERDICT_ORDER
        },
    }

    noise_eval_mask = test_known | test_unknown
    noise_eval_indices = np.flatnonzero(noise_eval_mask.to_numpy())
    noise_true = (
        rot_manifest.loc[noise_eval_mask, "label"].eq("noise").astype(int).to_numpy()
    )
    noise_pred = (noise_prob[noise_eval_indices] >= noise_gate.threshold).astype(int)
    noise_f1 = float(f1_score(noise_true, noise_pred, zero_division=0))

    test_unknown_labels = rot_manifest.loc[test_unknown, "label"].astype(str).to_numpy()
    test_unknown_emb = l2(emb[test_unknown.to_numpy()])
    min_cluster_size = min(
        int(config.get("cluster_min_size", 5)),
        max(2, len(test_unknown_labels) // 2),
    )
    clusters = HDBSCAN(
        min_cluster_size=min_cluster_size,
        metric="euclidean",
    ).fit_predict(test_unknown_emb)
    purity_nmi = purity_and_nmi(test_unknown_labels, clusters)
    hdbscan_n_clusters = int(len({c for c in clusters if c != -1}))
    hdbscan_noise_fraction = float(np.mean(clusters == -1))

    rot_metrics: dict[str, Any] = {
        "rotation": int(rotation_info["rotation"]),
        "repeat": int(rotation_info["repeat"]),
        "fold": int(rotation_info["fold"]),
        "test_unknown_classes": rotation_info["test_unknown_classes"],
        "val_unknown_classes": rotation_info["val_unknown_classes"],
        "known_classes": rotation_info["known_classes"],
        "test_known_samples": int(known_mask.sum()),
        "test_unknown_samples": int(test_unknown.sum()),
        **nov,
        "unknown_recall_possible_novel": unknown_recall_novel,
        "unknown_recall_possible_novel_or_ambiguous": unknown_recall_novel_or_ambig,
        "known_accuracy": known_acc,
        "open_set_F1": open_f1,
        "noise_gate_F1": noise_f1,
        **purity_nmi,
        "hdbscan_n_clusters": hdbscan_n_clusters,
        "hdbscan_noise_fraction": hdbscan_noise_fraction,
        "verdict_confusion": verdict_confusion,
        "lower_threshold": float(openset.lower_threshold),
        "upper_threshold": float(openset.upper_threshold),
        "noise_gate_threshold": float(noise_gate.threshold),
        "noise_gate_validation_F1": float(noise_gate.validation_f1),
        "open_set_representation": (
            "SupCon projection" if use_contrastive else "PANNs CNN14 embeddings"
        ),
        "validation_novelty_auroc": {
            "panns": float(original_val_auroc),
            "supcon": float(contrastive_val_auroc),
        },
    }

    if run_ablation:
        test_emb = emb[test_mask.to_numpy()]
        test_flags = test_unknown.loc[test_mask].to_numpy().astype(int)
        test_logits = species.predict_logits(test_emb)
        original_test_scores = original_openset.score(test_emb, test_logits)
        test_scores = {
            name: original_test_scores[name]
            for name in ("knn", "maha", "energy", "msp", "combined")
        }
        test_scores["logistic_combiner"] = original_openset.score_logistic_combiner(
            test_emb, test_logits
        )
        rot_metrics["ablation"] = ablation_table(
            train_emb,
            train_labels,
            val_known_emb,
            val_unknown_emb,
            test_emb,
            test_flags,
            test_scores,
            val_known_logits,
            val_unknown_logits,
            test_logits,
        )

    artifacts = {
        "manifest": rot_manifest,
        "species": species,
        "noise_gate": noise_gate,
        "openset": openset,
        "projection": projection if use_contrastive else None,
        "use_contrastive": use_contrastive,
        "scores": scores,
        "nearest": nearest,
        "nearest_dist": nearest_dist,
        "verdict": verdict,
        "probs": probs,
        "top1": top1,
        "noise_prob": noise_prob,
        "test_mask": test_mask,
        "test_unknown": test_unknown,
        "test_known": test_known,
    }
    return rot_metrics, artifacts


def aggregate_rotation_metrics(rotation_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-rotation metrics into mean +/- std headline summaries."""
    if not rotation_results:
        raise ValueError("rotation_results must not be empty")

    headline_summary: dict[str, dict[str, float]] = {}
    scalar_summary: dict[str, float] = {}
    for key in HEADLINE_METRIC_KEYS:
        values = np.array([float(r[key]) for r in rotation_results], dtype=float)
        mean_val = float(np.mean(values))
        std_val = float(np.std(values, ddof=0))
        headline_summary[key] = {"mean": mean_val, "std": std_val}
        scalar_summary[key] = mean_val
        scalar_summary[f"{key}_std"] = std_val

    ablation_rows: list[dict[str, Any]] = []
    if all("ablation" in r for r in rotation_results):
        grouped: dict[tuple[str, bool], list[float]] = {}
        for r in rotation_results:
            for row in r["ablation"]["table"]:
                pair = (str(row["score"]), bool(row["with_contrastive"]))
                grouped.setdefault(pair, []).append(float(row["novelty_auroc"]))
        for (score_name, with_contrastive), vals in grouped.items():
            arr = np.asarray(vals, dtype=float)
            ablation_rows.append({
                "score": score_name,
                "with_contrastive": with_contrastive,
                "novelty_auroc_mean": float(np.mean(arr)),
                "novelty_auroc_std": float(np.std(arr, ddof=0)),
            })

    compact_rotations = [
        {k: v for k, v in r.items() if k != "ablation"}
        for r in rotation_results
    ]

    result: dict[str, Any] = {
        "evaluation_protocol": "repeated_leave_k_classes_out",
        "num_rotations": len(rotation_results),
        **scalar_summary,
        "headline_metrics": headline_summary,
        "rotations": compact_rotations,
    }
    if ablation_rows:
        result["ablation"] = {
            "table": ablation_rows,
            "selection_is_test_independent": True,
        }
    return result
