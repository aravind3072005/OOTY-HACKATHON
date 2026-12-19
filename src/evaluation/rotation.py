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
    "unknown_recall_possible_novel",
    "unknown_recall_possible_novel_or_ambiguous",
    "unknown_recall_at_95tpr",
    "known_accuracy",
    "open_set_F1",
    "noise_gate_F1",
    "cluster_purity",
    "cluster_nmi",
)

TPR_TRADEOFF_GRID = (0.98, 0.95, 0.92, 0.90, 0.85, 0.80)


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
    val_bio_mask = (val_known_species | val_unknown).to_numpy()
    val_bio_quantile = float(config.get("noise_bio_quantile", 0.98))
    val_bio_threshold = float(np.quantile(noise_prob[val_bio_mask], val_bio_quantile))
    strict_noise_threshold = max(float(noise_gate.threshold), val_bio_threshold)
    quality_threshold = float(config.get("quality_threshold", 0.35))

    # Fit PANNs OpenSetModel first at default target_tpr to score validation sets.
    base_openset = OpenSetModel(
        config["k_neighbors"],
        seed,
        target_tpr=config["target_tpr"],
        noise_threshold=strict_noise_threshold,
        quality_threshold=quality_threshold,
    ).fit(
        train_emb,
        train_labels,
        val_known_emb,
        val_unknown_emb,
        val_known_logits,
        val_unknown_logits,
    )

    val_known_scores = base_openset.score(val_known_emb, val_known_logits)["combined"]
    val_unknown_scores = base_openset.score(val_unknown_emb, val_unknown_logits)["combined"]
    val_known_noise = noise_gate.predict_noise_prob(val_known_emb)
    val_unknown_noise = noise_gate.predict_noise_prob(val_unknown_emb)
    val_known_q = rot_manifest.loc[val_known_species, "quality"].fillna(0.5).to_numpy()
    val_unknown_q = rot_manifest.loc[val_unknown, "quality"].fillna(0.5).to_numpy()

    def _decide_with_cutoff(sc, np_arr, q_arr, cutoff):
        v = np.full(len(sc), "ambiguous", dtype=object)
        is_n = np_arr >= strict_noise_threshold
        v[is_n] = "noise"
        safe = (~is_n) & (q_arr >= quality_threshold)
        v[safe & (sc <= cutoff)] = "known"
        v[safe & (sc >= cutoff)] = "possible_novel"
        return v

    # Validation-only selection of target_tpr along the known/unknown trade-off.
    best_val_f1 = -1.0
    selected_target_tpr = float(config["target_tpr"])
    for cand_tpr in TPR_TRADEOFF_GRID:
        cand_cutoff = float(np.quantile(val_known_scores, cand_tpr))
        vk_pred = _decide_with_cutoff(val_known_scores, val_known_noise, val_known_q, cand_cutoff)
        vu_pred = _decide_with_cutoff(val_unknown_scores, val_unknown_noise, val_unknown_q, cand_cutoff)
        val_pred_bin = np.where(
            np.concatenate([vk_pred, vu_pred]) == "possible_novel", "__unknown__", "known"
        )
        val_true_bin = np.concatenate([
            np.full(len(vk_pred), "known", dtype=object),
            np.full(len(vu_pred), "__unknown__", dtype=object),
        ])
        cand_f1 = open_set_f1(val_true_bin, val_pred_bin)
        if cand_f1 > best_val_f1:
            best_val_f1 = cand_f1
            selected_target_tpr = float(cand_tpr)

    # Use PANNs embeddings as the single consistent primary open-set model.
    openset = OpenSetModel(
        config["k_neighbors"],
        seed,
        target_tpr=selected_target_tpr,
        noise_threshold=strict_noise_threshold,
        quality_threshold=quality_threshold,
    ).fit(
        train_emb,
        train_labels,
        val_known_emb,
        val_unknown_emb,
        val_known_logits,
        val_unknown_logits,
    )
    original_openset = openset
    open_emb = emb

    scores = openset.score(open_emb, species_logits)
    nearest, nearest_dist = openset.nearest(open_emb)
    qualities = rot_manifest["quality"].fillna(0.5).to_numpy()
    verdict = openset.decide(
        open_emb,
        noise_prob,
        qualities,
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
    noise_pred = (noise_prob[noise_eval_indices] >= strict_noise_threshold).astype(int)
    noise_f1 = float(f1_score(noise_true, noise_pred, zero_division=0))
    noise_default_pred = (noise_prob[noise_eval_indices] >= noise_gate.threshold).astype(int)
    noise_default_f1 = float(f1_score(noise_true, noise_default_pred, zero_division=0))

    unknown_noise_probs = noise_prob[unknown_indices]
    unknown_noise_stats = {
        "mean": float(np.mean(unknown_noise_probs)),
        "p90": float(np.quantile(unknown_noise_probs, 0.90)),
        "frac_ge_default_threshold": float(np.mean(unknown_noise_probs >= noise_gate.threshold)),
        "frac_ge_strict_threshold": float(np.mean(unknown_noise_probs >= strict_noise_threshold)),
    }

    tpr_tradeoff: list[dict[str, float]] = []
    for cand_tpr in TPR_TRADEOFF_GRID:
        cand_cutoff = float(np.quantile(val_known_scores, cand_tpr))
        tk_pred = _decide_with_cutoff(
            scores["combined"][known_indices],
            noise_prob[known_indices],
            qualities[known_indices],
            cand_cutoff,
        )
        tu_pred = _decide_with_cutoff(
            scores["combined"][unknown_indices],
            noise_prob[unknown_indices],
            qualities[unknown_indices],
            cand_cutoff,
        )
        cand_bin = np.where(
            np.concatenate([tk_pred, tu_pred]) == "possible_novel", "__unknown__", "known"
        )
        cand_true = np.concatenate([
            np.full(len(tk_pred), "known", dtype=object),
            np.full(len(tu_pred), "__unknown__", dtype=object),
        ])
        tpr_tradeoff.append({
            "target_tpr": float(cand_tpr),
            "known_verdict_rate": float(np.mean(tk_pred == "known")),
            "unknown_recall_possible_novel": float(np.mean(tu_pred == "possible_novel")),
            "unknown_as_known_rate": float(np.mean(tu_pred == "known")),
            "open_set_F1": open_set_f1(cand_true, cand_bin),
        })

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
        "unknown_recall_at_95tpr": float(nov["unknown_recall"]),
        "unknown_recall_possible_novel": unknown_recall_novel,
        "unknown_recall_possible_novel_or_ambiguous": unknown_recall_novel_or_ambig,
        "known_accuracy": known_acc,
        "open_set_F1": open_f1,
        "noise_gate_F1": noise_f1,
        "noise_gate_default_F1": noise_default_f1,
        **purity_nmi,
        "hdbscan_n_clusters": hdbscan_n_clusters,
        "hdbscan_noise_fraction": hdbscan_noise_fraction,
        "verdict_confusion": verdict_confusion,
        "unknown_noise_stats": unknown_noise_stats,
        "tpr_tradeoff": tpr_tradeoff,
        "selected_target_tpr": selected_target_tpr,
        "lower_threshold": float(openset.lower_threshold),
        "upper_threshold": float(openset.upper_threshold),
        "noise_gate_threshold": float(noise_gate.threshold),
        "strict_noise_threshold": float(strict_noise_threshold),
        "noise_gate_validation_F1": float(noise_gate.validation_f1),
        "open_set_representation": "PANNs CNN14 embeddings",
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
        "projection": None,
        "use_contrastive": False,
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
