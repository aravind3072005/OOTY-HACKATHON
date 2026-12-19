"""WHAT: Repeated leave-k-classes-out rotation evaluation for image embeddings.
WHY: A single unknown-class split on CUB-200 can look artificially easy or hard;
rotating held-out species across disjoint folds gives an honest mean +/- std benchmark.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder

from src.common.metrics import purity_and_nmi
from src.common.splits import apply_split_map, make_rotation_splits
from src.openset.model import OpenSetModel, l2
from src.vision.species_head import _fit_temperature, _softmax

METRIC_KEYS = (
    "novelty_auroc",
    "novelty_aupr",
    "fpr_at_95_tpr",
    "unknown_recall_possible_novel",
    "unknown_recall_possible_novel_or_ambiguous",
    "known_accuracy",
    "open_set_f1",
    "cluster_purity_test_unknown",
    "cluster_nmi_test_unknown",
)


def _batched_score_and_decide(
    model: OpenSetModel,
    emb: np.ndarray,
    noise_prob: np.ndarray,
    quality: np.ndarray,
    logits: np.ndarray,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Score and decide in batches to avoid large 3D Mahalanobis broadcast arrays."""
    scores: List[np.ndarray] = []
    verdicts: List[np.ndarray] = []
    for start in range(0, len(emb), batch_size):
        end = start + batch_size
        batch_scores = model.score(emb[start:end], logits=logits[start:end])
        scores.append(np.asarray(batch_scores["combined"], dtype=float))
        verdicts.append(
            np.asarray(
                model.decide(
                    emb[start:end],
                    noise_prob[start:end],
                    quality[start:end],
                    logits=logits[start:end],
                )
            )
        )
    return np.concatenate(scores), np.concatenate(verdicts)


def evaluate_single_image_rotation(
    manifest: pd.DataFrame,
    emb: np.ndarray,
    rotation_info: Dict[str, Any],
    seed: int = 42,
    quality_threshold: float = 0.25,
    noise_threshold: float = 0.8,
    cluster_min_size: int = 5,
) -> Dict[str, Any]:
    """Train and evaluate one leave-k-classes-out rotation on cached image embeddings."""
    rot_seed = seed + int(rotation_info["rotation"])
    rot_manifest = apply_split_map(manifest, rotation_info["split_map"])
    normalized = l2(emb)

    train_mask = (rot_manifest["split"] == "train").to_numpy()
    val_known_mask = (rot_manifest["split"] == "val_known").to_numpy()
    val_unknown_mask = (rot_manifest["split"] == "val_unknown").to_numpy()
    test_known_mask = (rot_manifest["split"] == "test_known").to_numpy()
    test_unknown_mask = (rot_manifest["split"] == "test_unknown").to_numpy()

    train_labels = rot_manifest.loc[train_mask, "label"].astype(str).to_numpy()
    val_known_labels = rot_manifest.loc[val_known_mask, "label"].astype(str).to_numpy()
    test_known_labels = rot_manifest.loc[test_known_mask, "label"].astype(str).to_numpy()
    test_unknown_labels = rot_manifest.loc[test_unknown_mask, "label"].astype(str).to_numpy()

    encoder = LabelEncoder().fit(sorted(set(train_labels)))
    y_train = encoder.transform(train_labels)
    classifier = LogisticRegression(
        max_iter=1000, random_state=rot_seed, class_weight="balanced"
    )
    classifier.fit(normalized[train_mask], y_train)
    class_names = np.asarray(encoder.classes_)

    val_logits = classifier.decision_function(normalized[val_known_mask])
    if val_logits.ndim == 1:
        val_logits = np.column_stack([-val_logits, val_logits])
    temperature = _fit_temperature(val_logits, encoder.transform(val_known_labels))

    val_unknown_logits = classifier.decision_function(normalized[val_unknown_mask])
    if val_unknown_logits.ndim == 1:
        val_unknown_logits = np.column_stack([-val_unknown_logits, val_unknown_logits])

    model = OpenSetModel(
        seed=rot_seed,
        noise_threshold=noise_threshold,
        quality_threshold=quality_threshold,
    ).fit(
        normalized[train_mask],
        train_labels,
        normalized[val_known_mask],
        normalized[val_unknown_mask],
        val_known_logits=val_logits,
        val_unknown_logits=val_unknown_logits,
    )

    test_mask = test_known_mask | test_unknown_mask
    test_emb = normalized[test_mask]
    test_logits = classifier.decision_function(test_emb)
    if test_logits.ndim == 1:
        test_logits = np.column_stack([-test_logits, test_logits])
    test_probs = _softmax(test_logits, temperature)
    top1_species = class_names[np.argmax(test_probs, axis=1)]

    test_quality = (
        rot_manifest.loc[test_mask, "quality"].fillna(1.0).astype(float).to_numpy()
        if "quality" in rot_manifest.columns
        else np.ones(int(np.sum(test_mask)), dtype=float)
    )
    test_noise = (
        rot_manifest.loc[test_mask, "noise_prob"].fillna(0.0).astype(float).to_numpy()
        if "noise_prob" in rot_manifest.columns
        else np.zeros(int(np.sum(test_mask)), dtype=float)
    )
    novelty, verdicts = _batched_score_and_decide(
        model, test_emb, test_noise, test_quality, test_logits
    )

    is_unknown_truth = (
        rot_manifest.loc[test_mask, "split"] == "test_unknown"
    ).to_numpy().astype(int)
    known_sub = is_unknown_truth == 0
    unknown_sub = is_unknown_truth == 1

    auroc = float(roc_auc_score(is_unknown_truth, novelty))
    aupr = float(average_precision_score(is_unknown_truth, novelty))
    threshold_95 = float(np.quantile(novelty[unknown_sub], 0.05))
    fpr_at_95 = float(np.mean(novelty[known_sub] >= threshold_95))

    unknown_verdicts = verdicts[unknown_sub]
    recall_novel = float(np.mean(unknown_verdicts == "possible_novel"))
    recall_novel_or_ambig = float(
        np.mean(np.isin(unknown_verdicts, ["possible_novel", "ambiguous"]))
    )

    known_verdicts = verdicts[known_sub]
    known_top1 = top1_species[known_sub]
    known_acc = float(np.mean((known_verdicts == "known") & (known_top1 == test_known_labels)))

    pred_unknown = (verdicts == "possible_novel").astype(int)
    tp = int(np.sum((is_unknown_truth == 1) & (pred_unknown == 1)))
    fp = int(np.sum((is_unknown_truth == 0) & (pred_unknown == 1)))
    fn = int(np.sum((is_unknown_truth == 1) & (pred_unknown == 0)))
    denom = 2 * tp + fp + fn
    f1 = float(2 * tp / denom) if denom else 0.0

    # Cluster test_unknown embeddings with HDBSCAN for purity/NMI.
    unk_emb = normalized[test_unknown_mask]
    if len(unk_emb) >= cluster_min_size:
        cluster_ids = HDBSCAN(min_cluster_size=cluster_min_size).fit_predict(unk_emb)
        cm = purity_and_nmi(test_unknown_labels, cluster_ids)
    else:
        cm = {"cluster_purity": 0.0, "cluster_nmi": 0.0}

    return {
        "rotation": int(rotation_info["rotation"]),
        "test_known_count": int(np.sum(known_sub)),
        "test_unknown_count": int(np.sum(unknown_sub)),
        "novelty_auroc": auroc,
        "novelty_aupr": aupr,
        "fpr_at_95_tpr": fpr_at_95,
        "unknown_recall_possible_novel": recall_novel,
        "unknown_recall_possible_novel_or_ambiguous": recall_novel_or_ambig,
        "known_accuracy": known_acc,
        "open_set_f1": f1,
        "cluster_purity_test_unknown": float(cm["cluster_purity"]),
        "cluster_nmi_test_unknown": float(cm["cluster_nmi"]),
    }


def run_image_rotation_evaluation(
    manifest_path: Path,
    embeddings_path: Path,
    output_path: Path,
    k_unknown_test: int = 20,
    val_unknown_count: int = 20,
    repeats: int = 1,
    seed: int = 42,
    dataset_name: str = "CUB-200-2011",
) -> Dict[str, Any]:
    """Run repeated leave-k-classes-out evaluation on aligned manifest + NPZ embeddings."""
    manifest = pd.read_parquet(manifest_path)
    with np.load(embeddings_path, allow_pickle=False) as archive:
        ids = archive["ids"].astype(str)
        emb = archive["emb"].astype(np.float32)
    id_to_idx = {obs_id: idx for idx, obs_id in enumerate(ids)}
    ordered_idx = [id_to_idx[str(obs_id)] for obs_id in manifest["obs_id"].astype(str)]
    aligned_emb = emb[ordered_idx]

    rotations = make_rotation_splits(
        manifest["label"].tolist(),
        k_unknown_test=k_unknown_test,
        val_unknown_count=val_unknown_count,
        repeats=repeats,
        seed=seed,
    )
    per_rotation = [
        evaluate_single_image_rotation(manifest, aligned_emb, rot, seed=seed)
        for rot in rotations
    ]
    summary = {
        key: {
            "mean": float(np.mean([r[key] for r in per_rotation])),
            "std": float(np.std([r[key] for r in per_rotation])),
            "min": float(np.min([r[key] for r in per_rotation])),
            "max": float(np.max([r[key] for r in per_rotation])),
        }
        for key in METRIC_KEYS
    }
    payload = {
        "dataset": dataset_name,
        "embedding_model": "imageomics/bioclip",
        "open_set_implementation": "shared OpenSetModel",
        "n_rotations": len(per_rotation),
        "k_unknown_test": k_unknown_test,
        "val_unknown_count": val_unknown_count,
        "repeats": repeats,
        "evaluation_protocol": (
            f"Leave-{k_unknown_test}-classes-out across {len(per_rotation)} rotations; "
            "thresholds calibrated from validation only."
        ),
        "summary": summary,
        "per_rotation": per_rotation,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/processed/image_manifest.parquet")
    parser.add_argument("--embeddings", default="data/embeddings/image/bioclip.npz")
    parser.add_argument("--output", default="outputs/metrics/image_rotation.json")
    parser.add_argument("--k_unknown", type=int, default=20)
    parser.add_argument("--val_unknown", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset_name", default="CUB-200-2011")
    args = parser.parse_args(argv)
    result = run_image_rotation_evaluation(
        Path(args.manifest),
        Path(args.embeddings),
        Path(args.output),
        k_unknown_test=args.k_unknown,
        val_unknown_count=args.val_unknown,
        repeats=args.repeats,
        seed=args.seed,
        dataset_name=args.dataset_name,
    )
    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
