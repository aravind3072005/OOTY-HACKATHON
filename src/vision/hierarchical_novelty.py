"""WHAT: Hierarchical family-vs-species novelty signal for open-set image discovery.
WHY: An unseen species from a known family often spreads probability across related
species in that family, yielding high family confidence but low species confidence.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder

from src.common.metrics import open_set_f1
from src.openset.model import OpenSetModel, l2
from src.vision.species_head import _fit_temperature, _softmax


def compute_hierarchical_novelty(
    class_probabilities: np.ndarray,
    class_families: Sequence[Optional[str]],
) -> np.ndarray:
    """Return P_family_max * (1 - P_species_max), high when family is clear but species is not."""
    probs = np.asarray(class_probabilities, dtype=float)
    if probs.ndim != 2 or probs.shape[1] != len(class_families):
        raise ValueError("class_probabilities columns must align with class_families")
    family_groups: Dict[str, List[int]] = {}
    for idx, fam in enumerate(class_families):
        key = str(fam) if fam else f"__unknown_fam_{idx}"
        family_groups.setdefault(key, []).append(idx)
    family_probs = np.column_stack([
        probs[:, indices].sum(axis=1) for indices in family_groups.values()
    ])
    p_family_max = np.max(family_probs, axis=1)
    p_species_max = np.max(probs, axis=1)
    return np.clip(p_family_max * (1.0 - p_species_max), 0.0, 1.0)


def evaluate_hierarchical_novelty(
    manifest_path: Path,
    embeddings_path: Path,
    taxonomy_path: Path,
    output_path: Path,
    seed: int = 42,
    target_tpr: float = 0.80,
) -> Dict[str, Any]:
    """Compare OpenSetModel alone, hierarchical novelty alone, and validation-tuned combination."""
    manifest = pd.read_parquet(manifest_path)
    with np.load(embeddings_path, allow_pickle=False) as archive:
        ids = archive["ids"].astype(str)
        emb = archive["emb"].astype(np.float32)
    id_to_idx = {obs_id: idx for idx, obs_id in enumerate(ids)}
    ordered_idx = [id_to_idx[str(obs_id)] for obs_id in manifest["obs_id"].astype(str)]
    normalized = l2(emb[ordered_idx])

    tax_df = pd.read_csv(taxonomy_path)
    fam_map = {str(r["label"]): (None if pd.isna(r["family"]) else str(r["family"])) for _, r in tax_df.iterrows()}

    train_mask = (manifest["split"] == "train").to_numpy()
    val_k_mask = (manifest["split"] == "val_known").to_numpy()
    val_u_mask = (manifest["split"] == "val_unknown").to_numpy()
    test_k_mask = (manifest["split"] == "test_known").to_numpy()
    test_u_mask = (manifest["split"] == "test_unknown").to_numpy()

    train_labels = manifest.loc[train_mask, "label"].astype(str).to_numpy()
    val_k_labels = manifest.loc[val_k_mask, "label"].astype(str).to_numpy()

    encoder = LabelEncoder().fit(sorted(set(train_labels)))
    classifier = LogisticRegression(max_iter=1000, random_state=seed, class_weight="balanced")
    classifier.fit(normalized[train_mask], encoder.transform(train_labels))
    class_names = [str(c) for c in encoder.classes_]
    class_families = [fam_map.get(c) for c in class_names]

    val_k_logits = classifier.decision_function(normalized[val_k_mask])
    temperature = _fit_temperature(val_k_logits, encoder.transform(val_k_labels))
    val_u_logits = classifier.decision_function(normalized[val_u_mask])

    openset = OpenSetModel(seed=seed, target_tpr=target_tpr).fit(
        normalized[train_mask],
        train_labels,
        normalized[val_k_mask],
        normalized[val_u_mask],
        val_known_logits=val_k_logits,
        val_unknown_logits=val_u_logits,
    )

    def _scores_for_mask(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sub_emb = normalized[mask]
        logits = classifier.decision_function(sub_emb)
        probs = _softmax(logits, temperature)
        hier = compute_hierarchical_novelty(probs, class_families)
        os_scores = np.concatenate([
            np.asarray(openset.score(sub_emb[s:s + 512], logits=logits[s:s + 512])["combined"], dtype=float)
            for s in range(0, len(sub_emb), 512)
        ])
        return os_scores, hier

    vk_os, vk_hier = _scores_for_mask(val_k_mask)
    vu_os, vu_hier = _scores_for_mask(val_u_mask)
    tk_os, tk_hier = _scores_for_mask(test_k_mask)
    tu_os, tu_hier = _scores_for_mask(test_u_mask)

    ref_hier = np.sort(np.concatenate([vk_hier, vu_hier]))
    grid = np.linspace(0.0, 1.0, len(ref_hier))
    vk_h_norm = np.interp(vk_hier, ref_hier, grid)
    vu_h_norm = np.interp(vu_hier, ref_hier, grid)
    tk_h_norm = np.interp(tk_hier, ref_hier, grid)
    tu_h_norm = np.interp(tu_hier, ref_hier, grid)

    val_y = np.concatenate([np.zeros(len(vk_os), dtype=int), np.ones(len(vu_os), dtype=int)])
    test_y = np.concatenate([np.zeros(len(tk_os), dtype=int), np.ones(len(tu_os), dtype=int)])

    def _eval_pair(vk_s, vu_s, tk_s, tu_s) -> Dict[str, float]:
        val_s = np.concatenate([vk_s, vu_s])
        test_s = np.concatenate([tk_s, tu_s])
        cutoff = float(np.quantile(vk_s, target_tpr))
        val_pred = (val_s >= cutoff).astype(int)
        test_pred = (test_s >= cutoff).astype(int)
        return {
            "val_auroc": float(roc_auc_score(val_y, val_s)),
            "val_unknown_recall": float(np.mean(vu_s >= cutoff)),
            "val_open_set_f1": float(open_set_f1(val_y, val_pred)),
            "test_auroc": float(roc_auc_score(test_y, test_s)),
            "test_aupr": float(average_precision_score(test_y, test_s)),
            "test_unknown_recall": float(np.mean(tu_s >= cutoff)),
            "test_open_set_f1": float(open_set_f1(test_y, test_pred)),
        }

    openset_only = _eval_pair(vk_os, vu_os, tk_os, tu_os)
    hier_only = _eval_pair(vk_h_norm, vu_h_norm, tk_h_norm, tu_h_norm)

    best_w = 0.0
    best_val_f1 = -1.0
    weight_sweep = []
    for w in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        res = _eval_pair(
            (1.0 - w) * vk_os + w * vk_h_norm,
            (1.0 - w) * vu_os + w * vu_h_norm,
            (1.0 - w) * tk_os + w * tk_h_norm,
            (1.0 - w) * tu_os + w * tu_h_norm,
        )
        weight_sweep.append({"weight_hier": w, **res})
        if res["val_open_set_f1"] > best_val_f1:
            best_val_f1 = res["val_open_set_f1"]
            best_w = w

    best_combined = next(x for x in weight_sweep if x["weight_hier"] == best_w)
    report = {
        "dataset": "CUB-200-2011",
        "target_tpr": target_tpr,
        "openset_only": openset_only,
        "hierarchical_only": hier_only,
        "selected_weight_hier": best_w,
        "combined_selected": best_combined,
        "improves_val_unknown_recall": bool(best_combined["val_unknown_recall"] > openset_only["val_unknown_recall"]),
        "improves_test_unknown_recall": bool(best_combined["test_unknown_recall"] > openset_only["test_unknown_recall"]),
        "weight_sweep": weight_sweep,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/processed/image_manifest.parquet")
    parser.add_argument("--embeddings", default="data/embeddings/image/bioclip.npz")
    parser.add_argument("--taxonomy", default="data/processed/image_taxonomy.csv")
    parser.add_argument("--output", default="outputs/metrics/image_hierarchical_novelty.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target_tpr", type=float, default=0.80)
    args = parser.parse_args(argv)
    report = evaluate_hierarchical_novelty(
        Path(args.manifest),
        Path(args.embeddings),
        Path(args.taxonomy),
        Path(args.output),
        seed=args.seed,
        target_tpr=args.target_tpr,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
