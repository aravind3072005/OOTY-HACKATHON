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
from src.common.splits import apply_split_map, make_rotation_splits
from src.openset.model import OpenSetModel, l2
from src.vision.species_head import _fit_temperature, _softmax
from src.vision.taxonomy import resolve_taxonomy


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


def evaluate_hierarchical_rotations(
    manifest_path: Path,
    embeddings_path: Path,
    taxonomy_cache_path: Path,
    extra_taxonomy_path: Path,
    output_path: Path,
    k_unknown_test: int = 20,
    val_unknown_count: int = 20,
    repeats: int = 1,
    seed: int = 42,
    tpr_grid: Sequence[float] = (0.98, 0.95, 0.92, 0.90, 0.85, 0.80, 0.75, 0.70),
) -> Dict[str, Any]:
    """Run 10-rotation comparison of OpenSetModel alone vs hierarchical vs combined."""
    manifest = pd.read_parquet(manifest_path)
    with np.load(embeddings_path, allow_pickle=False) as archive:
        ids = archive["ids"].astype(str)
        emb = archive["emb"].astype(np.float32)
    id_to_idx = {obs_id: idx for idx, obs_id in enumerate(ids)}
    ordered_idx = [id_to_idx[str(obs_id)] for obs_id in manifest["obs_id"].astype(str)]
    normalized = l2(emb[ordered_idx])

    fam_map: Dict[str, Optional[str]] = {}
    for p in (extra_taxonomy_path, taxonomy_cache_path):
        if p.is_file():
            df = pd.read_csv(p)
            for _, r in df.iterrows():
                fam_map[str(r["label"])] = None if pd.isna(r["family"]) else str(r["family"])
    all_labels = sorted(manifest["label"].dropna().astype(str).unique().tolist())
    missing = [lbl for lbl in all_labels if lbl not in fam_map]
    if missing:
        for lbl in missing:
            try:
                for row in resolve_taxonomy([lbl], cache_path=taxonomy_cache_path):
                    fam_map[str(row["label"])] = row.get("family")
            except ValueError:
                fam_map[lbl] = None

    rotations = make_rotation_splits(
        manifest["label"].tolist(),
        k_unknown_test=k_unknown_test,
        val_unknown_count=val_unknown_count,
        repeats=repeats,
        seed=seed,
    )
    per_rotation: List[Dict[str, Any]] = []
    for rot in rotations:
        rot_seed = seed + int(rot["rotation"])
        rot_m = apply_split_map(manifest, rot["split_map"])
        tr = (rot_m["split"] == "train").to_numpy()
        vk = (rot_m["split"] == "val_known").to_numpy()
        vu = (rot_m["split"] == "val_unknown").to_numpy()
        tk = (rot_m["split"] == "test_known").to_numpy()
        tu = (rot_m["split"] == "test_unknown").to_numpy()

        tr_labels = rot_m.loc[tr, "label"].astype(str).to_numpy()
        vk_labels = rot_m.loc[vk, "label"].astype(str).to_numpy()
        enc = LabelEncoder().fit(sorted(set(tr_labels)))
        clf = LogisticRegression(max_iter=1000, random_state=rot_seed, class_weight="balanced")
        clf.fit(normalized[tr], enc.transform(tr_labels))
        class_fams = [fam_map.get(str(c)) for c in enc.classes_]

        vk_logits = clf.decision_function(normalized[vk])
        temp = _fit_temperature(vk_logits, enc.transform(vk_labels))
        vu_logits = clf.decision_function(normalized[vu])

        base_os = OpenSetModel(seed=rot_seed, target_tpr=0.95).fit(
            normalized[tr], tr_labels, normalized[vk], normalized[vu],
            val_known_logits=vk_logits, val_unknown_logits=vu_logits,
        )

        def _get(mask: np.ndarray):
            sub = normalized[mask]
            lg = clf.decision_function(sub)
            pr = _softmax(lg, temp)
            hr = compute_hierarchical_novelty(pr, class_fams)
            os_s = np.concatenate([
                np.asarray(base_os.score(sub[s:s + 512], logits=lg[s:s + 512])["combined"], dtype=float)
                for s in range(0, len(sub), 512)
            ])
            return os_s, hr

        vk_os, vk_h = _get(vk)
        vu_os, vu_h = _get(vu)
        tk_os, tk_h = _get(tk)
        tu_os, tu_h = _get(tu)

        ref_h = np.sort(np.concatenate([vk_h, vu_h]))
        grid = np.linspace(0.0, 1.0, len(ref_h))
        vk_hn, vu_hn = np.interp(vk_h, ref_h, grid), np.interp(vu_h, ref_h, grid)
        tk_hn, tu_hn = np.interp(tk_h, ref_h, grid), np.interp(tu_h, ref_h, grid)

        val_y = np.concatenate([np.zeros(len(vk_os), dtype=int), np.ones(len(vu_os), dtype=int)])
        test_y = np.concatenate([np.zeros(len(tk_os), dtype=int), np.ones(len(tu_os), dtype=int)])

        def _best_tpr_eval(vk_s, vu_s, tk_s, tu_s):
            val_s = np.concatenate([vk_s, vu_s])
            test_s = np.concatenate([tk_s, tu_s])
            best_f1, best_tpr, best_cut = -1.0, 0.80, float(np.quantile(vk_s, 0.80))
            for tpr in tpr_grid:
                cut = float(np.quantile(vk_s, tpr))
                f1_v = open_set_f1(val_y, (val_s >= cut).astype(int))
                if f1_v > best_f1:
                    best_f1, best_tpr, best_cut = f1_v, float(tpr), cut
            return {
                "target_tpr": best_tpr,
                "auroc": float(roc_auc_score(test_y, test_s)),
                "unknown_recall": float(np.mean(tu_s >= best_cut)),
                "open_set_f1": float(open_set_f1(test_y, (test_s >= best_cut).astype(int))),
            }

        os_res = _best_tpr_eval(vk_os, vu_os, tk_os, tu_os)
        h_res = _best_tpr_eval(vk_hn, vu_hn, tk_hn, tu_hn)

        best_w, best_comb_val_f1 = 0.0, -1.0
        for w in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
            vk_c = (1.0 - w) * vk_os + w * vk_hn
            vu_c = (1.0 - w) * vu_os + w * vu_hn
            val_s = np.concatenate([vk_c, vu_c])
            for tpr in tpr_grid:
                cut = float(np.quantile(vk_c, tpr))
                f1_v = open_set_f1(val_y, (val_s >= cut).astype(int))
                if f1_v > best_comb_val_f1:
                    best_comb_val_f1, best_w = f1_v, float(w)
        comb_res = _best_tpr_eval(
            (1.0 - best_w) * vk_os + best_w * vk_hn,
            (1.0 - best_w) * vu_os + best_w * vu_hn,
            (1.0 - best_w) * tk_os + best_w * tk_hn,
            (1.0 - best_w) * tu_os + best_w * tu_hn,
        )
        comb_res["weight_hier"] = best_w
        per_rotation.append({
            "rotation": int(rot["rotation"]),
            "openset_only": os_res,
            "hierarchical_only": h_res,
            "combined": comb_res,
        })

    def _agg(mode: str) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for metric in ("auroc", "unknown_recall", "open_set_f1"):
            vals = [r[mode][metric] for r in per_rotation]
            out[metric] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }
        return out

    summary = {
        "openset_only": _agg("openset_only"),
        "hierarchical_only": _agg("hierarchical_only"),
        "combined": _agg("combined"),
        "mean_selected_weight_hier": float(np.mean([r["combined"]["weight_hier"] for r in per_rotation])),
    }
    report = {
        "dataset": "CUB-200-2011",
        "n_rotations": len(per_rotation),
        "summary": summary,
        "per_rotation": per_rotation,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/processed/image_manifest.parquet")
    parser.add_argument("--embeddings", default="data/embeddings/image/bioclip.npz")
    parser.add_argument("--taxonomy", default="data/processed/image_taxonomy.csv")
    parser.add_argument("--all_taxonomy", default="data/processed/cub_all_taxonomy.csv")
    parser.add_argument("--output", default="outputs/metrics/image_hierarchical_novelty.json")
    parser.add_argument("--mode", choices=("single", "rotations"), default="single")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target_tpr", type=float, default=0.80)
    args = parser.parse_args(argv)
    if args.mode == "rotations":
        report = evaluate_hierarchical_rotations(
            Path(args.manifest),
            Path(args.embeddings),
            Path(args.all_taxonomy),
            Path(args.taxonomy),
            Path(args.output),
            seed=args.seed,
        )
        print(json.dumps(report["summary"], indent=2))
        return 0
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
