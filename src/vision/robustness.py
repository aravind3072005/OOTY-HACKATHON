"""Measure how image blur, occlusion, and low light affect open-set outputs."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from src.vision.embeddings import create_image_encoder
from src.vision.quality import image_quality_from_pil


def _degrade(image: Image.Image, kind: str, severity: float, seed: int) -> Image.Image:
    """Apply one reproducible synthetic camera-trap degradation."""
    severity = float(np.clip(severity, 0.0, 1.0))
    result = image.convert("RGB")
    if severity == 0.0:
        return result
    if kind == "blur":
        return result.filter(ImageFilter.GaussianBlur(radius=severity * 8.0))
    if kind == "occlusion":
        draw = ImageDraw.Draw(result)
        fraction = 0.5 * severity
        width, height = result.size
        patch_w = int(width * np.sqrt(fraction))
        patch_h = int(height * np.sqrt(fraction))
        rng = random.Random(seed)
        left = rng.randrange(max(1, width - patch_w + 1))
        top = rng.randrange(max(1, height - patch_h + 1))
        draw.rectangle((left, top, left + patch_w, top + patch_h), fill=(24, 24, 24))
        return result
    if kind == "darkening_noise":
        dark = np.asarray(ImageEnhance.Brightness(result).enhance(1.0 - 0.8 * severity), dtype=np.float32)
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, 32.0 * severity, size=dark.shape)
        return Image.fromarray(np.clip(dark + noise, 0, 255).astype(np.uint8))
    raise ValueError(f"Unknown synthetic degradation: {kind}")


def _balanced_sample(rows: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    """Select a deterministic, roughly class-balanced test subset."""
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        key = str(row.get("label") or row.get("split"))
        groups.setdefault(key, []).append(row)
    for values in groups.values():
        values.sort(key=lambda row: str(row.get("obs_id")))
    selected: List[Dict[str, Any]] = []
    while len(selected) < limit and any(groups.values()):
        for key in sorted(groups):
            if groups[key] and len(selected) < limit:
                selected.append(groups[key].pop(0))
    return selected


def _write_plot(results: Dict[str, Any], path: Path) -> None:
    """Save AUROC and known accuracy curves for the three degradation families."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Saving robustness plots requires matplotlib.") from exc
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    for kind, values in results.items():
        levels = [item["severity"] for item in values]
        axes[0].plot(levels, [item["novelty_auroc"] for item in values], marker="o", label=kind)
        axes[1].plot(levels, [item["known_accuracy"] for item in values], marker="o", label=kind)
    axes[0].set(title="Novelty AUROC vs image degradation", xlabel="Severity", ylabel="AUROC", ylim=(0, 1))
    axes[1].set(title="Known accuracy vs image degradation", xlabel="Severity", ylabel="Accuracy", ylim=(0, 1))
    for axis in axes:
        axis.grid(True, alpha=0.25)
        axis.legend()
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def evaluate_synthetic_robustness(
    rows: List[Dict[str, Any]],
    model_path: Path,
    output_dir: Path,
    backbone: str = "bioclip",
    max_samples: int = 200,
    batch_size: int = 16,
    seed: int = 42,
    dataset_name: str = "unspecified input dataset",
    levels: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> Dict[str, Any]:
    """Re-embed held-out known/unknown images after controlled degradations."""
    try:
        import joblib
        from sklearn.metrics import roc_auc_score
    except ImportError as exc:
        raise ImportError("Robustness evaluation requires joblib and scikit-learn.") from exc
    bundle = joblib.load(model_path)
    classifier = bundle["classifier"]
    open_set = bundle["open_set"]
    temperature = float(bundle["temperature"])
    head_info = dict(bundle.get("head_info", {}))
    quality_threshold = float(
        head_info.get("quality_threshold", getattr(open_set, "quality_threshold", 0.35))
    )
    ref_knn = getattr(open_set, "ref_knn", None)
    collapse_knn_cutoff = float(np.quantile(ref_knn, 0.85)) if ref_knn is not None and len(ref_knn) > 0 else 0.70
    collapse_prob_cutoff = 0.40
    sample = _balanced_sample([
        row for row in rows
        if row.get("split") in {"test_known", "test_unknown"}
    ], max_samples)
    if not sample:
        raise ValueError("Robustness evaluation needs held-out known and/or unknown images.")
    encoder = create_image_encoder(backbone)
    results: Dict[str, List[Dict[str, Any]]] = {}
    baseline_point: Optional[Dict[str, Any]] = None

    for kind in ("blur", "occlusion", "darkening_noise"):
        curve: List[Dict[str, Any]] = []
        for severity_index, severity in enumerate(levels):
            if float(severity) == 0.0 and baseline_point is not None:
                curve.append(dict(baseline_point))
                continue
            variants: List[Image.Image] = []
            qualities: List[float] = []
            for row in sample:
                with Image.open(row["path"]) as image:
                    degraded = _degrade(
                        image,
                        kind,
                        severity,
                        seed + severity_index * 1009 + sum(ord(ch) for ch in str(row["obs_id"])),
                    )
                    variants.append(degraded)
                    qualities.append(image_quality_from_pil(degraded)[0])
            qualities_arr = np.asarray(qualities, dtype=float)
            ambiguous_mask = qualities_arr < quality_threshold
            chunks = [
                encoder(variants[start:start + batch_size])
                for start in range(0, len(variants), batch_size)
            ]
            embeddings = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
            embeddings /= np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
            logits = classifier.decision_function(embeddings)
            if logits.ndim == 1:
                logits = np.column_stack([-logits, logits])
            score_parts = [
                open_set.score(embeddings[start:start + 512], logits=logits[start:start + 512])
                for start in range(0, len(embeddings), 512)
            ]
            scores = np.concatenate([np.asarray(p["combined"], dtype=float) for p in score_parts])
            knn_dists = np.concatenate([np.asarray(p["knn"], dtype=float) for p in score_parts])
            scaled_logits = logits / max(temperature, 1e-4)
            scaled_logits = scaled_logits - scaled_logits.max(axis=1, keepdims=True)
            exp_l = np.exp(scaled_logits)
            probs = exp_l / np.maximum(exp_l.sum(axis=1, keepdims=True), 1e-12)
            top1_probs = np.max(probs, axis=1)
            predicted_indices = np.argmax(probs, axis=1)
            predicted_classes = np.asarray(bundle["class_names"])[predicted_indices]
            collapse_mask = (top1_probs < collapse_prob_cutoff) & (knn_dists > collapse_knn_cutoff) & (qualities_arr < 0.85)
            ambiguous_mask = (qualities_arr < quality_threshold) | collapse_mask
            true_unknown = np.asarray([row.get("split") == "test_unknown" for row in sample], dtype=int)
            unknown_known_accuracy = [
                (not ambiguous_mask[i]) and (predicted_classes[i] == str(row.get("label")))
                for i, row in enumerate(sample) if row.get("split") == "test_known"
            ]
            confident_wrong = [
                (not ambiguous_mask[i]) and (predicted_classes[i] != str(row.get("label")))
                for i, row in enumerate(sample) if row.get("split") == "test_known"
            ]
            auroc = None
            if len(set(true_unknown.tolist())) == 2:
                auroc = float(roc_auc_score(true_unknown, scores))
            point = {
                "severity": float(severity),
                "novelty_auroc": auroc,
                "known_accuracy": float(np.mean(unknown_known_accuracy)) if unknown_known_accuracy else None,
                "confident_wrong_share": float(np.mean(confident_wrong)) if confident_wrong else None,
                "ambiguous_share": float(np.mean(ambiguous_mask)),
                "quality_threshold": quality_threshold,
                "sample_count": len(sample),
            }
            if float(severity) == 0.0:
                baseline_point = dict(point)
            curve.append(point)
        results[kind] = curve

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "image_robustness.json"
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump({
            "evaluation_type": "synthetic_image_degradations",
            "interpretation": "Diagnostic robustness only; not natural-image field performance.",
            "source_dataset": dataset_name,
            "backbone": backbone,
            "seed": seed,
            "curves": results,
        }, stream, indent=2)
    _write_plot(results, output_dir / "image_robustness.png")
    return {"json": str(json_path), "plot": str(output_dir / "image_robustness.png"), "curves": results}


if __name__ == "__main__":
    import argparse
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/processed/image_manifest.parquet")
    parser.add_argument("--model_path", default="data/models/image_species_head.joblib")
    parser.add_argument("--output_dir", default="outputs/metrics")
    parser.add_argument("--backbone", default="bioclip")
    parser.add_argument("--max_samples", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset_name", default="CUB-200-2011")
    parser.add_argument("--levels", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    args = parser.parse_args()
    manifest_rows = pd.read_parquet(args.manifest).to_dict(orient="records")
    out = evaluate_synthetic_robustness(
        manifest_rows,
        Path(args.model_path),
        Path(args.output_dir),
        backbone=args.backbone,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
        seed=args.seed,
        dataset_name=args.dataset_name,
        levels=args.levels,
    )
    print(json.dumps(out["curves"], indent=2))
