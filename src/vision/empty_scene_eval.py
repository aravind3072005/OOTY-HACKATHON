"""WHAT: Evaluate the BioCLIP empty-scene noise check on ~100 animal-free images.
WHY: CUB-200-2011 contains a bird in every frame, so we test animal-free
textured backgrounds separately to verify empty-scene rejection.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

from src.vision.embeddings import embed_images
from src.vision.loader import build_image_manifest
from src.vision.quality import add_quality_scores
from src.vision.species_head import load_known_classes, predict_images


def _make_animal_free_images(root: Path, count: int = 100, seed: int = 42) -> None:
    """Create 100 animal-free textured background images (foliage/sky/soil/bark)."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    palettes = [
        (34, 85, 42),    # forest foliage
        (110, 145, 180), # sky/mist
        (95, 75, 55),    # soil/bark
        (135, 135, 130), # rock/fog
    ]
    for i in range(count):
        base = np.array(palettes[i % len(palettes)], dtype=np.float32)
        # Multi-frequency smooth + fine texture so quality passes as a real sharp background.
        y, x = np.mgrid[0:128, 0:128]
        wave = 18.0 * np.sin((x + i * 7) / 9.0) * np.cos((y + i * 5) / 11.0)
        noise = rng.normal(0.0, 14.0, size=(128, 128, 3))
        img = np.clip(base[None, None, :] + wave[:, :, None] + noise, 0, 255).astype(np.uint8)
        Image.fromarray(img).save(root / f"empty_{i:03d}.jpg")


def run_empty_scene_test(
    model_path: Path = Path("data/models/image_species_head.joblib"),
    output_path: Path = Path("outputs/metrics/image_empty_scene.json"),
    count: int = 100,
) -> Dict[str, Any]:
    """Run unlabeled BioCLIP + OpenSetModel inference on 100 animal-free images."""
    known_classes = load_known_classes(model_path)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        img_dir = tmp_dir / "blanks"
        _make_animal_free_images(img_dir, count=count)
        rows, _ = build_image_manifest(img_dir, mode="unlabeled", seed=42)
        add_quality_scores(rows)
        emb, tax_preds = embed_images(
            rows,
            tmp_dir / "empty.npz",
            backbone="bioclip",
            batch_size=32,
            taxonomy_cache_path=Path("data/processed/image_taxonomy.csv"),
            candidate_labels=known_classes,
        )
        preds, head_info = predict_images(
            rows,
            emb,
            tax_preds,
            backbone="bioclip",
            model_path=model_path,
        )
    verdict_counts: Dict[str, int] = {"known": 0, "possible_novel": 0, "noise": 0, "ambiguous": 0}
    for p in preds:
        verdict_counts[p["verdict"]] = verdict_counts.get(p["verdict"], 0) + 1
    noise_probs = [float(p["noise_prob"]) for p in preds]
    qualities = [float(p["quality"]) for p in preds]
    report = {
        "count": len(preds),
        "noise_threshold": head_info.get("noise_threshold"),
        "quality_threshold": head_info.get("quality_threshold"),
        "verdict_counts": verdict_counts,
        "noise_rate": float(verdict_counts["noise"] / max(len(preds), 1)),
        "mean_empty_scene_prob": float(np.mean(noise_probs)),
        "min_empty_scene_prob": float(np.min(noise_probs)),
        "max_empty_scene_prob": float(np.max(noise_probs)),
        "mean_quality": float(np.mean(qualities)),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_empty_scene_test(), indent=2))
