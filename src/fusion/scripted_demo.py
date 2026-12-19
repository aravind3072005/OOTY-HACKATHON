"""WHAT: Build and run a 30-event scripted fusion test under demo_data/.
WHY: Demonstrates agreement, blurry-vs-clear conflict, audio-only, image-only,
and a recurring novel cluster across sites without needing the full CUB set.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image, ImageFilter

from src.clustering.cluster import cluster_novel_observations
from src.fusion.late_fusion import fuse_events
from src.vision.quality import image_quality_from_pil


def build_and_run_scripted_demo(demo_dir: Path = Path("demo_data")) -> Dict[str, Any]:
    """Create ~50 small images and 30 scripted fusion events, then cluster and fuse."""
    rng = np.random.default_rng(42)
    img_dir = demo_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    observations: List[Dict[str, Any]] = []
    image_embeddings: Dict[str, np.ndarray] = {}
    image_count = 0

    def _save_small_image(name: str, blurry: bool = False) -> tuple[str, float]:
        nonlocal image_count
        arr = rng.integers(30, 225, size=(64, 64, 3), dtype=np.uint8)
        pil = Image.fromarray(arr)
        if blurry:
            pil = pil.filter(ImageFilter.GaussianBlur(radius=6.0))
        path = img_dir / name
        pil.save(path)
        image_count += 1
        return str(path), image_quality_from_pil(pil)[0]

    # 1. 8 agreement events (clear image + clear audio, both Aves known)
    for i in range(8):
        ev = f"demo_agree_{i:02d}"
        _, q = _save_small_image(f"agree_{i:02d}.jpg", blurry=False)
        observations.append({
            "obs_id": f"v_agree_{i:02d}", "modality": "image", "event_id": ev,
            "verdict": "known", "confidence": 0.90, "top1_species": "087.Mallard",
            "top1_prob": 0.92, "novelty_score": 0.10, "quality": q,
            "site": f"site_{(i % 3) + 1:02d}", "timestamp": f"2026-06-0{(i % 5) + 1}T07:15:00",
            "habitat": "wetland", "lineage": json.dumps({"class": "Aves", "order": "Anseriformes"}),
            "score_components": json.dumps({"knn": 0.12, "maha": 0.08, "energy": 0.15, "msp": 0.08}),
        })
        observations.append({
            "obs_id": f"a_agree_{i:02d}", "modality": "audio", "event_id": ev,
            "verdict": "known", "confidence": 0.86, "top1_species": "chirping_birds",
            "top1_prob": 0.88, "novelty_score": 0.14, "quality": 0.91,
            "site": f"site_{(i % 3) + 1:02d}", "timestamp": f"2026-06-0{(i % 5) + 1}T07:15:00",
            "habitat": "wetland", "lineage": json.dumps({"class": "Aves"}),
            "score_components": json.dumps({"knn": 0.16, "maha": 0.12, "energy": 0.20, "msp": 0.12}),
        })

    # 2. 6 conflict events (blurry image -> ambiguous vs clear audio -> known)
    for i in range(6):
        ev = f"demo_conflict_{i:02d}"
        _, q = _save_small_image(f"conflict_blur_{i:02d}.jpg", blurry=True)
        observations.append({
            "obs_id": f"v_conf_{i:02d}", "modality": "image", "event_id": ev,
            "verdict": "ambiguous", "confidence": 0.80, "top1_species": None,
            "nearest_species": "087.Mallard", "novelty_score": 0.45, "quality": q,
            "site": "site_02", "timestamp": f"2026-06-0{(i % 4) + 1}T18:30:00",
            "habitat": "shola", "lineage": json.dumps({"class": "Aves"}),
            "score_components": json.dumps({"knn": 0.48, "maha": 0.42, "energy": 0.50, "msp": 0.40}),
        })
        observations.append({
            "obs_id": f"a_conf_{i:02d}", "modality": "audio", "event_id": ev,
            "verdict": "known", "confidence": 0.92, "top1_species": "chirping_birds",
            "top1_prob": 0.94, "novelty_score": 0.11, "quality": 0.95,
            "site": "site_02", "timestamp": f"2026-06-0{(i % 4) + 1}T18:30:00",
            "habitat": "shola", "lineage": json.dumps({"class": "Aves"}),
            "score_components": json.dumps({"knn": 0.10, "maha": 0.12, "energy": 0.15, "msp": 0.06}),
        })

    # 3. 5 audio-only events
    for i in range(5):
        ev = f"demo_audio_only_{i:02d}"
        observations.append({
            "obs_id": f"a_only_{i:02d}", "modality": "audio", "event_id": ev,
            "verdict": "known", "confidence": 0.88, "top1_species": "crow",
            "top1_prob": 0.90, "novelty_score": 0.15, "quality": 0.89,
            "site": "site_01", "timestamp": f"2026-06-0{i + 1}T06:45:00",
            "habitat": "grassland", "lineage": json.dumps({"class": "Aves"}),
            "score_components": json.dumps({"knn": 0.14, "maha": 0.16, "energy": 0.21, "msp": 0.10}),
        })

    # 4. 5 image-only events
    for i in range(5):
        ev = f"demo_image_only_{i:02d}"
        _, q = _save_small_image(f"img_only_{i:02d}.jpg", blurry=False)
        observations.append({
            "obs_id": f"v_only_{i:02d}", "modality": "image", "event_id": ev,
            "verdict": "known", "confidence": 0.85, "top1_species": "017.Cardinal",
            "top1_prob": 0.91, "novelty_score": 0.12, "quality": q,
            "site": "site_03", "timestamp": f"2026-06-0{i + 1}T09:10:00",
            "habitat": "shola", "lineage": json.dumps({"class": "Aves", "family": "Cardinalidae"}),
            "score_components": json.dumps({"knn": 0.11, "maha": 0.13, "energy": 0.18, "msp": 0.09}),
        })

    # 5. 6 recurring novel cluster events across sites (two distinct novel clusters)
    novel_center_a = rng.normal(size=32).astype(np.float32)
    novel_center_b = -novel_center_a
    for i in range(6):
        ev = f"demo_novel_cluster_{i:02d}"
        obs_id = f"v_novel_{i:02d}"
        _, q = _save_small_image(f"novel_{i:02d}.jpg", blurry=False)
        center = novel_center_a if i < 3 else novel_center_b
        image_embeddings[obs_id] = (center + 0.03 * rng.normal(size=32)).astype(np.float32)
        observations.append({
            "obs_id": obs_id, "modality": "image", "event_id": ev,
            "verdict": "possible_novel", "confidence": 0.82, "top1_species": None,
            "nearest_species": "151.Black_capped_Vireo", "novelty_score": 0.89, "quality": q,
            "site": f"site_{(i % 3) + 1:02d}", "timestamp": f"2026-06-0{(i % 4) + 1}T11:20:00",
            "habitat": "shola", "lineage": json.dumps({"class": "Aves", "family": "Vireonidae"}),
            "score_components": json.dumps({"knn": 0.88, "maha": 0.90, "energy": 0.72, "msp": 0.85}),
        })

    # Top up to ~50 small images in demo_data/images/ as extra context frames.
    for i in range(25):
        _save_small_image(f"extra_frame_{i:02d}.jpg", blurry=False)

    clusters, cluster_by_obs, _ = cluster_novel_observations(
        observations,
        {"image": image_embeddings},
        min_cluster_size=3,
        seed=42,
    )
    fused = fuse_events(observations, cluster_by_obs=cluster_by_obs)
    summary = {
        "label": "scripted fusion test",
        "note": "Synthetic 30-event scripted fusion demo; not real biodiversity metrics.",
        "image_count": image_count,
        "event_count": len(fused),
        "cluster_count": len(clusters),
        "agreement_events": sum(
            1 for r in fused if len(json.loads(r["modalities_present"])) == 2 and not r["conflict_flag"]
        ),
        "conflict_events": sum(
            1 for r in fused if len(json.loads(r["modalities_present"])) == 2 and r["conflict_flag"]
        ),
        "audio_only_events": sum(1 for r in fused if json.loads(r["modalities_present"]) == ["audio"]),
        "image_only_events": sum(
            1 for r in fused if json.loads(r["modalities_present"]) == ["image"] and r["verdict"] == "known"
        ),
        "novel_cluster_events": sum(1 for r in fused if r["verdict"] == "possible_novel"),
        "fused_events": fused,
    }
    (demo_dir / "demo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    out = build_and_run_scripted_demo()
    print(json.dumps({k: v for k, v in out.items() if k != "fused_events"}, indent=2))
