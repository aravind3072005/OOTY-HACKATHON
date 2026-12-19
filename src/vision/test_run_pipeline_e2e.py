import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

from src.run_pipeline import main as run_pipeline_main


def _make_tiny_dataset(root: Path) -> None:
    rng = np.random.default_rng(123)
    for species in ("sp_a", "sp_b", "sp_c", "sp_d"):
        sp_dir = root / species
        sp_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(6):
            arr = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
            Image.fromarray(arr).save(sp_dir / f"img_{idx:02d}.jpg")


def _fake_embed_images(rows, output_path, **kwargs):
    del kwargs
    rng = np.random.default_rng(99)
    emb = rng.normal(size=(len(rows), 16)).astype(np.float32)
    ids = np.asarray([row["obs_id"] for row in rows], dtype=str)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, ids=ids, emb=emb)
    tax = [
        {
            "obs_id": row["obs_id"],
            "empty_scene_prob": 0.05,
            "taxon_suggestion": "sp_a",
            "lineage": {"class": "Aves", "order": "Passeriformes", "family": "Corvidae", "genus": "Corvus"},
            "lineage_match_level": "family",
        }
        for row in rows
    ]
    return emb, tax


def test_run_pipeline_labeled_unlabeled_and_audio_only(tmp_path: Path):
    img_dir = tmp_path / "images"
    _make_tiny_dataset(img_dir)
    unlabeled_dir = tmp_path / "unlabeled"
    unlabeled_dir.mkdir()
    Image.new("RGB", (32, 32), color=(120, 140, 160)).save(unlabeled_dir / "u1.jpg")
    Image.new("RGB", (32, 32), color=(100, 110, 120)).save(unlabeled_dir / "u2.jpg")
    empty_dir = tmp_path / "empty_images"
    empty_dir.mkdir()

    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"
    model_path = data_dir / "models" / "image_species_head.joblib"

    fake_tax = [
        {"label": sp, "class": "Aves", "order": "Passeriformes", "family": "Corvidae", "genus": "Corvus"}
        for sp in ("sp_a", "sp_b", "sp_c", "sp_d")
    ]
    with (
        patch("src.run_pipeline.embed_images", side_effect=_fake_embed_images),
        patch("src.run_pipeline.resolve_taxonomy", return_value=fake_tax),
    ):
        rc = run_pipeline_main([
            "--input_dir", str(img_dir),
            "--mode", "labeled",
            "--data_dir", str(data_dir),
            "--output_dir", str(out_dir),
            "--model_path", str(model_path),
            "--skip_robustness",
        ])
        assert rc == 0
        assert (out_dir / "predictions_image.parquet").is_file()
        assert (out_dir / "clusters.parquet").is_file()
        assert (out_dir / "fused_events.parquet").is_file()
        metrics = json.loads((out_dir / "metrics" / "image_openset.json").read_text(encoding="utf-8"))
        assert metrics["open_set_implementation"] == "shared"

        rc_unlabeled = run_pipeline_main([
            "--input_dir", str(unlabeled_dir),
            "--mode", "unlabeled",
            "--data_dir", str(data_dir),
            "--output_dir", str(out_dir),
            "--model_path", str(model_path),
        ])
        assert rc_unlabeled == 0

        audio_pred_path = tmp_path / "predictions_audio.parquet"
        pd.DataFrame([
            {
                "obs_id": "a_0001",
                "modality": "audio",
                "verdict": "known",
                "confidence": 0.9,
                "top1_species": "sp_a",
                "top1_prob": 0.95,
                "novelty_score": 0.1,
                "quality": 0.9,
                "lineage": json.dumps({"class": "Aves"}),
            }
        ]).to_parquet(audio_pred_path, index=False)
        rc_audio_only = run_pipeline_main([
            "--input_dir", str(empty_dir),
            "--mode", "unlabeled",
            "--data_dir", str(data_dir),
            "--output_dir", str(out_dir),
            "--audio_predictions", str(audio_pred_path),
        ])
        assert rc_audio_only == 0
        fused = pd.read_parquet(out_dir / "fused_events.parquet")
        assert len(fused) == 1
