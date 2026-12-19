"""Run real-data training/evaluation or prediction from an existing model bundle."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import pickle
import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import LabelEncoder

from src.common.splits import make_rotation_splits, save_splits
from src.common.io import write_parquet
from src.common.schema import validate_manifest, validate_predictions
from src.common.taxonomy import inherit_nearest_lineage
from src.audio.embeddings import embed_manifest
from src.audio.loaders import build_real_audio_manifest, load_audio_folder
from src.evaluation.robustness import robustness_report
from src.evaluation.rotation import (
    aggregate_rotation_metrics,
    evaluate_single_rotation,
)


def run_pipeline(data_root: str = "data", unlabelled: bool = False) -> dict:
    """Run data split, embedding, classification, open-set, and metrics stages."""
    config = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    data_root = Path(data_root)
    projection = None
    use_contrastive = False
    manifest_path = data_root / "processed" / "audio_manifest.parquet"
    xeno_csv = data_root / "processed" / "xenocanto.csv"
    if unlabelled:
        unlabelled_csv = data_root / "processed" / "unlabelled_audio.csv"
        manifest = (pd.read_csv(unlabelled_csv) if unlabelled_csv.exists()
                    else load_audio_folder(data_root / "raw" / "audio", unlabelled=True))
        manifest["modality"] = "audio"
    else:
        esc_root = data_root / "raw" / "esc50_source"
        if not esc_root.exists():
            raise FileNotFoundError(
                f"Real ESC-50 data is missing from {esc_root}. "
                "Synthetic audio is not used by this pipeline."
            )
        image_manifest_path = data_root / "processed" / "image_manifest.parquet"
        shared_meta_path = data_root / "processed" / "shared_metadata.parquet"
        if image_manifest_path.is_file():
            image_count = len(pd.read_parquet(image_manifest_path))
        elif shared_meta_path.is_file():
            shared_meta = pd.read_parquet(shared_meta_path)
            image_count = int((shared_meta["modality"] == "image").sum())
        else:
            image_count = 0
        manifest = build_real_audio_manifest(
            esc_root,
            xenocanto_csv if xeno_csv.is_file() else None,
            image_count=image_count,
            seed=config["seed"],
        )

    if unlabelled:
        if len(manifest) == 0:
            raise ValueError("Unlabelled mode found no audio paths")
        for col in ["quality", "label", "split", "site", "recorder_id", "timestamp",
                    "habitat", "event_id"]:
            if col not in manifest:
                manifest[col] = None if col != "quality" else 0.5

    ids, emb = embed_manifest(
        manifest, data_root / "embeddings" / "audio" / "panns_cnn14.npz")
    row_lookup = {str(r.obs_id): i for i, r in enumerate(manifest.itertuples(index=False))}
    emb = emb[np.array([row_lookup[str(x)] for x in ids])]

    if unlabelled:
        bundle_path = data_root / "processed" / "audio_model_bundle.pkl"
        if not bundle_path.is_file():
            raise FileNotFoundError(
                f"No trained audio model at {bundle_path}. Run the labelled "
                "real-data pipeline before requesting unlabelled predictions."
            )
        with bundle_path.open("rb") as stream:
            bundle = pickle.load(stream)
        species = bundle["species"]
        noise_gate = bundle["noise_gate"]
        openset = bundle["openset"]
        projection = bundle.get("projection")
        top1, probs = species.predict(emb)
        species_logits = species.predict_logits(emb)
        noise_prob = noise_gate.predict_noise_prob(emb)
        open_emb = projection.transform(emb) if projection is not None else emb
        scores = openset.score(open_emb, species_logits)
        nearest, nearest_dist = openset.nearest(open_emb)
        verdict = openset.decide(
            open_emb, noise_prob, manifest["quality"].fillna(0.5).to_numpy(),
            logits=species_logits,
        )
        topk_json = []
        for row in probs:
            order = np.argsort(row)[::-1][:5]
            topk_json.append(json.dumps([
                {"species": str(species.encoder.inverse_transform([i])[0]),
                 "prob": float(row[i])}
                for i in order
            ]))
        frame = pd.DataFrame({
            "obs_id": ids, "modality": "audio", "verdict": verdict,
            "confidence": np.clip(1.0 - scores["combined"], 0.0, 1.0),
            "top1_species": top1, "top1_prob": probs.max(axis=1),
            "topk": topk_json, "novelty_score": scores["combined"],
            "score_components": [
                json.dumps({key: float(scores[key][i])
                            for key in ("knn", "maha", "energy", "msp")})
                for i in range(len(ids))
            ],
            "noise_prob": noise_prob,
            "quality": manifest["quality"].fillna(0.5).to_numpy(),
            "nearest_species": nearest, "nearest_dist": nearest_dist,
            "lineage": [json.dumps(inherit_nearest_lineage(str(n))) for n in nearest],
            "lineage_match_level": [
                "species" if v == "known" else "nearest" for v in verdict
            ],
            "explanation": [
                "The clip is likely noise." if v == "noise"
                else "Low quality makes this observation ambiguous." if v == "ambiguous"
                else "The clip resembles an unknown biological class." if v == "possible_novel"
                else f"The clip is closest to known species {nearest[i]}."
                for i, v in enumerate(verdict)
            ],
        })
    else:
        rotations = make_rotation_splits(
            manifest["label"].tolist(),
            k_unknown_test=int(config.get("rotation_k_unknown_test", 3)),
            val_unknown_count=int(config.get("rotation_val_unknown_count", 2)),
            repeats=int(config.get("rotation_repeats", 2)),
            seed=int(config["seed"]),
        )
        rotation_results = []
        primary_artifacts = None
        for rot_info in rotations:
            rot_metrics, artifacts = evaluate_single_rotation(
                manifest, ids, emb, rot_info, config, run_ablation=True
            )
            rotation_results.append(rot_metrics)
            if primary_artifacts is None:
                primary_artifacts = artifacts

        assert primary_artifacts is not None
        manifest = primary_artifacts["manifest"]
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_parquet(manifest_path, index=False)
        save_splits(manifest, "audio", data_root / "splits" / "audio_splits.json")
        validate_manifest(manifest)

        species = primary_artifacts["species"]
        noise_gate = primary_artifacts["noise_gate"]
        openset = primary_artifacts["openset"]
        projection = primary_artifacts["projection"]
        use_contrastive = primary_artifacts["use_contrastive"]
        scores = primary_artifacts["scores"]
        nearest = primary_artifacts["nearest"]
        nearest_dist = primary_artifacts["nearest_dist"]
        verdict = primary_artifacts["verdict"]
        probs = primary_artifacts["probs"]
        top1 = primary_artifacts["top1"]
        noise_prob = primary_artifacts["noise_prob"]
        test_mask = primary_artifacts["test_mask"]
        test_known = primary_artifacts["test_known"]
        test_unknown = primary_artifacts["test_unknown"]

        confidence = np.where(verdict == "known", probs.max(axis=1),
                              1.0 - np.maximum(scores["combined"], noise_prob))
        topk_json = []
        for row in probs:
            order = np.argsort(row)[::-1][:5]
            names = [{"species": str(species.encoder.inverse_transform([i])[0]),
                      "prob": float(row[i])} for i in order]
            topk_json.append(json.dumps(names))
        lineage = [inherit_nearest_lineage(str(n)) for n in nearest]
        frame = pd.DataFrame({
            "obs_id": ids, "modality": "audio", "verdict": verdict,
            "confidence": np.clip(confidence, 0.0, 1.0),
            "top1_species": top1, "top1_prob": probs.max(axis=1),
            "topk": topk_json, "novelty_score": scores["combined"],
            "score_components": [
                json.dumps({"knn": float(scores["knn"][i]),
                            "maha": float(scores["maha"][i]),
                            "energy": float(scores["energy"][i]),
                            "msp": float(scores["msp"][i])})
                for i in range(len(ids))
            ],
            "noise_prob": noise_prob,
            "quality": manifest["quality"].fillna(0.5).to_numpy(),
            "nearest_species": nearest, "nearest_dist": nearest_dist,
            "lineage": [json.dumps(x) for x in lineage],
            "lineage_match_level": ["species" if v == "known" else "nearest"
                                    for v in verdict],
            "explanation": [
                "The clip is likely noise." if v == "noise"
                else "Low quality makes this observation ambiguous." if v == "ambiguous"
                else "The clip resembles an unknown biological class." if v == "possible_novel"
                else f"The clip is closest to known species {nearest[i]}."
                for i, v in enumerate(verdict)
            ],
        })

    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    validate_predictions(frame)
    write_parquet(frame, output_dir / "predictions_audio.parquet")

    if unlabelled:
        metrics = {"mode": "unlabelled", "prediction_count": int(len(frame))}
    else:
        aggregated = aggregate_rotation_metrics(rotation_results)
        metrics = {
            **aggregated,
            "primary_rotation": 0,
            "dataset": {
                "sources": ["ESC-50"] + (["Xeno-canto"] if xeno_csv.is_file() else []),
                "esc50": True,
                "xeno_canto": bool(xeno_csv.is_file()),
                "real_audio": True,
                "synthetic_audio": False,
                "synthetic_metadata": True,
                "total_samples": int(len(manifest)),
                "total_species": int(
                    manifest.loc[manifest["label"].ne("noise"), "label"].nunique()
                ),
                "primary_rotation_split_class_counts": {
                    split_name: manifest.loc[
                        manifest["split"] == split_name, "label"
                    ].value_counts().sort_index().to_dict()
                    for split_name in (
                        "train", "val_known", "val_unknown",
                        "test_known", "test_unknown",
                    )
                },
            },
            "embedding_model": "PANNs CNN14 (panns-inference)",
            "representation_selection": "validation novelty AUROC",
        }
        test_flags = test_unknown.loc[test_mask].to_numpy().astype(int)
        test_noise_manifest = manifest.loc[
            test_known & manifest["label"].eq("noise")
        ].reset_index(drop=True)
        metrics.update(robustness_report(
            manifest.loc[test_mask].reset_index(drop=True),
            test_flags,
            test_noise_manifest,
            openset,
            species,
            noise_gate,
            projection=projection if use_contrastive else None,
        ))
    metric_dir = output_dir / "metrics"
    metric_dir.mkdir(parents=True, exist_ok=True)
    if not unlabelled:
        (metric_dir / "audio_openset.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8")
        openset.save(data_root / "processed" / "openset_model.pkl")
        with (data_root / "processed" / "audio_model_bundle.pkl").open("wb") as stream:
            pickle.dump({
                "species": species,
                "noise_gate": noise_gate,
                "openset": openset,
                "projection": projection if use_contrastive else None,
            }, stream)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the real-data audio pipeline.")
    parser.add_argument(
        "--unlabelled",
        action="store_true",
        help="predict using a previously trained audio model bundle",
    )
    arguments = parser.parse_args()
    print(json.dumps(run_pipeline(unlabelled=arguments.unlabelled), indent=2))
