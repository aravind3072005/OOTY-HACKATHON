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

from src.common.splits import split_manifest, save_splits
from src.common.io import write_parquet
from src.common.schema import validate_manifest, validate_predictions
from src.common.taxonomy import inherit_nearest_lineage
from src.common.metrics import novelty_metrics, known_accuracy, open_set_f1, purity_and_nmi
from src.audio.embeddings import embed_manifest
from src.audio.loaders import build_real_audio_manifest, load_audio_folder
from src.audio.species_head import SpeciesHead
from src.audio.noise_gate import NoiseGate
from src.audio.contrastive import SupConHead
from src.openset.model import OpenSetModel
from src.evaluation.robustness import robustness_report
from src.evaluation.ablation import ablation_table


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
        image_count = (
            len(pd.read_parquet(image_manifest_path))
            if image_manifest_path.is_file() else 0
        )
        manifest = build_real_audio_manifest(
            esc_root,
            xenocanto_csv if xeno_csv.is_file() else None,
            image_count=image_count,
            seed=config["seed"],
        )
        manifest = split_manifest(
            manifest, "audio", config["seed"], config["unknown_class_fraction"])
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_parquet(manifest_path, index=False)
        save_splits(manifest, "audio", data_root / "splits" / "audio_splits.json")
        validate_manifest(manifest)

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
        train = manifest["split"].eq("train")
        val_known = manifest["split"].eq("val_known")
        val_unknown = manifest["split"].eq("val_unknown")
        test_known = manifest["split"].eq("test_known")
        test_unknown = manifest["split"].eq("test_unknown")

        train_species = train & manifest["label"].ne("noise")
        val_known_species = val_known & manifest["label"].ne("noise")
        train_labels = manifest.loc[train_species, "label"].astype(str).to_numpy()
        train_emb = emb[train_species.to_numpy()]
        val_known_emb = emb[val_known_species.to_numpy()]
        val_known_labels = manifest.loc[val_known_species, "label"].astype(str).to_numpy()
        val_unknown_emb = emb[val_unknown.to_numpy()]

        species = SpeciesHead(config["seed"]).fit(
            train_emb, train_labels,
            val_known_emb, val_known_labels)
        top1, probs = species.predict(emb)
        species_logits = species.predict_logits(emb)
        validation_rows = val_known | val_unknown
        validation_noise = manifest.loc[validation_rows, "label"].eq("noise").astype(int).to_numpy()

        noise_labels = manifest["label"].eq("noise").astype(int).to_numpy()
        noise_gate = NoiseGate(config["seed"]).fit(emb[train.to_numpy()],
                                                   noise_labels[train.to_numpy()],
                                                   emb[validation_rows.to_numpy()],
                                                   validation_noise)
        noise_prob = noise_gate.predict_noise_prob(emb)

        val_known_logits = species.predict_logits(val_known_emb)
        val_unknown_logits = species.predict_logits(val_unknown_emb)
        openset = OpenSetModel(
            config["k_neighbors"], config["seed"],
            target_tpr=config["target_tpr"],
            noise_threshold=noise_gate.threshold,
            quality_threshold=config.get("quality_threshold", 0.35),
        ).fit(
            train_emb, train_labels, val_known_emb, val_unknown_emb,
            val_known_logits, val_unknown_logits)
        original_openset = openset
        validation_flags = np.concatenate([
            np.zeros(len(val_known_emb), dtype=int),
            np.ones(len(val_unknown_emb), dtype=int),
        ])
        original_validation_scores = openset.score(
            np.vstack([val_known_emb, val_unknown_emb]),
            np.vstack([val_known_logits, val_unknown_logits]),
        )["combined"]
        original_validation_auroc = novelty_metrics(
            validation_flags, original_validation_scores
        )["novelty_auroc"]

        projection = SupConHead(
            dim=64, seed=config["seed"], epochs=10
        ).fit(train_emb, LabelEncoder().fit_transform(train_labels))
        projected_train = projection.transform(train_emb)
        projected_known = projection.transform(val_known_emb)
        projected_unknown = projection.transform(val_unknown_emb)
        contrastive_openset = OpenSetModel(
            config["k_neighbors"], config["seed"],
            target_tpr=config["target_tpr"],
            noise_threshold=noise_gate.threshold,
            quality_threshold=config.get("quality_threshold", 0.35),
        ).fit(
            projected_train, train_labels, projected_known, projected_unknown,
            val_known_logits, val_unknown_logits)
        contrastive_validation_scores = contrastive_openset.score(
            np.vstack([projected_known, projected_unknown]),
            np.vstack([val_known_logits, val_unknown_logits]),
        )["combined"]
        contrastive_validation_auroc = novelty_metrics(
            validation_flags, contrastive_validation_scores
        )["novelty_auroc"]
        use_contrastive = contrastive_validation_auroc > original_validation_auroc
        if use_contrastive:
            openset = contrastive_openset
            open_emb = projection.transform(emb)
        else:
            open_emb = emb
        scores = openset.score(open_emb, species_logits)
        nearest, nearest_dist = openset.nearest(open_emb)
        verdict = openset.decide(
            open_emb, noise_prob, manifest["quality"].fillna(0.5).to_numpy(),
            logits=species_logits)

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
        test_mask = (test_known & manifest["label"].ne("noise")) | test_unknown
        test_true_unknown = test_unknown[test_mask].to_numpy().astype(int)
        test_frame_ids = manifest.loc[test_mask, "obs_id"].astype(str).to_numpy()
        test_indices = np.array([np.where(ids == x)[0][0] for x in test_frame_ids])
        y_unknown = test_true_unknown
        s = frame.iloc[test_indices]["novelty_score"].to_numpy()
        nov = novelty_metrics(y_unknown, s)
        known_ids = manifest.loc[test_known & manifest["label"].ne("noise"), "obs_id"].astype(str).to_numpy()
        known_indices = np.array([np.where(ids == x)[0][0] for x in known_ids])
        true_known = manifest.loc[test_known & manifest["label"].ne("noise"), "label"].astype(str).to_numpy()
        pred_known = frame.iloc[known_indices]["top1_species"].to_numpy()
        known_acc = known_accuracy(true_known, pred_known)
        verdict_binary = np.where(
            frame.iloc[test_indices]["verdict"].to_numpy() == "possible_novel",
            "__unknown__", "known")
        true_binary = np.where(test_true_unknown == 1, "__unknown__", "known")
        open_f1 = open_set_f1(true_binary, verdict_binary)
        noise_eval_mask = test_known | test_unknown
        noise_true = manifest.loc[noise_eval_mask, "label"].eq("noise").astype(int).to_numpy()
        noise_eval_indices = np.array([
            np.where(ids == x)[0][0]
            for x in manifest.loc[noise_eval_mask, "obs_id"].astype(str)
        ])
        noise_pred = (noise_prob[noise_eval_indices] >= noise_gate.threshold).astype(int)
        from sklearn.metrics import f1_score
        noise_f1 = float(f1_score(noise_true, noise_pred, zero_division=0))
        test_labels = manifest.loc[test_unknown, "label"].astype(str).to_numpy()
        test_unknown_emb = emb[test_unknown.to_numpy()]
        from sklearn.cluster import KMeans
        cluster_count = min(10, len(test_labels))
        clusters = KMeans(n_clusters=cluster_count, random_state=config["seed"], n_init=10).fit_predict(test_unknown_emb)
        purity_nmi = purity_and_nmi(test_labels, clusters)
        metrics = {
            **nov,
            "unknown_recall": nov["unknown_recall"],
            "known_accuracy": known_acc,
            "open_set_F1": open_f1,
            "noise_gate_F1": noise_f1,
            **purity_nmi,
            "lower_threshold": openset.lower_threshold,
            "upper_threshold": openset.upper_threshold,
            "noise_gate_threshold": noise_gate.threshold,
            "noise_gate_validation_F1": noise_gate.validation_f1,
            "dataset": {
                "sources": ["ESC-50"],
                "esc50": True,
                "xeno_canto": bool(xeno_csv.is_file()),
                "real_audio": True,
                "synthetic_audio": False,
                "synthetic_metadata": True,
                "test_samples": int(test_mask.sum()),
                "test_species": int(manifest.loc[test_mask, "label"].nunique()),
                "split_class_counts": {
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
            "open_set_representation": (
                "SupCon projection" if use_contrastive else "PANNs CNN14 embeddings"
            ),
            "representation_selection": "validation novelty AUROC",
            "validation_novelty_auroc": {
                "panns": original_validation_auroc,
                "supcon": contrastive_validation_auroc,
            },
        }
        test_emb = emb[test_mask.to_numpy()]
        test_flags = test_unknown.loc[test_mask].to_numpy().astype(int)
        original_test_scores = original_openset.score(
            test_emb, species.predict_logits(test_emb)
        )
        test_scores = {
            name: original_test_scores[name]
            for name in ("knn", "maha", "energy", "msp", "combined")
        }
        metrics["ablation"] = ablation_table(
            train_emb, train_labels, val_known_emb, val_unknown_emb,
            test_emb, test_flags, test_scores,
            species.predict_logits(val_known_emb),
            species.predict_logits(val_unknown_emb),
            species.predict_logits(test_emb))
        metrics["ablation"]["selection_is_test_independent"] = True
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
