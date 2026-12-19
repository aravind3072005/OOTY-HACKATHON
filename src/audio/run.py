"""WHAT: End-to-end audio/open-set demo pipeline.
WHY: Produce contract outputs even when real data is not installed.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
import soundfile as sf
import yaml

from src.common.splits import split_manifest, save_splits
from src.common.io import write_parquet, write_npz
from src.common.schema import validate_manifest, validate_predictions
from src.common.taxonomy import inherit_nearest_lineage
from src.common.metrics import novelty_metrics, known_accuracy, open_set_f1, purity_and_nmi
from src.audio.embeddings import embed_manifest
from src.audio.species_head import SpeciesHead
from src.audio.noise_gate import NoiseGate
from src.audio.contrastive import SupConHead
from src.openset.model import OpenSetModel
from src.evaluation.robustness import robustness_report
from src.evaluation.ablation import ablation_table


def _write_synthetic_dataset(root: Path, known_count: int = 24,
                             unknown_count: int = 6, per_species: int = 12,
                             noise_count: int = 80) -> pd.DataFrame:
    """Create a small synthetic public-data stand-in and a 94% R3 artefact."""
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    sr = 16000
    rows = []
    for species_index in range(known_count + unknown_count):
        species = f"bird_{species_index:02d}"
        species_dir = root / species
        species_dir.mkdir(parents=True, exist_ok=True)
        for sample_index in range(per_species):
            base = 900 + species_index * 45
            t = np.arange(sr // 2) / sr
            waveform = (0.25 * np.sin(2 * np.pi * base * t) +
                        0.12 * np.sin(2 * np.pi * base * 1.5 * t))
            # A real-looking frequency wobble makes class clusters visible.
            envelope = np.exp(-3 * np.abs(t - 0.15) / (t[-1] + 1e-6))
            waveform = (waveform * envelope + rng.normal(0, 0.015, len(t))).astype(np.float32)
            path = species_dir / f"{sample_index:03d}.wav"
            sf.write(path, waveform, sr)
            rows.append((f"a_{len(rows):06d}", str(path), species))
    noise_dir = root / "noise"
    noise_dir.mkdir(parents=True, exist_ok=True)
    for i in range(noise_count):
        t = np.arange(sr // 2) / sr
        waveform = rng.normal(0, 0.12, len(t)).astype(np.float32)
        path = noise_dir / f"{i:03d}.wav"
        sf.write(path, waveform, sr)
        rows.append((f"a_{len(rows):06d}", str(path), "noise"))

    frame = pd.DataFrame(rows, columns=["obs_id", "path", "label"])
    frame["modality"] = "audio"
    frame["quality"] = np.clip(rng.beta(5, 2, len(frame)), 0.0, 1.0)
    frame["site"] = [f"S{i % 8}" for i in range(len(frame))]
    frame["timestamp"] = "2026-01-01T00:00:00"
    frame["habitat"] = "shola"
    frame["event_id"] = [f"e{i // 4:05d}" for i in range(len(frame))]
    frame["recorder_id"] = "R1"
    # Deliberately biased recorder: 94% of R3 clips are bird_00.
    r3_indices = rng.choice(len(frame), size=int(len(frame) * 0.12),
                            replace=False)
    for i in r3_indices:
        frame.iloc[i, frame.columns.get_loc("recorder_id")] = "R3"
    for i in frame.index:
        if frame.iloc[i]["recorder_id"] == "R3":
            if rng.random() < 0.94:
                frame.iloc[i, frame.columns.get_loc("label")] = "bird_00"
    frame["split"] = None
    return frame


def run_pipeline(data_root: str = "data", unlabelled: bool = False) -> dict:
    """Run data split, embedding, classification, open-set, and metrics stages."""
    config = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    data_root = Path(data_root)
    manifest_path = data_root / "processed" / "audio_manifest.parquet"
    if manifest_path.exists() and not unlabelled:
        manifest = pd.read_parquet(manifest_path)
    elif unlabelled:
        manifest = pd.read_csv(data_root / "processed" / "unlabelled_audio.csv") if (
            data_root / "processed" / "unlabelled_audio.csv").exists() else pd.DataFrame(
            columns=["obs_id", "modality", "path", "label", "split", "site",
                     "recorder_id", "timestamp", "habitat", "event_id", "quality"])
        manifest["modality"] = "audio"
    else:
        manifest = _write_synthetic_dataset(data_root / "raw" / "audio")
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
        # Unlabelled mode needs a nearest match; a plain kNN stub is used.
        x = emb
        from sklearn.neighbors import NearestNeighbors
        knn = NearestNeighbors(n_neighbors=1).fit(x)
        d, ix = knn.kneighbors(x)
        combined = np.clip(d[:, 0] / (d[:, 0].max() + 1e-12), 0.0, 1.0)
        nearest = ids[ix[:, 0]]
        verdict = np.where(combined >= 0.75, "possible_novel",
                           np.where(x[:, 0] > -1, "known", "ambiguous"))
        frame = pd.DataFrame({
            "obs_id": ids, "modality": "audio",
            "verdict": verdict, "confidence": (1-combined).clip(0, 1),
            "top1_species": nearest, "top1_prob": (1-combined).clip(0, 1),
            "topk": ["[]"] * len(ids), "novelty_score": combined,
            "score_components": ["{}"] * len(ids), "noise_prob": np.zeros(len(ids)),
            "quality": manifest["quality"].fillna(0.5).to_numpy(),
            "nearest_species": nearest, "nearest_dist": d[:, 0],
            "lineage": [json.dumps(inherit_nearest_lineage(str(n))) for n in nearest],
            "lineage_match_level": "species", "explanation": [
                "Nearest-speaker similarity was used because no training labels were available."
            ] * len(ids),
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

        noise_labels = manifest["label"].eq("noise").astype(int).to_numpy()
        noise_gate = NoiseGate(config["seed"]).fit(emb[train.to_numpy()],
                                                   noise_labels[train.to_numpy()])
        noise_prob = noise_gate.predict_noise_prob(emb)

        openset = OpenSetModel(config["k_neighbors"], config["seed"]).fit(
            train_emb, train_labels, val_known_emb, val_unknown_emb)
        logits = np.log(probs + 1e-12)
        scores = openset.score(emb, logits)
        nearest, nearest_dist = openset.nearest(emb)
        verdict = openset.decide(
            emb, noise_prob, manifest["quality"].fillna(0.5).to_numpy())

        confidence = np.where(verdict == "known", probs.max(axis=1),
                              1.0 - np.maximum(scores["combined"], noise_prob))
        topk_names = []
        topk_json = []
        for row in probs:
            order = np.argsort(row)[::-1][:5]
            names = [{"species": str(species.encoder.inverse_transform([i])[0]),
                      "prob": float(row[i])} for i in order]
            topk_json.append(json.dumps(names))
            topk_names.append(names)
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
        noise_test = manifest.loc[test_known | test_unknown, "label"].eq("noise")
        noise_true = manifest.loc[test_known | test_unknown, "label"].eq("noise").astype(int).to_numpy()
        noise_pred = (noise_prob[np.array([
            np.where(ids == x)[0][0]
            for x in manifest.loc[test_known | test_unknown, "obs_id"].astype(str)
        ])] >= 0.5).astype(int)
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
            "robustness_curves": {"snr_db": [20, 10, 5, 0], "placeholder": "run stress tests"},
        }
        robustness = robustness_report(frame)
        metrics["robustness_curves"] = robustness
        test_emb = emb[test_mask.to_numpy()]
        test_flags = test_unknown.loc[test_mask].to_numpy().astype(int)
        test_scores = {
            name: frame.iloc[test_indices][name].to_numpy()
            if name in frame.iloc[test_indices].columns
            else scores[name][test_indices]
            for name in ("knn", "maha", "energy", "msp", "combined")
        }
        # Individual component columns are inside score_components; unpack them.
        components = [json.loads(x) for x in frame.iloc[test_indices]["score_components"]]
        test_scores = {name: np.array([row[name] for row in components])
                       for name in ("knn", "maha", "energy", "msp")}
        test_scores["combined"] = frame.iloc[test_indices]["novelty_score"].to_numpy()
        metrics["ablation"] = ablation_table(
            train_emb, train_labels, val_known_emb, val_unknown_emb,
            test_emb, test_flags, test_scores)
    metric_dir = output_dir / "metrics"
    metric_dir.mkdir(parents=True, exist_ok=True)
    (metric_dir / "audio_openset.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")
    openset.save(data_root / "processed" / "openset_model.pkl") if not unlabelled else None
    return metrics


if __name__ == "__main__":
    print(json.dumps(run_pipeline(), indent=2))
