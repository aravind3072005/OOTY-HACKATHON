"""Run the image discovery pipeline and fuse any supplied audio predictions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.clustering.cluster import cluster_novel_observations
from src.fusion.late_fusion import fuse_events
from src.vision.embeddings import embed_images
from src.vision.loader import MANIFEST_COLUMNS, build_image_manifest, save_split_definition
from src.vision.quality import add_quality_scores
from src.vision.robustness import evaluate_synthetic_robustness
from src.vision.species_head import load_known_classes, predict_images

PREDICTION_COLUMNS = (
    "obs_id", "modality", "verdict", "confidence", "top1_species", "top1_prob",
    "topk", "novelty_score", "score_components", "noise_prob", "quality",
    "nearest_species", "nearest_dist", "lineage", "lineage_match_level", "explanation",
)
CLUSTER_COLUMNS = (
    "cluster_id", "size", "member_obs_ids", "modality_mix", "explained_by",
    "artefact_score", "coherence", "priority_score",
)
FUSED_COLUMNS = (
    "event_id", "verdict", "confidence", "modalities_present", "conflict_flag",
    "ecological_plausibility", "species", "lineage", "cluster_id", "artefact_flag",
    "priority_score", "explanation",
)


def _parquet_engine() -> Any:
    """Load pandas only when a parquet read or write is required."""
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("The pipeline requires pandas and a parquet engine such as pyarrow.") from exc
    return pd


def _write_parquet(rows: List[Dict[str, Any]], path: Path, columns: Sequence[str]) -> None:
    """Write a contract parquet file and explain missing parquet support clearly."""
    pd = _parquet_engine()
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    for column in columns:
        if column not in frame.columns:
            frame[column] = None
    try:
        frame.loc[:, list(columns)].to_parquet(path, index=False)
    except (ImportError, ValueError) as exc:
        raise RuntimeError(
            "Writing parquet requires a supported engine (install pyarrow or fastparquet)."
        ) from exc


def _read_parquet(path: Path) -> List[Dict[str, Any]]:
    """Read parquet input while preserving null metadata."""
    pd = _parquet_engine()
    try:
        frame = pd.read_parquet(path)
    except (ImportError, ValueError) as exc:
        raise RuntimeError(f"Unable to read parquet file {path}; install pyarrow or fastparquet.") from exc
    return frame.where(pd.notna(frame), None).to_dict(orient="records")


def _image_files(path: Path) -> bool:
    """Check for supported images before starting an image-model download."""
    suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    return path.is_dir() and any(
        candidate.is_file() and candidate.suffix.lower() in suffixes
        for candidate in path.rglob("*")
    )


def _attach_audio_metadata(
    predictions: List[Dict[str, Any]], manifest: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Add event and ecological metadata needed for fusion to audio predictions."""
    by_id = {str(row.get("obs_id")): row for row in manifest}
    result = []
    for prediction in predictions:
        metadata = by_id.get(str(prediction.get("obs_id")), {})
        combined = {**metadata, **prediction}
        if not combined.get("event_id") and combined.get("obs_id"):
            combined["event_id"] = f"audio_event_{combined['obs_id']}"
        result.append(combined)
    return result


def _write_image_metrics(
    rows: List[Dict[str, Any]],
    predictions: List[Dict[str, Any]],
    cluster_metrics: Dict[str, Any],
    path: Path,
    robustness: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Report held-out novelty and known-species metrics without hiding missing classes."""
    by_id = {str(row["obs_id"]): row for row in predictions}
    scored = [
        row for row in rows
        if row.get("split") in {"test_known", "test_unknown"}
        and str(row["obs_id"]) in by_id
    ]
    unknown = [row for row in scored if row.get("split") == "test_unknown"]
    known = [row for row in scored if row.get("split") == "test_known"]
    true_unknown = np.asarray([row.get("split") == "test_unknown" for row in scored], dtype=int)
    novelty = np.asarray([float(by_id[str(row["obs_id"])]["novelty_score"]) for row in scored])
    metrics: Dict[str, Any] = {
        "novelty_auroc": None,
        "novelty_aupr": None,
        "fpr_at_95_tpr": None,
        "unknown_recall": None,
        "known_accuracy": None,
        "open_set_f1": None,
        "noise_gate_f1": None,
        "cluster_purity_test_unknown": cluster_metrics.get("cluster_purity"),
        "cluster_nmi_test_unknown": cluster_metrics.get("cluster_nmi"),
        "test_known_count": len(known),
        "test_unknown_count": len(unknown),
        "robustness_curves": (
            {
                "status": "complete",
                "blur": robustness["curves"]["blur"],
                "occlusion": robustness["curves"]["occlusion"],
                "darkening_noise": robustness["curves"]["darkening_noise"],
            }
            if robustness else {
                "status": "not_run",
                "reason": "Synthetic image degradation evaluation was skipped by request.",
                "blur": [], "occlusion": [], "darkening_noise": [],
            }
        ),
    }
    if len(set(true_unknown.tolist())) == 2:
        try:
            from sklearn.metrics import average_precision_score, roc_auc_score
            metrics["novelty_auroc"] = float(roc_auc_score(true_unknown, novelty))
            metrics["novelty_aupr"] = float(average_precision_score(true_unknown, novelty))
            unknown_scores = np.asarray([
                float(by_id[str(row["obs_id"])]["novelty_score"]) for row in unknown
            ])
            known_scores = np.asarray([
                float(by_id[str(row["obs_id"])]["novelty_score"]) for row in known
            ])
            threshold = float(np.quantile(unknown_scores, 0.05))
            metrics["fpr_at_95_tpr"] = float(np.mean(known_scores >= threshold))
        except ImportError as exc:
            raise ImportError("Open-set metrics require scikit-learn.") from exc
    if unknown:
        metrics["unknown_recall"] = float(np.mean([
            by_id[str(row["obs_id"])]["verdict"] == "possible_novel" for row in unknown
        ]))
    if known:
        correct = [
            by_id[str(row["obs_id"])]["verdict"] == "known"
            and by_id[str(row["obs_id"])]["top1_species"] == row.get("label")
            for row in known
        ]
        metrics["known_accuracy"] = float(np.mean(correct))
    relevant = [row for row in scored if row.get("split") in {"test_known", "test_unknown"}]
    if relevant:
        truth = np.asarray([row.get("split") == "test_unknown" for row in relevant], dtype=int)
        predicted = np.asarray([
            by_id[str(row["obs_id"])]["verdict"] == "possible_novel" for row in relevant
        ], dtype=int)
        tp = int(np.sum((truth == 1) & (predicted == 1)))
        fp = int(np.sum((truth == 0) & (predicted == 1)))
        fn = int(np.sum((truth == 1) & (predicted == 0)))
        denominator = 2 * tp + fp + fn
        metrics["open_set_f1"] = float(2 * tp / denominator) if denominator else 0.0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2, sort_keys=True)
    return metrics


def _load_audio_inputs(
    audio_predictions: Optional[Path], audio_manifest: Optional[Path]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load teammate-produced audio artifacts when available, without editing their code."""
    if not audio_predictions:
        return [], []
    predictions = _read_parquet(audio_predictions)
    if audio_manifest and not audio_manifest.is_file():
        raise FileNotFoundError(f"Audio manifest does not exist: {audio_manifest}")
    manifest = _read_parquet(audio_manifest) if audio_manifest else []
    return _attach_audio_metadata(predictions, manifest), manifest


def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute available image stages and gracefully include precomputed audio artifacts."""
    input_dir = Path(args.input_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    output_dir = Path(args.output_dir)
    data_dir = Path(args.data_dir)
    image_rows: List[Dict[str, Any]] = []
    split_definition: Dict[str, Any] = {}
    image_predictions: List[Dict[str, Any]] = []
    image_embeddings: Optional[np.ndarray] = None
    model_path = Path(args.model_path) if args.model_path else data_dir / "models" / "image_species_head.joblib"

    if _image_files(input_dir):
        image_rows, split_definition = build_image_manifest(
            input_dir,
            Path(args.metadata_csv) if args.metadata_csv else None,
            mode=args.mode,
            seed=args.seed,
            unknown_class_fraction=args.unknown_class_fraction,
        )
        add_quality_scores(image_rows)
        _write_parquet(
            [{key: row.get(key) for key in MANIFEST_COLUMNS} for row in image_rows],
            data_dir / "processed" / "image_manifest.parquet",
            MANIFEST_COLUMNS,
        )
        save_split_definition(data_dir / "splits" / "image_splits.json", split_definition)
        candidate_labels = (
            load_known_classes(model_path)
            if args.mode == "unlabeled"
            else split_definition["class_split_summary"]["known_classes"]
        )
        image_embeddings, taxonomy = embed_images(
            image_rows,
            data_dir / "embeddings" / "image" / f"{args.backbone}.npz",
            backbone=args.backbone,
            batch_size=args.batch_size,
            taxonomy_csv=Path(args.taxonomy_csv) if args.taxonomy_csv else None,
            candidate_labels=candidate_labels,
        )
        image_predictions, head_info = predict_images(
            image_rows,
            image_embeddings,
            taxonomy,
            backbone=args.backbone,
            model_path=model_path,
        )
        _write_parquet(
            image_predictions, output_dir / "predictions_image.parquet", PREDICTION_COLUMNS
        )
    else:
        head_info = None

    audio_predictions, audio_manifest = _load_audio_inputs(
        Path(args.audio_predictions) if args.audio_predictions else None,
        Path(args.audio_manifest) if args.audio_manifest else None,
    )
    if not image_predictions and not audio_predictions:
        raise ValueError(
            "No supported images or precomputed audio predictions were found. "
            "Audio model execution requires Laptop 1's implementation."
        )

    all_predictions = image_predictions + audio_predictions
    embedding_maps: Dict[str, Dict[str, np.ndarray]] = {}
    if image_embeddings is not None:
        embedding_maps["image"] = {
            str(row["obs_id"]): image_embeddings[index]
            for index, row in enumerate(image_rows)
        }
    if args.audio_embeddings:
        archive = np.load(Path(args.audio_embeddings), allow_pickle=False)
        audio_ids = archive["ids"].astype(str)
        audio_emb = archive["emb"]
        if len(audio_ids) != len(audio_emb):
            raise ValueError("Audio embedding ids and vectors have different lengths.")
        embedding_maps["audio"] = {
            obs_id: audio_emb[index] for index, obs_id in enumerate(audio_ids)
        }
    clusters, cluster_by_obs, cluster_metrics = cluster_novel_observations(
        all_predictions,
        embedding_maps,
        min_cluster_size=args.cluster_min_size,
        seed=args.seed,
        train_metadata=image_rows + audio_manifest,
    )
    _write_parquet(clusters, output_dir / "clusters.parquet", CLUSTER_COLUMNS)

    metadata_by_id = {str(row["obs_id"]): row for row in image_rows + audio_manifest}
    enriched = []
    for prediction in all_predictions:
        metadata = metadata_by_id.get(str(prediction.get("obs_id")), {})
        enriched.append({**metadata, **prediction})
    fused = fuse_events(
        enriched,
        train_metadata=[
            row for row in image_rows + audio_manifest
            if row.get("split") in (None, "train")
        ],
        cluster_by_obs=cluster_by_obs,
    )
    _write_parquet(fused, output_dir / "fused_events.parquet", FUSED_COLUMNS)
    robustness = None
    if image_rows and args.mode == "labeled" and not args.skip_robustness:
        robustness = evaluate_synthetic_robustness(
            image_rows,
            model_path,
            output_dir / "metrics",
            backbone=args.backbone,
            max_samples=args.robustness_max_samples,
            batch_size=args.batch_size,
            seed=args.seed,
        )
    metrics = _write_image_metrics(
        image_rows,
        image_predictions,
        cluster_metrics,
        output_dir / "metrics" / "image_openset.json",
        robustness=robustness,
    ) if image_rows and args.mode == "labeled" else None
    summary = {
        "image_observations": len(image_rows),
        "audio_predictions": len(audio_predictions),
        "clusters": len(clusters),
        "fused_events": len(fused),
        "head": head_info,
        "metrics": metrics,
        "limitations": [
            "Raw audio loading and inference are delegated to Laptop 1.",
            "Fake image event IDs are independent of audio; provide event_id in the metadata CSV to link modalities.",
            *(["Synthetic robustness curves were skipped by request."] if args.skip_robustness else []),
        ],
    }
    print(json.dumps(summary, indent=2))
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Define the command-line options for labeled or unlabelled image input."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True, help="Image dataset root, or folder containing images.")
    parser.add_argument("--mode", required=True, choices=("labeled", "unlabeled"))
    parser.add_argument("--metadata_csv", help="Optional CSV keyed by path, filename, or obs_id.")
    parser.add_argument("--taxonomy_csv", help="Optional CSV with label/class/order/family/genus columns.")
    parser.add_argument("--backbone", choices=("bioclip", "dinov2"), default="bioclip")
    parser.add_argument("--audio_predictions", help="Optional predictions_audio.parquet from Laptop 1.")
    parser.add_argument("--audio_manifest", help="Optional audio manifest parquet for event metadata.")
    parser.add_argument("--audio_embeddings", help="Optional Laptop 1 NPZ with ids and emb arrays.")
    parser.add_argument("--model_path", help="Fitted image head path used for labeled save/unlabeled load.")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--unknown_class_fraction", type=float, default=0.25)
    parser.add_argument("--cluster_min_size", type=int, default=5)
    parser.add_argument("--skip_robustness", action="store_true", help="Skip costly synthetic degradation evaluation.")
    parser.add_argument("--robustness_max_samples", type=int, default=200)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the CLI and surface input/dependency errors with a non-zero exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_pipeline(args)
    except (ImportError, FileNotFoundError, NotImplementedError, RuntimeError, ValueError) as exc:
        print(f"Pipeline error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
