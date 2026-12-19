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
from src.vision.taxonomy import resolve_taxonomy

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
        combined = dict(metadata)
        combined.update({
            key: value for key, value in prediction.items()
            if not _is_missing_metadata(value)
        })
        result.append(combined)
    return result


def _is_missing_metadata(value: Any) -> bool:
    """Treat nulls and parquet-produced floating NaNs consistently as missing."""
    if value is None:
        return True
    if isinstance(value, str):
        return not value
    return isinstance(value, (float, np.floating)) and bool(np.isnan(value))


def _apply_shared_fake_metadata(
    image_rows: List[Dict[str, Any]],
    audio_rows: List[Dict[str, Any]],
    seed: int,
    shared_metadata_path: Optional[Path] = None,
) -> List[str]:
    """Fill absent context fields from shared_metadata.parquet or make_fake_metadata.

    Image rows are mapped by sorted image path (the order produced by
    ``build_image_manifest``) so row ``i`` aligns 1-to-1 with row ``i`` of
    ``shared_metadata.parquet`` (``modality == 'image'``) and with
    ``make_fake_metadata(n_audio=2000, n_image=11788, seed=42)``.
    """
    if not image_rows and not audio_rows:
        return []
    using_shared_table = shared_metadata_path is not None and shared_metadata_path.is_file()
    if using_shared_table:
        pd = _parquet_engine()
        shared = pd.read_parquet(shared_metadata_path)
        shared_img = shared[shared["modality"] == "image"].to_dict(orient="records")
        shared_aud = shared[shared["modality"] == "audio"].to_dict(orient="records")
        if len(shared_img) >= len(image_rows) and len(shared_aud) >= len(audio_rows):
            fake_rows = {
                "image": shared_img[:len(image_rows)],
                "audio": shared_aud[:len(audio_rows)],
            }
        else:
            using_shared_table = False
    if not using_shared_table:
        from src.common.fake_metadata import make_fake_metadata

        fake_audio, fake_image = make_fake_metadata(
            n_audio=len(audio_rows), n_image=len(image_rows), seed=seed
        )
        fake_rows = {
            "audio": fake_audio.to_dict(orient="records"),
            "image": fake_image.to_dict(orient="records"),
        }
    if len(fake_rows["audio"]) != len(audio_rows) or len(fake_rows["image"]) != len(image_rows):
        raise RuntimeError("Shared fake-metadata helper returned mismatched row counts.")
    generated_fields: set[str] = set()
    has_existing_event_ids = any(
        not _is_missing_metadata(row.get("event_id"))
        for row in image_rows + audio_rows
    )
    # Sort image rows by path so shared_metadata row i maps deterministically to
    # sorted CUB image path i without altering the caller's list order.
    ordered_image_rows = sorted(image_rows, key=lambda row: str(row.get("path") or ""))
    for modality, rows in (("audio", audio_rows), ("image", ordered_image_rows)):
        for row, fake in zip(rows, fake_rows[modality]):
            for field in ("site", "recorder_id", "timestamp", "habitat"):
                if _is_missing_metadata(row.get(field)):
                    row[field] = fake[field]
                    generated_fields.add(field)
            if (using_shared_table or not has_existing_event_ids) and _is_missing_metadata(row.get("event_id")):
                row["event_id"] = fake["event_id"]
                generated_fields.add("event_id")
    return sorted(generated_fields)


def _write_image_metrics(
    rows: List[Dict[str, Any]],
    predictions: List[Dict[str, Any]],
    cluster_metrics: Dict[str, Any],
    path: Path,
    robustness: Optional[Dict[str, Any]] = None,
    dataset_name: str = "unspecified input dataset",
    backbone: str = "bioclip",
    synthetic_metadata_fields: Optional[List[str]] = None,
    head_info: Optional[Dict[str, Any]] = None,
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
        "unknown_recall_possible_novel": None,
        "unknown_recall_possible_novel_or_ambiguous": None,
        "known_accuracy": None,
        "open_set_f1": None,
        "verdict_confusion": None,
        "noise_gate_f1": None,
        "cluster_purity_test_unknown": cluster_metrics.get("cluster_purity"),
        "cluster_nmi_test_unknown": cluster_metrics.get("cluster_nmi"),
        "test_known_count": len(known),
        "test_unknown_count": len(unknown),
        "dataset": dataset_name,
        "evaluation_protocol": (
            "Class-disjoint test_known versus test_unknown; held-out dataset labels are "
            "not evidence of newly discovered species."
        ),
        "embedding_backbone": backbone,
        "embedding_model": (
            "imageomics/bioclip" if backbone == "bioclip" else "facebook/dinov2-base"
        ),
        "taxon_suggestion_model": "imageomics/bioclip zero-shot",
        "lineage_taxonomy_source": "iNaturalist taxonomy API",
        "species_head": "scikit-learn LogisticRegression with validation temperature scaling",
        "open_set_implementation": (head_info or {}).get("open_set_implementation"),
        "synthetic_metadata_fields": synthetic_metadata_fields or [],
        "robustness_curves": (
            {
                "status": "complete",
                "evaluation_type": "synthetic_image_degradations",
                "interpretation": "Diagnostic robustness only; not natural-image field performance.",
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
        possible_novel = [
            by_id[str(row["obs_id"])]["verdict"] == "possible_novel" for row in unknown
        ]
        possible_novel_or_ambiguous = [
            by_id[str(row["obs_id"])]["verdict"] in {"possible_novel", "ambiguous"}
            for row in unknown
        ]
        metrics["unknown_recall"] = float(np.mean(possible_novel))
        metrics["unknown_recall_possible_novel"] = metrics["unknown_recall"]
        metrics["unknown_recall_possible_novel_or_ambiguous"] = float(
            np.mean(possible_novel_or_ambiguous)
        )
    if scored:
        verdicts = ("known", "possible_novel", "noise", "ambiguous")
        metrics["verdict_confusion"] = {
            split_name: {
                verdict: sum(
                    1
                    for row in group
                    if by_id[str(row["obs_id"])]["verdict"] == verdict
                )
                for verdict in verdicts
            }
            for split_name, group in (("test_known", known), ("test_unknown", unknown))
        }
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
    audio_predictions, audio_manifest = _load_audio_inputs(
        Path(args.audio_predictions) if args.audio_predictions else None,
        Path(args.audio_manifest) if args.audio_manifest else None,
    )

    if _image_files(input_dir):
        image_rows, split_definition = build_image_manifest(
            input_dir,
            Path(args.metadata_csv) if args.metadata_csv else None,
            mode=args.mode,
            seed=args.seed,
            unknown_class_fraction=args.unknown_class_fraction,
        )
        add_quality_scores(image_rows)
        candidate_labels = (
            load_known_classes(model_path)
            if args.mode == "unlabeled"
            else split_definition["class_split_summary"]["known_classes"]
        )
    else:
        candidate_labels = []

    audio_metadata_rows = audio_manifest if audio_manifest else audio_predictions
    synthetic_metadata_fields = _apply_shared_fake_metadata(
        image_rows,
        audio_metadata_rows,
        args.seed,
        shared_metadata_path=data_dir / "processed" / "shared_metadata.parquet",
    )
    if audio_manifest:
        audio_predictions = _attach_audio_metadata(audio_predictions, audio_manifest)

    if image_rows:
        _write_parquet(
            [{key: row.get(key) for key in MANIFEST_COLUMNS} for row in image_rows],
            data_dir / "processed" / "image_manifest.parquet",
            MANIFEST_COLUMNS,
        )
        save_split_definition(data_dir / "splits" / "image_splits.json", split_definition)
        taxonomy_csv_path = Path(args.taxonomy_csv) if args.taxonomy_csv else None
        taxonomy_cache_path = data_dir / "processed" / "image_taxonomy.csv"
        image_embeddings, taxonomy_predictions = embed_images(
            image_rows,
            data_dir / "embeddings" / "image" / f"{args.backbone}.npz",
            backbone=args.backbone,
            batch_size=args.batch_size,
            taxonomy_csv=taxonomy_csv_path,
            taxonomy_cache_path=taxonomy_cache_path,
            candidate_labels=candidate_labels,
        )
        taxonomy_rows = resolve_taxonomy(
            candidate_labels,
            cache_path=taxonomy_cache_path,
            taxonomy_csv=taxonomy_csv_path,
        )
        taxonomy_by_label = {
            str(row["label"]): {
                rank: row.get(rank) for rank in ("class", "order", "family", "genus")
            }
            for row in taxonomy_rows
        }
        image_predictions, head_info = predict_images(
            image_rows,
            image_embeddings,
            taxonomy_predictions,
            backbone=args.backbone,
            taxonomy_by_label=taxonomy_by_label,
            model_path=model_path,
        )
        _write_parquet(
            image_predictions, output_dir / "predictions_image.parquet", PREDICTION_COLUMNS
        )
    else:
        head_info = None

    if not image_predictions and not audio_predictions:
        raise ValueError(
            "No supported images or precomputed audio predictions were found. "
            "Audio model execution requires Laptop 1's implementation."
        )

    metadata_rows = image_rows + audio_manifest
    metadata_by_id = {str(row["obs_id"]): row for row in metadata_rows}
    all_predictions = [
        {**metadata_by_id.get(str(row.get("obs_id")), {}), **row}
        for row in image_predictions + audio_predictions
    ]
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

    fused = fuse_events(
        all_predictions,
        train_metadata=[
            row for row in metadata_rows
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
            dataset_name=args.dataset_name or input_dir.name,
        )
    metrics = _write_image_metrics(
        image_rows,
        image_predictions,
        cluster_metrics,
        output_dir / "metrics" / "image_openset.json",
        robustness=robustness,
        dataset_name=args.dataset_name or input_dir.name,
        backbone=args.backbone,
        synthetic_metadata_fields=synthetic_metadata_fields,
        head_info=head_info,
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
            "Context fields supplied by src.common.fake_metadata are synthetic and are not field evidence.",
            "Observations without shared event_id are not included in event-level fusion.",
            *(["Synthetic robustness curves were skipped by request."] if args.skip_robustness else []),
        ],
        "synthetic_metadata_fields": synthetic_metadata_fields,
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
    parser.add_argument("--dataset_name", help="Dataset name recorded with the evaluation metrics.")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--batch_size", type=int, default=64)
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
