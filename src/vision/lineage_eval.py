"""WHAT: Evaluate BioCLIP lineage recovery (class/order/family/genus) for held-out species.
WHY: When an unknown species cannot be named directly, recovering its true family or
genus ("closest to family X") is the headline image discovery feature.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import pandas as pd

from src.vision.taxonomy import RANKS, resolve_taxonomy


def evaluate_lineage_recovery(
    manifest_path: Path,
    predictions_path: Path,
    taxonomy_cache_path: Path,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compare predicted BioCLIP lineage against true taxonomy on test_unknown."""
    manifest = pd.read_parquet(manifest_path)
    predictions = pd.read_parquet(predictions_path)
    merged = manifest.merge(predictions, on="obs_id", suffixes=("_manifest", ""))

    unknown = merged[merged["split"] == "test_unknown"].copy()
    if unknown.empty:
        raise ValueError("No test_unknown observations found in manifest/predictions.")

    unknown_labels = sorted(unknown["label"].dropna().astype(str).unique().tolist())
    truth_rows = resolve_taxonomy(unknown_labels, cache_path=taxonomy_cache_path)
    truth_by_label = {str(row["label"]): row for row in truth_rows}

    def _score_subset(subset: pd.DataFrame) -> Dict[str, Any]:
        rank_stats: Dict[str, Any] = {}
        for rank in RANKS:
            correct = 0
            evaluated = 0
            for _, row in subset.iterrows():
                true_val = truth_by_label.get(str(row["label"]), {}).get(rank)
                if not true_val:
                    continue
                pred_lineage = json.loads(row["lineage"]) if isinstance(row["lineage"], str) else (row["lineage"] or {})
                pred_val = pred_lineage.get(rank)
                evaluated += 1
                if pred_val and str(pred_val).lower() == str(true_val).lower():
                    correct += 1
            rank_stats[rank] = {
                "evaluated": evaluated,
                "correct": correct,
                "recovery_rate": float(correct / evaluated) if evaluated else None,
            }
        return {"count": int(len(subset)), "ranks": rank_stats}

    possible_novel = unknown[unknown["verdict"] == "possible_novel"]
    report = {
        "dataset": "CUB-200-2011",
        "taxonomy_source": "iNaturalist taxonomy API + BioCLIP zero-shot",
        "test_unknown_all": _score_subset(unknown),
        "test_unknown_possible_novel": _score_subset(possible_novel),
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/processed/image_manifest.parquet")
    parser.add_argument("--predictions", default="outputs/predictions_image.parquet")
    parser.add_argument("--taxonomy_cache", default="data/processed/cub_all_taxonomy.csv")
    parser.add_argument("--output", default="outputs/metrics/image_lineage.json")
    args = parser.parse_args(argv)
    report = evaluate_lineage_recovery(
        Path(args.manifest),
        Path(args.predictions),
        Path(args.taxonomy_cache),
        Path(args.output),
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
