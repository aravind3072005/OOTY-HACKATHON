"""WHAT: Define DataFrame column contracts. WHY: Catch schema mistakes early.

This module intentionally uses only standard exceptions and pandas, so it is
small enough for students to inspect and explain.
"""
from typing import Iterable
import pandas as pd


MANIFEST_COLUMNS = {
    "obs_id", "modality", "path", "label", "split", "site", "recorder_id",
    "timestamp", "habitat", "event_id", "quality",
}
PREDICTION_COLUMNS = {
    "obs_id", "modality", "verdict", "confidence", "top1_species",
    "top1_prob", "topk", "novelty_score", "score_components", "noise_prob",
    "quality", "nearest_species", "nearest_dist", "lineage",
    "lineage_match_level", "explanation",
}
FUSED_COLUMNS = {
    "event_id", "verdict", "confidence", "modalities_present", "conflict_flag",
    "ecological_plausibility", "species", "lineage", "cluster_id",
    "artefact_flag", "priority_score", "explanation",
}
CLUSTER_COLUMNS = {
    "cluster_id", "size", "member_obs_ids", "modality_mix", "explained_by",
    "artefact_score", "coherence", "priority_score",
}


def validate_columns(frame: pd.DataFrame, required: Iterable[str], name: str) -> None:
    """Raise a clear error if a required column is missing."""
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def validate_manifest(frame: pd.DataFrame) -> None:
    """Validate manifest columns and exact manifest modality values."""
    validate_columns(frame, MANIFEST_COLUMNS, "manifest")
    bad = set(frame["modality"].dropna()) - {"audio", "image"}
    if bad:
        raise ValueError(f"manifest has invalid modality values: {sorted(bad)}")


def validate_predictions(frame: pd.DataFrame) -> None:
    """Validate prediction columns and exact verdict values."""
    validate_columns(frame, PREDICTION_COLUMNS, "predictions")
    allowed = {"known", "possible_novel", "noise", "ambiguous"}
    bad = set(frame["verdict"].dropna()) - allowed
    if bad:
        raise ValueError(f"predictions has invalid verdict values: {sorted(bad)}")


def validate_fused(frame: pd.DataFrame) -> None:
    """Validate fused-event output columns."""
    validate_columns(frame, FUSED_COLUMNS, "fused_events")


def validate_clusters(frame: pd.DataFrame) -> None:
    """Validate cluster output columns."""
    validate_columns(frame, CLUSTER_COLUMNS, "clusters")

