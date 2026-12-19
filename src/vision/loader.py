"""Load image folders into the shared observation-manifest shape."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MANIFEST_COLUMNS = (
    "obs_id", "modality", "path", "label", "split", "site", "recorder_id",
    "timestamp", "habitat", "event_id", "quality",
)


def _read_metadata(csv_path: Optional[Path]) -> Dict[str, Dict[str, str]]:
    """Index optional CSV metadata by filename, relative path, or observation ID."""
    if csv_path is None:
        return {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not rows.fieldnames:
            raise ValueError("Metadata CSV must have a header row.")
        result: Dict[str, Dict[str, str]] = {}
        for row in rows:
            key = row.get("path") or row.get("filename") or row.get("obs_id")
            if key:
                result[Path(key).as_posix().lower()] = {
                    str(k): (v or "").strip() for k, v in row.items() if k
                }
                result[Path(key).name.lower()] = result[Path(key).as_posix().lower()]
        return result


def _lookup_metadata(
    index: Dict[str, Dict[str, str]], relative_path: str, obs_id: str
) -> Dict[str, str]:
    """Find a CSV row using common keys without requiring a particular CSV layout."""
    return (
        index.get(relative_path.lower())
        or index.get(Path(relative_path).name.lower())
        or index.get(obs_id.lower())
        or {}
    )


def _fake_metadata(relative_path: str, seed: int) -> Dict[str, str]:
    """Create reproducible stand-in field metadata until real metadata is available."""
    digest = hashlib.sha1(f"{seed}:{relative_path}".encode("utf-8")).hexdigest()
    site_number = int(digest[:2], 16) % 8 + 1
    camera_number = int(digest[2:4], 16) % 12 + 1
    day_number = int(digest[4:8], 16) % 365
    minute_of_day = int(digest[8:12], 16) % (24 * 60)
    timestamp = datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(
        days=day_number, minutes=minute_of_day
    )
    site = f"site_{site_number:02d}"
    # Keep events local in time and site; real event IDs should come from the CSV.
    event_bucket = minute_of_day // 10
    event_id = f"img_{site}_{day_number:03d}_{event_bucket:02d}"
    habitats = ("forest", "grassland", "wetland", "shrubland")
    habitat = habitats[int(digest[12:14], 16) % len(habitats)]
    return {
        "site": site,
        "recorder_id": f"camera_{camera_number:02d}",
        "timestamp": timestamp.isoformat(),
        "habitat": habitat,
        "event_id": event_id,
    }


def _allocate_splits(
    labels: Iterable[str], seed: int, unknown_fraction: float
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Assign whole classes to known/unknown sets and known samples to three splits."""
    classes = sorted(set(labels))
    shuffled = list(classes)
    random.Random(seed).shuffle(shuffled)
    unknown_count = int(round(len(classes) * unknown_fraction))
    unknown_count = min(unknown_count, max(0, len(classes) - 1))
    unknown_classes = set(shuffled[:unknown_count])
    val_unknown_count = (unknown_count + 1) // 2
    unknown_splits = {
        label: ("val_unknown" if i < val_unknown_count else "test_unknown")
        for i, label in enumerate(sorted(unknown_classes))
    }
    return {label: ("unknown" if label in unknown_classes else "known") for label in classes}, unknown_splits


def _split_class_samples(
    paths: List[Path], seed: int
) -> Dict[Path, str]:
    """Make deterministic, per-class 70/15/15 sample splits."""
    ordered = sorted(paths, key=lambda p: p.as_posix().lower())
    random.Random(seed).shuffle(ordered)
    count = len(ordered)
    if count == 0:
        return {}
    if count == 1:
        counts = [1, 0, 0]
    elif count == 2:
        counts = [1, 1, 0]
    else:
        fractions = (0.70, 0.15, 0.15)
        exact = [count * fraction for fraction in fractions]
        counts = [int(value) for value in exact]
        remainder_order = sorted(
            range(3), key=lambda index: (exact[index] - counts[index], -index), reverse=True
        )
        for index in remainder_order[:count - sum(counts)]:
            counts[index] += 1
        # Preserve a validation and test example when class size makes that possible.
        for index in (1, 2):
            if counts[index] == 0:
                donor = max(range(3), key=lambda candidate: counts[candidate])
                counts[donor] -= 1
                counts[index] = 1
    train_end = counts[0]
    val_end = train_end + counts[1]
    return {
        path: ("train" if i < train_end else "val_known" if i < val_end else "test_known")
        for i, path in enumerate(ordered)
    }


def build_image_manifest(
    input_dir: Path,
    csv_path: Optional[Path] = None,
    mode: str = "labeled",
    seed: int = 42,
    unknown_class_fraction: float = 0.25,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build image observations from class folders or a flat, optionally unlabelled folder."""
    root = Path(input_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Image input directory does not exist: {root}")
    if mode not in {"labeled", "unlabeled"}:
        raise ValueError("mode must be either 'labeled' or 'unlabeled'.")
    if not 0 <= unknown_class_fraction < 1:
        raise ValueError("unknown_class_fraction must be in [0, 1).")

    image_paths = sorted(
        (p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda p: p.as_posix().lower(),
    )
    if not image_paths:
        raise ValueError(f"No supported images found beneath {root}")

    metadata = _read_metadata(csv_path)
    relative = {path: path.relative_to(root) for path in image_paths}
    # A class folder is used only when there are multiple child folders. A flat
    # dataset can instead supply its labels in the optional CSV.
    folder_labels = {
        path: relative[path].parts[0] if len(relative[path].parts) > 1 else None
        for path in image_paths
    }
    csv_rows = {
        path: _lookup_metadata(metadata, relative[path].as_posix(), f"v_{i + 1:06d}")
        for i, path in enumerate(image_paths)
    }
    labels = {
        path: (csv_rows[path].get("label") or folder_labels[path] or None)
        if mode == "labeled" else None
        for path in image_paths
    }
    labeled_classes = [label for label in labels.values() if label]
    class_groups: Dict[str, List[Path]] = {}
    for path, label in labels.items():
        if label:
            class_groups.setdefault(label, []).append(path)

    class_roles, unknown_splits = _allocate_splits(
        labeled_classes, seed, unknown_class_fraction
    )
    sample_splits: Dict[Path, str] = {}
    for label, paths in class_groups.items():
        if class_roles.get(label) == "known":
            sample_splits.update(_split_class_samples(paths, seed))
        else:
            sample_splits.update({path: unknown_splits[label] for path in paths})

    rows: List[Dict[str, Any]] = []
    split_classes: Dict[str, List[str]] = {
        "known_classes": sorted(k for k, v in class_roles.items() if v == "known"),
        "val_unknown_classes": sorted(k for k, v in unknown_splits.items() if v == "val_unknown"),
        "test_unknown_classes": sorted(k for k, v in unknown_splits.items() if v == "test_unknown"),
    }
    for index, path in enumerate(image_paths, start=1):
        obs_id = f"v_{index:06d}"
        relative_path = relative[path].as_posix()
        csv_row = _lookup_metadata(metadata, relative_path, obs_id)
        fake = _fake_metadata(relative_path, seed)
        rows.append({
            "obs_id": obs_id,
            "modality": "image",
            "path": str(path),
            "label": labels[path] or None,
            "split": sample_splits.get(path) if mode == "labeled" else None,
            "site": csv_row.get("site") or fake["site"],
            "recorder_id": csv_row.get("recorder_id") or csv_row.get("camera_id") or fake["recorder_id"],
            "timestamp": csv_row.get("timestamp") or fake["timestamp"],
            "habitat": csv_row.get("habitat") or fake["habitat"],
            "event_id": csv_row.get("event_id") or fake["event_id"],
            "quality": None,
        })
    return rows, {
        "seed": seed,
        "class_roles": class_roles,
        "unknown_splits": unknown_splits,
        "class_split_summary": split_classes,
        "mode": mode,
    }


def save_split_definition(path: Path, split_definition: Dict[str, Any]) -> None:
    """Write the class-level split plan in a stable, human-readable format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(split_definition, stream, indent=2, sort_keys=True)


if __name__ == "__main__":
    print("Use build_image_manifest(Path('data/raw/images')) to load a dataset.")
