"""Image quality estimates used to avoid confident predictions from bad frames."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image


def image_quality_from_pil(image: Image.Image) -> Tuple[float, float, float]:
    """Return overall quality, blur quality, and exposure quality from a PIL image."""
    gray = np.asarray(image.convert("L").resize((256, 256)), dtype=np.float32)
    center = gray[1:-1, 1:-1]
    laplacian = (
        gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2]
        + gray[1:-1, 2:] - 4.0 * center
    )
    # Laplacian variance increases with edge detail; this saturating map is
    # deliberately conservative because textures can also create high variance.
    blur_quality = float(1.0 - np.exp(-max(float(laplacian.var()), 0.0) / 180.0))
    clipped = float(np.mean((gray < 10.0) | (gray > 248.0)))
    mean_luma = float(np.mean(gray)) / 255.0
    dark_penalty = float(np.clip(mean_luma / 0.22, 0.0, 1.0)) if mean_luma < 0.22 else 1.0
    bright_penalty = float(np.clip((1.0 - mean_luma) / 0.10, 0.0, 1.0)) if mean_luma > 0.90 else 1.0
    exposure_quality = float(np.clip(1.0 - clipped / 0.30, 0.0, 1.0)) * min(dark_penalty, bright_penalty)
    # Detect flat/occluded blocks (e.g. lens obstruction or synthetic occlusion patches).
    blocks = gray.reshape(16, 16, 16, 16).swapaxes(1, 2).reshape(256, 256)
    flat_fraction = float(np.mean(blocks.std(axis=1) < 0.8))
    occlusion_quality = float(np.clip(1.0 - max(flat_fraction - 0.12, 0.0) / 0.15, 0.0, 1.0))
    overall = float(np.clip(min(blur_quality, exposure_quality, occlusion_quality), 0.0, 1.0))
    return overall, blur_quality, exposure_quality


def image_quality(path: Path) -> Tuple[float, float, float]:
    """Return overall quality, blur quality, and exposure quality, each in [0, 1]."""
    with Image.open(path) as image:
        return image_quality_from_pil(image)


def add_quality_scores(rows: list) -> None:
    """Compute quality fields in-place while retaining the component scores."""
    for row in rows:
        quality, blur_quality, exposure_quality = image_quality(Path(row["path"]))
        row["quality"] = quality
        row["blur_quality"] = blur_quality
        row["exposure_quality"] = exposure_quality


if __name__ == "__main__":
    print("image_quality(Path('example.jpg')) returns quality and its two components.")
