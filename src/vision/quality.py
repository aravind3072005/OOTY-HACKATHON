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
    clipped = float(np.mean((gray < 5.0) | (gray > 250.0)))
    exposure_quality = float(np.clip(1.0 - clipped / 0.35, 0.0, 1.0))
    overall = float(np.clip(0.65 * blur_quality + 0.35 * exposure_quality, 0.0, 1.0))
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
