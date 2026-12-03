"""Segmentation overlay, color legend and class-proportion helpers."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from ..taxonomy import Taxonomy


def blend_overlay(
    image: np.ndarray, mask: np.ndarray, taxonomy: Taxonomy, alpha: float = 0.5
) -> np.ndarray:
    """Alpha-blend a colorized label mask over an RGB image.

    ignore_index pixels keep the original image (no color applied).
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image must be (H, W, 3), got {image.shape}.")
    if image.shape[:2] != mask.shape[:2]:
        raise ValueError(f"image/mask size mismatch: {image.shape[:2]} vs {mask.shape[:2]}.")

    color = taxonomy.colorize(mask).astype(np.float32)
    base = image.astype(np.float32)
    valid = (mask >= 0) & (mask < taxonomy.num_classes)
    out = base.copy()
    out[valid] = (1 - alpha) * base[valid] + alpha * color[valid]
    return np.clip(out, 0, 255).astype(np.uint8)


def class_proportions(mask: np.ndarray, taxonomy: Taxonomy) -> Dict[str, float]:
    """Return per-class pixel fraction (ignores ignore_index pixels)."""
    valid = mask[(mask >= 0) & (mask < taxonomy.num_classes)]
    total = valid.size
    out: Dict[str, float] = {}
    if total == 0:
        return {name: 0.0 for name in taxonomy.names}
    counts = np.bincount(valid, minlength=taxonomy.num_classes)
    for i, name in enumerate(taxonomy.names):
        out[name] = float(counts[i]) / total
    return out


def legend_patches(taxonomy: Taxonomy) -> List[Tuple[str, Tuple[int, int, int]]]:
    return [(c.name, c.color) for c in taxonomy.classes]
