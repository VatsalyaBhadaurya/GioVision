"""GeoTIFF export and area estimation.

Honesty rule: we only attach a CRS/transform to an export when the *source*
image actually carried georeferencing. If it did not, we never fabricate
coordinates — the mask is written as a plain raster and areas are reported in
pixels, not square metres.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np

from ..taxonomy import Taxonomy


def has_rasterio() -> bool:
    try:
        import rasterio  # noqa: F401
        return True
    except ImportError:
        return False


def export_geotiff(
    mask: np.ndarray,
    out_path: Union[str, Path],
    source_meta: Optional[dict] = None,
    colorize: Optional[Taxonomy] = None,
) -> bool:
    """Write a label mask to GeoTIFF.

    Returns True if written with a valid CRS, False if written as a plain
    raster (no georeferencing available). Raises if rasterio is missing.
    """
    if not has_rasterio():
        raise RuntimeError("rasterio is required for GeoTIFF export (pip install rasterio).")
    import rasterio
    from rasterio.transform import Affine

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    H, W = mask.shape[:2]

    crs = None
    transform = Affine.identity()
    georeferenced = False
    if source_meta and source_meta.get("crs"):
        crs = source_meta["crs"]
        transform = Affine(*source_meta["transform"][:6])
        georeferenced = True

    if colorize is not None:
        data = colorize.colorize(mask)  # (H, W, 3)
        count = 3
        band_data = np.moveaxis(data, -1, 0)
    else:
        count = 1
        band_data = mask.astype(np.uint8)[None]

    with rasterio.open(
        str(out_path), "w", driver="GTiff", height=H, width=W, count=count,
        dtype="uint8", crs=crs, transform=transform,
    ) as dst:
        dst.write(band_data)
    return georeferenced


def estimate_class_areas(
    mask: np.ndarray, taxonomy: Taxonomy, source_meta: Optional[dict] = None
) -> Dict[str, Dict[str, float]]:
    """Per-class area. Uses pixel size from the transform when georeferenced,
    otherwise reports pixel counts only (unit='pixels').
    """
    valid = mask[(mask >= 0) & (mask < taxonomy.num_classes)]
    counts = np.bincount(valid, minlength=taxonomy.num_classes)

    pixel_area_m2 = None
    if source_meta and source_meta.get("crs") and source_meta.get("transform"):
        t = source_meta["transform"]
        px, py = abs(t[0]), abs(t[4])  # Affine: a=px width, e=py height
        if px > 0 and py > 0:
            pixel_area_m2 = px * py

    out: Dict[str, Dict[str, float]] = {}
    for i, name in enumerate(taxonomy.names):
        entry = {"pixels": float(counts[i])}
        if pixel_area_m2 is not None:
            entry["area_m2"] = float(counts[i]) * pixel_area_m2
            entry["unit"] = "m2"
        else:
            entry["unit"] = "pixels"
        out[name] = entry
    return out
