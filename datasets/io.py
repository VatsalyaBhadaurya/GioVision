"""Robust image / mask IO for remote-sensing rasters.

Handles ordinary PNG/JPG via OpenCV and (multi-band / GeoTIFF) rasters via
tifffile or rasterio when available. All readers return NumPy arrays in HWC
(image) or HW / HWC (mask) order with no implicit resizing.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np

_TIFF_EXT = {".tif", ".tiff"}


def read_image(path: Union[str, Path]) -> np.ndarray:
    """Read an RGB(+) image as an (H, W, C) uint8/uint16 array."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    if path.suffix.lower() in _TIFF_EXT:
        arr = _read_tiff(path)
    else:
        import cv2

        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise IOError(f"Failed to read image: {path}")
        arr = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    return arr


def read_mask(path: Union[str, Path]) -> np.ndarray:
    """Read a label mask as (H, W) index or (H, W, 3) RGB, without resampling."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Mask not found: {path}")

    if path.suffix.lower() in _TIFF_EXT:
        arr = _read_tiff(path)
    else:
        import cv2

        arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise IOError(f"Failed to read mask: {path}")
        if arr.ndim == 3 and arr.shape[2] >= 3:
            arr = cv2.cvtColor(arr[..., :3], cv2.COLOR_BGR2RGB)
    return arr


def _read_tiff(path: Path) -> np.ndarray:
    import tifffile

    arr = tifffile.imread(str(path))
    # tifffile may return (C, H, W) for multi-band; move channels last.
    if arr.ndim == 3 and arr.shape[0] <= 4 and arr.shape[0] < arr.shape[-1]:
        arr = np.moveaxis(arr, 0, -1)
    return arr


def read_geo_metadata(path: Union[str, Path]) -> Optional[dict]:
    """Return CRS/transform metadata for a GeoTIFF, or None if unavailable.

    Never fabricate geospatial metadata: returns None when rasterio is missing
    or the file carries no CRS.
    """
    try:
        import rasterio
    except ImportError:
        return None
    try:
        with rasterio.open(str(path)) as src:
            if src.crs is None:
                return None
            return {
                "crs": src.crs.to_string(),
                "transform": tuple(src.transform),
                "width": src.width,
                "height": src.height,
            }
    except Exception:
        return None
