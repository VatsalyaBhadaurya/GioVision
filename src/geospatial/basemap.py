"""Fetch real satellite imagery for a location (lat/lon or place name).

Pulls high-resolution aerial tiles from Esri World Imagery (free for demo use
with attribution: "Source: Esri, Maxar, Earthstar Geographics, and the GIS User
Community") and stitches a centered, georeferenced image. The returned metadata
carries a real EPSG:3857 transform, so predictions can be exported as a proper
GeoTIFF and areas estimated — this imagery genuinely has coordinates.

Only the standard library + numpy + Pillow are used (no extra deps).
"""
from __future__ import annotations

import io
import json
import math
import time
import urllib.parse
import urllib.request
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image

TILE_SIZE = 256
_MERC_MAX = 20037508.342789244  # web mercator half-extent (m)
_USER_AGENT = "GeoVision/0.1 (geospatial segmentation demo)"

ESRI_WORLD_IMAGERY = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/"
    "World_Imagery/MapServer/tile/{z}/{y}/{x}"
)
ATTRIBUTION = "Source: Esri, Maxar, Earthstar Geographics, and the GIS User Community"


def geocode(place: str, timeout: int = 20) -> Tuple[float, float]:
    """Resolve a place name to (lat, lon) via OpenStreetMap Nominatim."""
    url = "https://nominatim.openstreetmap.org/search?" + urllib.parse.urlencode(
        {"q": place, "format": "json", "limit": 1}
    )
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not data:
        raise ValueError(f"Could not geocode location: {place!r}")
    return float(data[0]["lat"]), float(data[0]["lon"])


def _lonlat_to_global_px(lat: float, lon: float, zoom: int) -> Tuple[float, float]:
    """Lon/lat -> global pixel coords at a zoom level (slippy-map convention)."""
    n = TILE_SIZE * (2 ** zoom)
    x = (lon + 180.0) / 360.0 * n
    lat_rad = math.radians(lat)
    y = (1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi) / 2.0 * n
    return x, y


def gsd_meters(lat: float, zoom: int) -> float:
    """True ground sample distance (m/pixel) at a latitude and zoom."""
    return (2 * _MERC_MAX) / (TILE_SIZE * (2 ** zoom)) * math.cos(math.radians(lat))


def _fetch_tile(z: int, x: int, y: int, retries: int = 3, timeout: int = 20) -> Image.Image:
    url = ESRI_WORLD_IMAGERY.format(z=z, x=x, y=y)
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return Image.open(io.BytesIO(resp.read())).convert("RGB")
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(0.5 * (attempt + 1))
    raise IOError(f"Failed to fetch tile {z}/{x}/{y}: {last}")


def fetch_location_image(
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    place: Optional[str] = None,
    zoom: int = 18,
    size: int = 1024,
) -> Tuple[np.ndarray, Dict]:
    """Fetch a centered `size`x`size` aerial image for a location.

    Provide either (lat, lon) or `place`. Returns (image_uint8_HWC, meta) where
    meta includes a real EPSG:3857 transform and the true ground sample distance.
    """
    if place is not None and (lat is None or lon is None):
        lat, lon = geocode(place)
    if lat is None or lon is None:
        raise ValueError("Provide either (lat, lon) or place.")
    if not 1 <= zoom <= 21:
        raise ValueError("zoom must be in [1, 21].")

    n_tiles = TILE_SIZE * (2 ** zoom)
    cx, cy = _lonlat_to_global_px(lat, lon, zoom)
    left = cx - size / 2.0
    top = cy - size / 2.0

    tx0 = int(math.floor(left / TILE_SIZE))
    ty0 = int(math.floor(top / TILE_SIZE))
    tx1 = int(math.floor((left + size - 1) / TILE_SIZE))
    ty1 = int(math.floor((top + size - 1) / TILE_SIZE))

    canvas = Image.new("RGB", ((tx1 - tx0 + 1) * TILE_SIZE, (ty1 - ty0 + 1) * TILE_SIZE))
    max_idx = 2 ** zoom
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            if not (0 <= tx < max_idx and 0 <= ty < max_idx):
                continue
            tile = _fetch_tile(zoom, tx % max_idx, ty, )
            canvas.paste(tile, ((tx - tx0) * TILE_SIZE, (ty - ty0) * TILE_SIZE))

    # Crop the exact centered window out of the tile canvas.
    off_x = int(round(left - tx0 * TILE_SIZE))
    off_y = int(round(top - ty0 * TILE_SIZE))
    crop = canvas.crop((off_x, off_y, off_x + size, off_y + size))
    image = np.asarray(crop, dtype=np.uint8)

    # EPSG:3857 georeferencing for the cropped window.
    mpp = (2 * _MERC_MAX) / n_tiles  # mercator meters per pixel at this zoom
    merc_x = -_MERC_MAX + left * mpp
    merc_y = _MERC_MAX - top * mpp
    transform = (mpp, 0.0, merc_x, 0.0, -mpp, merc_y)
    meta = {
        "crs": "EPSG:3857",
        "transform": transform,
        "width": size,
        "height": size,
        "zoom": zoom,
        "center": (lat, lon),
        "gsd_m": gsd_meters(lat, zoom),
        "attribution": ATTRIBUTION,
    }
    return image, meta
