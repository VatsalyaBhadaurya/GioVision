"""Fetch real satellite imagery for a location and (optionally) segment it.

Examples:
    # just download imagery
    python scripts/fetch_location.py --place "Venice, Italy" --zoom 18 --out outputs/demo/venice.png

    # download + segment with a trained model
    python scripts/fetch_location.py --lat 45.44 --lon 12.33 --zoom 18 \
        --checkpoint runs/loveda_unet_baseline/checkpoints/best.pt

Imagery: Esri World Imagery (attribution printed). The saved image is
georeferenced (EPSG:3857), so --checkpoint runs also write a real GeoTIFF and
report per-class areas in m^2.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.geospatial.basemap import fetch_location_image  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="Fetch (and optionally segment) a real location.")
    g = p.add_argument_group("location")
    g.add_argument("--place", default=None, help="Place name to geocode (e.g. 'Venice, Italy').")
    g.add_argument("--lat", type=float, default=None)
    g.add_argument("--lon", type=float, default=None)
    g.add_argument("--zoom", type=int, default=18, help="18~0.6 m/px, 19~0.3 m/px (closest to LoveDA).")
    g.add_argument("--size", type=int, default=1024, help="Output image size (px, square).")
    p.add_argument("--out", default=None, help="Output image path (default: outputs/demo/<name>.png).")
    p.add_argument("--checkpoint", default=None, help="If set, segment the fetched image.")
    p.add_argument("--classes-config", default="configs/classes.yaml")
    p.add_argument("--tile-size", type=int, default=512)
    args = p.parse_args()

    print("Fetching imagery from Esri World Imagery...")
    image, meta = fetch_location_image(
        lat=args.lat, lon=args.lon, place=args.place, zoom=args.zoom, size=args.size
    )
    lat, lon = meta["center"]
    print(f"  center=({lat:.5f}, {lon:.5f}) zoom={meta['zoom']} "
          f"gsd~{meta['gsd_m']:.2f} m/px  | {meta['attribution']}")

    name = (args.place or f"{lat:.4f}_{lon:.4f}").replace(",", "").replace(" ", "_")
    out = Path(args.out) if args.out else Path("outputs/demo") / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(out)
    print(f"  saved image -> {out}")

    if not args.checkpoint:
        print("No --checkpoint given; imagery only. Add --checkpoint to segment.")
        return

    # Segment.
    from src.common import get_device
    from src.inference.predictor import Predictor
    from src.taxonomy import Taxonomy
    from src.visualization.overlay import blend_overlay, class_proportions

    tax = Taxonomy.from_yaml(args.classes_config)
    predictor = Predictor.from_checkpoint(args.checkpoint, device=get_device())
    print("Running segmentation...")
    pred = predictor.predict(image, tile_size=args.tile_size, overlap=0.25)

    mask_rgb = tax.colorize(pred)
    overlay = blend_overlay(image, pred, tax, alpha=0.5)
    Image.fromarray(mask_rgb).save(out.with_name(out.stem + "_mask.png"))
    Image.fromarray(overlay).save(out.with_name(out.stem + "_overlay.png"))

    # Real-world areas using true ground sample distance.
    px_area = meta["gsd_m"] ** 2
    valid = pred[(pred >= 0) & (pred < tax.num_classes)]
    counts = np.bincount(valid, minlength=tax.num_classes)
    props = class_proportions(pred, tax)
    print(f"\nScene @ ({lat:.5f}, {lon:.5f}) — pixel ground area ~{px_area:.2f} m^2")
    print(f"{'class':<14}{'% area':>8}{'area (m^2)':>14}")
    print("-" * 36)
    for i, nm in enumerate(tax.names):
        if counts[i] > 0:
            print(f"{nm:<14}{props[nm]*100:>7.1f}%{counts[i]*px_area:>14,.0f}")

    # Georeferenced GeoTIFF export (imagery HAS a CRS here).
    try:
        from src.geospatial.geotiff import export_geotiff, has_rasterio
        if has_rasterio():
            tif = out.with_name(out.stem + "_pred.tif")
            georef = export_geotiff(pred, tif, source_meta=meta, colorize=tax)
            print(f"\nGeoTIFF -> {tif} (georeferenced={georef}, EPSG:3857)")
    except Exception as e:  # noqa: BLE001
        print(f"GeoTIFF export skipped: {e}")

    print(f"\nSaved: {out.stem}_mask.png, {out.stem}_overlay.png")


if __name__ == "__main__":
    main()
