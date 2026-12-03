"""GeoVision inference entry point for single images or folders.

Examples:
    python predict.py --checkpoint runs/<run>/checkpoints/best.pt --input img.tif
    python predict.py --checkpoint best.pt --input tiles/ --tile-size 512 --geotiff
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src.common import get_device, setup_logging
from src.inference.predictor import Predictor
from src.taxonomy import Taxonomy
from src.visualization.overlay import blend_overlay, class_proportions
from datasets.io import read_geo_metadata, read_image

IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run GeoVision inference.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input", required=True, help="Image file or directory.")
    p.add_argument("--out-dir", default="outputs/predictions")
    p.add_argument("--classes-config", default="configs/classes.yaml")
    p.add_argument("--tile-size", type=int, default=None, help="Enable tiled inference for large images.")
    p.add_argument("--overlap", type=float, default=0.25)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--geotiff", action="store_true", help="Export GeoTIFF (georeferenced if source has a CRS).")
    return p.parse_args()


def collect_inputs(path: Path):
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.suffix.lower() in IMG_EXT)
    return [path]


def main() -> None:
    args = parse_args()
    logger = setup_logging()
    taxonomy = Taxonomy.from_yaml(args.classes_config)
    predictor = Predictor.from_checkpoint(args.checkpoint, device=get_device())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    inputs = collect_inputs(Path(args.input))
    if not inputs:
        logger.error("No images found at %s", args.input)
        return

    for img_path in inputs:
        image = read_image(img_path)[..., :3]
        pred = predictor.predict(image, tile_size=args.tile_size, overlap=args.overlap)
        stem = img_path.stem

        mask_rgb = taxonomy.colorize(pred)
        overlay = blend_overlay(image.astype(np.uint8), pred, taxonomy, alpha=args.alpha)
        Image.fromarray(mask_rgb).save(out_dir / f"{stem}_mask.png")
        Image.fromarray(overlay).save(out_dir / f"{stem}_overlay.png")

        props = class_proportions(pred, taxonomy)
        with open(out_dir / f"{stem}_proportions.json", "w", encoding="utf-8") as f:
            json.dump(props, f, indent=2)

        if args.geotiff:
            from src.geospatial.geotiff import export_geotiff
            meta = read_geo_metadata(img_path)
            geo = export_geotiff(pred, out_dir / f"{stem}_pred.tif", source_meta=meta, colorize=taxonomy)
            logger.info("  GeoTIFF %s (georeferenced=%s)", f"{stem}_pred.tif", geo)
            if not geo:
                logger.warning("  source %s has no CRS; GeoTIFF has NO geographic coordinates.", img_path.name)

        top = sorted(props.items(), key=lambda kv: kv[1], reverse=True)[:3]
        logger.info("%s -> %s", img_path.name, ", ".join(f"{n}:{v:.1%}" for n, v in top))

    logger.info("Predictions written to %s", out_dir)


if __name__ == "__main__":
    main()
