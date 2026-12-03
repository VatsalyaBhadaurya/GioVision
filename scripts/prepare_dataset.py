"""Build a GeoVision manifest (image_path, mask_path, split) for a real dataset.

Supports LoveDA, LandCover.ai and DeepGlobe layouts. Splitting is done so that
no geographic scene leaks across train/val/test:
  - LoveDA / LandCover.ai: reuse the dataset's own official splits.
  - DeepGlobe: only the train split ships masks, so we split its scenes by a
    seeded grouping on the image id (each sat tile is an independent scene).

This script only indexes files into a CSV; it never downloads data and never
modifies imagery. Download datasets manually and respect their licenses.
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from typing import List, Tuple

Sample = Tuple[str, str, str]  # (image_path, mask_path, split) relative to root


def _write(rows: List[Sample], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_path", "mask_path", "split"])
        w.writeheader()
        for img, mask, split in rows:
            w.writerow({"image_path": img, "mask_path": mask, "split": split})
    counts = {}
    for _, _, s in rows:
        counts[s] = counts.get(s, 0) + 1
    print(f"Wrote {len(rows)} rows to {out}: {counts}")


def _rel(path: Path, root: Path) -> str:
    return str(path.relative_to(root)).replace("\\", "/")


# -- LoveDA ----------------------------------------------------------------
def prepare_loveda(root: Path) -> List[Sample]:
    """LoveDA: <root>/{Train,Val}/{Rural,Urban}/{images_png,masks_png}/*.png"""
    rows: List[Sample] = []
    split_map = {"Train": "train", "Val": "val"}
    for folder, split in split_map.items():
        for domain in ("Rural", "Urban"):
            img_dir = root / folder / domain / "images_png"
            mask_dir = root / folder / domain / "masks_png"
            if not img_dir.exists():
                continue
            for img in sorted(img_dir.glob("*.png")):
                mask = mask_dir / img.name
                if mask.exists():
                    rows.append((_rel(img, root), _rel(mask, root), split))
    if not rows:
        raise SystemExit(f"No LoveDA samples found under {root}. Expected Train/Val/<domain>/images_png.")
    return rows


# -- LandCover.ai ----------------------------------------------------------
def prepare_landcover_ai(root: Path) -> List[Sample]:
    """LandCover.ai: <root>/{images,masks}/*.tif (or .png) + train.txt/val.txt/test.txt"""
    rows: List[Sample] = []
    img_dir = root / "images"
    mask_dir = root / "masks"
    for split in ("train", "val", "test"):
        listing = root / f"{split}.txt"
        if not listing.exists():
            continue
        for line in listing.read_text().splitlines():
            name = line.strip()
            if not name:
                continue
            img = _first_existing(img_dir, name, [".tif", ".png", ".jpg"])
            mask = _first_existing(mask_dir, name, [".tif", ".png"])
            if img and mask:
                rows.append((_rel(img, root), _rel(mask, root), split))
    if not rows:
        raise SystemExit(f"No LandCover.ai samples under {root}. Expected images/, masks/, *.txt split files.")
    return rows


def _first_existing(folder: Path, stem: str, exts: List[str]):
    for ext in exts:
        cand = folder / f"{stem}{ext}"
        if cand.exists():
            return cand
    return None


# -- DeepGlobe -------------------------------------------------------------
def prepare_deepglobe(root: Path, val_frac: float, seed: int) -> List[Sample]:
    """DeepGlobe: <root>/train/*_sat.jpg + *_mask.png (only train has masks)."""
    train_dir = root / "train"
    if not train_dir.exists():
        train_dir = root
    sats = sorted(train_dir.glob("*_sat.jpg"))
    pairs = []
    for sat in sats:
        mask = sat.with_name(sat.name.replace("_sat.jpg", "_mask.png"))
        if mask.exists():
            pairs.append((sat, mask))
    if not pairs:
        raise SystemExit(f"No DeepGlobe *_sat.jpg/*_mask.png pairs under {train_dir}.")

    rng = random.Random(seed)
    rng.shuffle(pairs)
    n_val = max(1, int(len(pairs) * val_frac))
    rows: List[Sample] = []
    for i, (img, mask) in enumerate(pairs):
        split = "val" if i < n_val else "train"
        rows.append((_rel(img, root), _rel(mask, root), split))
    return rows


def main():
    p = argparse.ArgumentParser(description="Build a GeoVision dataset manifest.")
    p.add_argument("--dataset", required=True, choices=["loveda", "landcover_ai", "deepglobe"])
    p.add_argument("--root", required=True, help="Dataset root directory.")
    p.add_argument("--out", default=None, help="Output manifest path (default: <root>/manifest.csv).")
    p.add_argument("--val-frac", type=float, default=0.15, help="DeepGlobe validation fraction.")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    root = Path(args.root)
    out = Path(args.out) if args.out else root / "manifest.csv"

    if args.dataset == "loveda":
        rows = prepare_loveda(root)
    elif args.dataset == "landcover_ai":
        rows = prepare_landcover_ai(root)
    else:
        rows = prepare_deepglobe(root, args.val_frac, args.seed)

    _write(rows, out)
    print(f"Next: inspect masks with scripts/inspect_data.py --remap configs/remap/{args.dataset}.yaml")


if __name__ == "__main__":
    main()
