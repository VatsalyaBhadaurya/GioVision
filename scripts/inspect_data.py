"""Visually verify image/mask pairs AFTER remapping, before training.

Writes a grid panel (image | colorized remapped mask | overlay) so you can
confirm the remap config is correct and masks align with imagery.

Example:
    python scripts/inspect_data.py --manifest data/synthetic/manifest.csv \
        --root data/synthetic --remap configs/remap/synthetic.yaml --split train -n 6
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets.io import read_image, read_mask  # noqa: E402
from datasets.remap import LabelRemapper  # noqa: E402
from src.taxonomy import Taxonomy  # noqa: E402
from src.visualization.overlay import blend_overlay, class_proportions  # noqa: E402


def _read_manifest(path: Path, split: str, root: Path, n: int):
    import csv

    rows = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"].strip() == split:
                img = Path(row["image_path"])
                msk = Path(row["mask_path"])
                rows.append((root / img if not img.is_absolute() else img,
                             root / msk if not msk.is_absolute() else msk))
    return rows[:n]


def main():
    p = argparse.ArgumentParser(description="Inspect remapped image/mask pairs.")
    p.add_argument("--manifest", required=True)
    p.add_argument("--root", default=".")
    p.add_argument("--remap", required=True)
    p.add_argument("--classes-config", default="configs/classes.yaml")
    p.add_argument("--split", default="train")
    p.add_argument("-n", "--num", type=int, default=6)
    p.add_argument("--out", default="outputs/data_inspection.png")
    args = p.parse_args()

    taxonomy = Taxonomy.from_yaml(args.classes_config)
    remapper = LabelRemapper(args.remap, ignore_index=taxonomy.ignore_index)
    pairs = _read_manifest(Path(args.manifest), args.split, Path(args.root), args.num)
    if not pairs:
        raise SystemExit(f"No samples for split='{args.split}' in {args.manifest}")

    fig, axes = plt.subplots(len(pairs), 3, figsize=(10, 3.2 * len(pairs)))
    if len(pairs) == 1:
        axes = axes[None, :]

    for i, (img_path, mask_path) in enumerate(pairs):
        image = read_image(img_path)[..., :3].astype(np.uint8)
        mask = remapper(read_mask(mask_path))
        overlay = blend_overlay(image, mask, taxonomy, alpha=0.5)
        props = class_proportions(mask, taxonomy)
        present = [f"{k}:{v:.0%}" for k, v in sorted(props.items(), key=lambda kv: -kv[1]) if v > 0][:4]

        axes[i, 0].imshow(image); axes[i, 0].set_title(Path(img_path).name, fontsize=8)
        axes[i, 1].imshow(taxonomy.colorize(mask)); axes[i, 1].set_title("remapped mask", fontsize=8)
        axes[i, 2].imshow(overlay); axes[i, 2].set_title(", ".join(present), fontsize=7)
        for j in range(3):
            axes[i, j].axis("off")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"Saved inspection panel for {len(pairs)} samples -> {out}")


if __name__ == "__main__":
    main()
