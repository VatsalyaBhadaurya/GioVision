"""Generate a tiny synthetic dataset to validate the GeoVision pipeline.

This is NOT real data and must never be used to report research results. It
exists so the training/eval/inference code can be smoke-tested end-to-end
without downloading gigabytes of satellite imagery. Masks are written in
canonical GeoVision class ids (see configs/remap/synthetic.yaml).
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image


def _draw_sample(size: int, rng: np.random.Generator):
    """Create a plausible-ish scene: background + vegetation/water/building/road."""
    img = np.zeros((size, size, 3), dtype=np.uint8)
    mask = np.zeros((size, size), dtype=np.uint8)  # 0 = background

    # Vegetation patches (class 1).
    for _ in range(rng.integers(2, 5)):
        cy, cx = rng.integers(0, size, 2)
        r = rng.integers(size // 10, size // 4)
        yy, xx = np.ogrid[:size, :size]
        blob = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
        mask[blob] = 1
        img[blob] = (34, 139, 34)

    # Water body (class 3).
    if rng.random() < 0.7:
        y0 = rng.integers(0, size // 2)
        mask[y0:y0 + size // 5, :] = 3
        img[y0:y0 + size // 5, :] = (30, 144, 255)

    # Buildings (class 4).
    for _ in range(rng.integers(3, 8)):
        y0, x0 = rng.integers(0, size - 20, 2)
        h, w = rng.integers(8, 24, 2)
        mask[y0:y0 + h, x0:x0 + w] = 4
        img[y0:y0 + h, x0:x0 + w] = (220, 20, 60)

    # Road (class 5).
    x0 = rng.integers(size // 4, 3 * size // 4)
    mask[:, x0:x0 + max(4, size // 40)] = 5
    img[:, x0:x0 + max(4, size // 40)] = (128, 128, 128)

    # Give background a muted green-brown base before adding texture.
    bg = mask == 0
    img[bg] = (100, 110, 80)

    # Texture/noise across the whole scene.
    noise = rng.integers(0, 60, (size, size, 3), dtype=np.uint8)
    img = np.clip(img.astype(np.int16) + (noise - 30), 0, 255).astype(np.uint8)
    return img, mask


def main():
    p = argparse.ArgumentParser(description="Generate a synthetic smoke-test dataset.")
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--n-train", type=int, default=24)
    p.add_argument("--n-val", type=int, default=6)
    p.add_argument("--n-test", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)

    rows = []
    splits = [("train", args.n_train), ("val", args.n_val), ("test", args.n_test)]
    idx = 0
    for split, n in splits:
        for _ in range(n):
            img, mask = _draw_sample(args.size, rng)
            img_rel = f"images/sample_{idx:04d}.png"
            mask_rel = f"masks/sample_{idx:04d}.png"
            Image.fromarray(img).save(out / img_rel)
            Image.fromarray(mask).save(out / mask_rel)
            rows.append({"image_path": img_rel, "mask_path": mask_rel, "split": split})
            idx += 1

    with open(out / "manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_path", "mask_path", "split"])
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {idx} samples to {out} (manifest.csv, {len(rows)} rows).")
    print("Train with: python train.py --dataset synthetic "
          f"--root {out} --manifest {out}/manifest.csv --remap configs/remap/synthetic.yaml "
          "--image-size 256 --epochs 2 --batch-size 4")


if __name__ == "__main__":
    main()
