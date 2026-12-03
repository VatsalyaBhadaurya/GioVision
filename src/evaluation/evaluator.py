"""Evaluate a model over a dataloader and emit metrics + qualitative panels."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..preprocessing.transforms import IMAGENET_MEAN, IMAGENET_STD
from ..taxonomy import Taxonomy
from ..training.metrics import SegmentationMetrics
from ..visualization.overlay import blend_overlay
from ..visualization.plots import plot_confusion_matrix, plot_per_class_iou


def _denormalize(img_t: torch.Tensor) -> np.ndarray:
    mean = np.array(IMAGENET_MEAN).reshape(3, 1, 1)
    std = np.array(IMAGENET_STD).reshape(3, 1, 1)
    arr = img_t.cpu().numpy() * std + mean
    arr = np.clip(arr, 0, 1) * 255
    return np.moveaxis(arr, 0, -1).astype(np.uint8)


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    taxonomy: Taxonomy,
    device: torch.device,
    out_dir: Path,
    num_qualitative: int = 8,
    amp: bool = True,
) -> Dict:
    out_dir = Path(out_dir)
    (out_dir / "qualitative").mkdir(parents=True, exist_ok=True)
    model = model.to(device).eval()

    metrics = SegmentationMetrics(taxonomy.num_classes, taxonomy.ignore_index, taxonomy.names)
    worst = []  # (per-image mIoU, index) for failure-case analysis
    saved = 0

    for batch in tqdm(loader, desc="Evaluating", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp and device.type == "cuda"):
            logits = model(images)
        preds = logits.argmax(dim=1)
        metrics.update(logits.float(), masks)

        for b in range(images.size(0)):
            gt = masks[b].cpu().numpy()
            pr = preds[b].cpu().numpy()
            img = _denormalize(images[b])
            img_miou = _image_miou(pr, gt, taxonomy.num_classes, taxonomy.ignore_index)
            worst.append((img_miou, img, gt, pr))

    # Keep the hardest N for qualitative/failure panels.
    worst.sort(key=lambda t: t[0])
    for img_miou, img, gt, pr in worst[:num_qualitative]:
        _save_panel(img, gt, pr, taxonomy, out_dir / "qualitative" / f"fail_{saved:02d}_miou{img_miou:.2f}.png")
        saved += 1

    result = metrics.compute()
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    plot_confusion_matrix(metrics.confusion_matrix(), taxonomy.names, out_dir / "confusion_matrix.png")
    plot_per_class_iou(result["per_class_iou"], out_dir / "per_class_iou.png")
    np.save(out_dir / "confusion_matrix.npy", metrics.confusion_matrix())
    return result


def _image_miou(pred: np.ndarray, gt: np.ndarray, num_classes: int, ignore_index: int) -> float:
    valid = gt != ignore_index
    ious = []
    for c in range(num_classes):
        p = (pred == c) & valid
        g = (gt == c) & valid
        union = (p | g).sum()
        if union == 0:
            continue
        ious.append((p & g).sum() / union)
    return float(np.mean(ious)) if ious else 1.0


def _save_panel(img, gt, pr, taxonomy: Taxonomy, path: Path) -> None:
    gt_rgb = taxonomy.colorize(gt)
    pr_rgb = taxonomy.colorize(pr)
    overlay = blend_overlay(img, pr, taxonomy, alpha=0.5)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, im, title in zip(
        axes, [img, gt_rgb, pr_rgb, overlay], ["image", "ground truth", "prediction", "overlay"]
    ):
        ax.imshow(im); ax.set_title(title); ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
