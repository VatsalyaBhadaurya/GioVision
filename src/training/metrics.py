"""Confusion-matrix-based segmentation metrics.

Accumulate predictions over a dataset, then derive pixel accuracy, mean pixel
accuracy, per-class IoU, mIoU, Dice, precision and recall. Per-class values are
reported alongside means so rare classes are never hidden behind an aggregate.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch


class SegmentationMetrics:
    def __init__(self, num_classes: int, ignore_index: int = 255, class_names: Optional[List[str]] = None):
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.class_names = class_names or [str(i) for i in range(num_classes)]
        self.reset()

    def reset(self) -> None:
        self.confusion = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    @torch.no_grad()
    def update(self, logits_or_preds: torch.Tensor, target: torch.Tensor) -> None:
        """Update with model output and ground truth.

        Accepts raw logits [B, C, H, W] or integer predictions [B, H, W].
        """
        if logits_or_preds.ndim == 4:
            preds = logits_or_preds.argmax(dim=1)
        else:
            preds = logits_or_preds
        preds = preds.detach().cpu().numpy().reshape(-1)
        gt = target.detach().cpu().numpy().reshape(-1)

        valid = gt != self.ignore_index
        preds, gt = preds[valid], gt[valid]
        # Guard against stray out-of-range predictions.
        in_range = (preds >= 0) & (preds < self.num_classes)
        preds, gt = preds[in_range], gt[in_range]

        idx = gt * self.num_classes + preds
        counts = np.bincount(idx, minlength=self.num_classes ** 2)
        self.confusion += counts.reshape(self.num_classes, self.num_classes)

    def compute(self) -> Dict[str, object]:
        cm = self.confusion.astype(np.float64)
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        gt_per_class = cm.sum(axis=1)

        eps = 1e-10
        iou = tp / (tp + fp + fn + eps)
        dice = 2 * tp / (2 * tp + fp + fn + eps)
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        per_class_acc = tp / (gt_per_class + eps)

        present = gt_per_class > 0  # classes that appear in the ground truth
        pixel_acc = tp.sum() / (cm.sum() + eps)

        def _mean(x: np.ndarray) -> float:
            return float(x[present].mean()) if present.any() else 0.0

        return {
            "pixel_accuracy": float(pixel_acc),
            "mean_pixel_accuracy": _mean(per_class_acc),
            "mIoU": _mean(iou),
            "mean_dice": _mean(dice),
            "mean_precision": _mean(precision),
            "mean_recall": _mean(recall),
            "per_class_iou": {self.class_names[i]: float(iou[i]) for i in range(self.num_classes)},
            "per_class_dice": {self.class_names[i]: float(dice[i]) for i in range(self.num_classes)},
            "per_class_precision": {self.class_names[i]: float(precision[i]) for i in range(self.num_classes)},
            "per_class_recall": {self.class_names[i]: float(recall[i]) for i in range(self.num_classes)},
            "class_present": {self.class_names[i]: bool(present[i]) for i in range(self.num_classes)},
        }

    def confusion_matrix(self) -> np.ndarray:
        return self.confusion.copy()
