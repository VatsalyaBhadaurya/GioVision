"""Segmentation losses: weighted cross-entropy, Dice, and their combination.

All losses respect `ignore_index` so unlabeled / nodata / border pixels never
contribute to the gradient.
"""
from __future__ import annotations

from typing import Mapping, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft multiclass Dice loss (averaged over present classes).

    Operates on softmax probabilities. ignore_index pixels are masked out of
    both the prediction and target before computing overlap.
    """

    def __init__(self, ignore_index: int = 255, smooth: float = 1.0):
        super().__init__()
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)

        valid = target != self.ignore_index  # [B, H, W]
        target_clamped = target.clone()
        target_clamped[~valid] = 0
        onehot = F.one_hot(target_clamped, num_classes).permute(0, 3, 1, 2).float()

        mask = valid.unsqueeze(1).float()
        probs = probs * mask
        onehot = onehot * mask

        dims = (0, 2, 3)
        intersection = (probs * onehot).sum(dims)
        cardinality = probs.sum(dims) + onehot.sum(dims)
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)

        # Only average over classes that actually appear in the batch.
        present = onehot.sum(dims) > 0
        if present.any():
            return 1.0 - dice[present].mean()
        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    """Weighted sum of cross-entropy and Dice loss."""

    def __init__(
        self,
        ignore_index: int = 255,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        class_weights: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)
        self.dice = DiceLoss(ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = 0.0
        if self.ce_weight > 0:
            loss = loss + self.ce_weight * self.ce(logits, target)
        if self.dice_weight > 0:
            loss = loss + self.dice_weight * self.dice(logits, target)
        return loss


def build_loss(
    loss_cfg: Mapping,
    ignore_index: int,
    class_weights: Optional[torch.Tensor] = None,
) -> nn.Module:
    loss_type = str(loss_cfg.get("type", "combined")).lower()
    ce_w = float(loss_cfg.get("ce_weight", 1.0))
    dice_w = float(loss_cfg.get("dice_weight", 1.0))

    if loss_type == "ce":
        return nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)
    if loss_type == "dice":
        return DiceLoss(ignore_index=ignore_index)
    if loss_type == "combined":
        return CombinedLoss(ignore_index, ce_w, dice_w, class_weights)
    raise ValueError(f"Unknown loss type '{loss_type}' (expected ce|dice|combined).")
