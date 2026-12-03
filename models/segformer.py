"""SegFormer-B0 wrapper built on HuggingFace transformers (MiT-B0 backbone).

transformers' SegformerForSemanticSegmentation emits logits at H/4 x W/4; this
wrapper bilinearly upsamples them back to the input resolution so the model is
a drop-in replacement for the smp models (input HWC -> logits [B, C, H, W]).
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SegFormerB0(nn.Module):
    PRETRAINED = "nvidia/mit-b0"

    def __init__(self, num_classes: int, pretrained: bool = True, in_channels: int = 3):
        super().__init__()
        if in_channels != 3:
            raise ValueError("SegFormer-B0 (MiT-B0) backbone expects 3 input channels.")
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        if pretrained:
            self.net = SegformerForSemanticSegmentation.from_pretrained(
                self.PRETRAINED,
                num_labels=num_classes,
                ignore_mismatched_sizes=True,
            )
        else:
            config = SegformerConfig.from_pretrained(self.PRETRAINED, num_labels=num_classes)
            self.net = SegformerForSemanticSegmentation(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.net(pixel_values=x).logits  # [B, C, H/4, W/4]
        logits = F.interpolate(
            logits, size=x.shape[-2:], mode="bilinear", align_corners=False
        )
        return logits
