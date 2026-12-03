"""Albumentations-based joint image/mask transforms.

Spatial augmentations are applied identically to image and mask; photometric
augmentations touch only the image. Normalization uses ImageNet statistics to
match pretrained encoders. Padding/crop uses `ignore_index` for the mask so
synthetic border pixels never contribute to loss or metrics.
"""
from __future__ import annotations

from typing import Any, Mapping

import albumentations as A
from albumentations.pytorch import ToTensorV2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_train_transforms(image_size: int, aug: Mapping[str, Any], ignore_index: int = 255) -> A.Compose:
    scale_limit = float(aug.get("scale_limit", 0.1))
    tfms = [
        # Ensure we always have at least image_size to crop from.
        A.PadIfNeeded(
            min_height=image_size,
            min_width=image_size,
            border_mode=0,
            value=0,
            mask_value=ignore_index,
        ),
        A.RandomScale(scale_limit=scale_limit, p=0.5) if scale_limit > 0 else A.NoOp(),
        A.PadIfNeeded(
            min_height=image_size,
            min_width=image_size,
            border_mode=0,
            value=0,
            mask_value=ignore_index,
        ),
        A.RandomCrop(height=image_size, width=image_size),
    ]
    if aug.get("hflip", True):
        tfms.append(A.HorizontalFlip(p=0.5))
    if aug.get("vflip", True):
        tfms.append(A.VerticalFlip(p=0.5))
    if aug.get("rotate90", True):
        tfms.append(A.RandomRotate90(p=0.5))
    if aug.get("brightness_contrast", True):
        tfms.append(A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5))

    tfms += [
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ]
    return A.Compose(tfms)


def build_eval_transforms(image_size: int, ignore_index: int = 255) -> A.Compose:
    return A.Compose(
        [
            A.PadIfNeeded(
                min_height=image_size,
                min_width=image_size,
                border_mode=0,
                value=0,
                mask_value=ignore_index,
            ),
            A.CenterCrop(height=image_size, width=image_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def build_inference_transforms(image_size: int) -> A.Compose:
    """Resize-free normalization for inference (caller handles tiling/resize)."""
    return A.Compose([A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()])
