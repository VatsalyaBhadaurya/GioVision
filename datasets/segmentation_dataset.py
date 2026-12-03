"""Manifest-driven semantic segmentation dataset.

A manifest is a CSV with columns: image_path, mask_path, split. Paths may be
absolute or relative to `root`. The dataset applies the dataset-specific
LabelRemapper, then the albumentations transform, and validates tensor shapes
and label ranges so bad data fails loudly rather than silently.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

from .io import read_image, read_mask
from .remap import LabelRemapper


class SegmentationDataset(Dataset):
    def __init__(
        self,
        manifest: Union[str, Path],
        split: str,
        num_classes: int,
        ignore_index: int,
        remapper: Optional[LabelRemapper] = None,
        transform: Optional[Callable] = None,
        root: Optional[Union[str, Path]] = None,
    ):
        self.manifest_path = Path(manifest)
        self.split = split
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.remapper = remapper
        self.transform = transform
        self.root = Path(root) if root is not None else None

        self.samples: List[Tuple[Path, Path]] = self._load_manifest()
        if not self.samples:
            raise ValueError(
                f"No samples for split='{split}' in manifest {self.manifest_path}."
            )

    def _resolve(self, p: str) -> Path:
        path = Path(p)
        if not path.is_absolute() and self.root is not None:
            path = self.root / path
        return path

    def _load_manifest(self) -> List[Tuple[Path, Path]]:
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")
        samples: List[Tuple[Path, Path]] = []
        with open(self.manifest_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            required = {"image_path", "mask_path", "split"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(
                    f"Manifest must have columns {required}, got {reader.fieldnames}."
                )
            for row in reader:
                if row["split"].strip() == self.split:
                    samples.append(
                        (self._resolve(row["image_path"]), self._resolve(row["mask_path"]))
                    )
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, mask_path = self.samples[idx]
        image = read_image(img_path)
        mask = read_mask(mask_path)

        if self.remapper is not None:
            mask = self.remapper(mask)
        mask = mask.astype(np.int64)

        if image.shape[:2] != mask.shape[:2]:
            raise ValueError(
                f"Image/mask size mismatch for idx {idx}: "
                f"{image.shape[:2]} vs {mask.shape[:2]} ({img_path})."
            )

        # Normalize image dtype to uint8 range expected by albumentations Normalize.
        if image.dtype != np.uint8:
            image = _to_uint8(image)
        image = np.ascontiguousarray(image[..., :3])

        if self.transform is not None:
            out = self.transform(image=image, mask=mask)
            image_t, mask_t = out["image"], out["mask"]
        else:
            image_t = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            mask_t = torch.from_numpy(mask)

        mask_t = mask_t.long()
        self._validate(image_t, mask_t, idx)
        return {"image": image_t, "mask": mask_t, "image_path": str(img_path)}

    def _validate(self, image: torch.Tensor, mask: torch.Tensor, idx: int) -> None:
        if image.ndim != 3:
            raise ValueError(f"Image tensor must be CHW, got {tuple(image.shape)} (idx {idx}).")
        if mask.ndim != 2:
            raise ValueError(f"Mask tensor must be HW, got {tuple(mask.shape)} (idx {idx}).")
        valid = mask[mask != self.ignore_index]
        if valid.numel() > 0:
            lo, hi = int(valid.min()), int(valid.max())
            if lo < 0 or hi >= self.num_classes:
                raise ValueError(
                    f"Label out of range [0,{self.num_classes - 1}] at idx {idx}: "
                    f"found [{lo},{hi}]. Check the remap config."
                )


def _to_uint8(image: np.ndarray) -> np.ndarray:
    """Scale higher-bit-depth imagery to uint8 using per-image min-max."""
    img = image.astype(np.float32)
    lo, hi = np.percentile(img, 1), np.percentile(img, 99)
    if hi <= lo:
        hi = img.max()
        lo = img.min()
    if hi <= lo:
        return np.zeros_like(img, dtype=np.uint8)
    img = np.clip((img - lo) / (hi - lo), 0, 1) * 255.0
    return img.astype(np.uint8)
