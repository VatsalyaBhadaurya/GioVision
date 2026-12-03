"""Inference engine supporting whole-image and overlapping-tile prediction.

Tiled inference accumulates softmax probabilities with a cosine (Hann) window
so tile boundaries blend smoothly, then argmaxes once over the full canvas.
Predictions are returned at the input image's original resolution.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from ..common import get_device
from ..preprocessing.transforms import IMAGENET_MEAN, IMAGENET_STD
from ..taxonomy import Taxonomy
from models.builder import build_model


class Predictor:
    def __init__(
        self,
        model: torch.nn.Module,
        num_classes: int,
        ignore_index: int,
        class_names,
        device: Optional[torch.device] = None,
    ):
        self.device = device or get_device()
        self.model = model.to(self.device).eval()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.class_names = class_names
        self._mean = np.array(IMAGENET_MEAN, dtype=np.float32)
        self._std = np.array(IMAGENET_STD, dtype=np.float32)

    # -- construction ------------------------------------------------------
    @classmethod
    def from_checkpoint(
        cls, ckpt_path: Union[str, Path], device: Optional[torch.device] = None
    ) -> "Predictor":
        device = device or get_device()
        ckpt = torch.load(str(ckpt_path), map_location=device)
        cfg = ckpt["config"]
        num_classes = ckpt["num_classes"]
        model = build_model(cfg["model"], num_classes)
        model.load_state_dict(ckpt["model_state"])
        return cls(
            model=model,
            num_classes=num_classes,
            ignore_index=ckpt["ignore_index"],
            class_names=ckpt["class_names"],
            device=device,
        )

    # -- preprocessing -----------------------------------------------------
    def _normalize(self, image: np.ndarray) -> torch.Tensor:
        img = image.astype(np.float32) / 255.0
        img = (img - self._mean) / self._std
        return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)

    @torch.no_grad()
    def _forward_probs(self, image: np.ndarray) -> torch.Tensor:
        x = self._normalize(image).to(self.device)
        logits = self.model(x)
        return F.softmax(logits, dim=1)[0].cpu()  # [C, H, W]

    # -- public API --------------------------------------------------------
    @torch.no_grad()
    def predict(
        self,
        image: np.ndarray,
        tile_size: Optional[int] = None,
        overlap: float = 0.25,
        return_probs: bool = False,
    ):
        """Predict a label mask for an (H, W, 3) uint8 image.

        If tile_size is given and the image exceeds it, uses overlapping tiles.
        """
        if image.ndim != 3 or image.shape[2] < 3:
            raise ValueError(f"Expected (H, W, 3) image, got {image.shape}.")
        image = image[..., :3]
        H, W = image.shape[:2]

        if tile_size is not None and (H > tile_size or W > tile_size):
            probs = self._predict_tiled(image, tile_size, overlap)
        else:
            probs = self._forward_probs(image)
            if probs.shape[-2:] != (H, W):
                probs = F.interpolate(
                    probs.unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False
                )[0]

        pred = probs.argmax(dim=0).numpy().astype(np.int64)
        if return_probs:
            return pred, probs.numpy()
        return pred

    @torch.no_grad()
    def _predict_tiled(self, image: np.ndarray, tile: int, overlap: float) -> torch.Tensor:
        H, W = image.shape[:2]
        stride = max(1, int(tile * (1 - overlap)))
        window = _hann_window(tile)

        acc = torch.zeros(self.num_classes, H, W, dtype=torch.float32)
        weight = torch.zeros(1, H, W, dtype=torch.float32)

        ys = _tile_starts(H, tile, stride)
        xs = _tile_starts(W, tile, stride)
        for y in ys:
            for x in xs:
                patch = image[y:y + tile, x:x + tile]
                ph, pw = patch.shape[:2]
                if (ph, pw) != (tile, tile):
                    patch = np.pad(patch, ((0, tile - ph), (0, tile - pw), (0, 0)), mode="reflect")
                probs = self._forward_probs(patch)  # [C, tile, tile]
                if probs.shape[-2:] != (tile, tile):
                    probs = F.interpolate(
                        probs.unsqueeze(0), size=(tile, tile), mode="bilinear", align_corners=False
                    )[0]
                w = window[:ph, :pw]
                acc[:, y:y + ph, x:x + pw] += probs[:, :ph, :pw] * w
                weight[:, y:y + ph, x:x + pw] += w
        weight = weight.clamp_min(1e-6)
        return acc / weight


def _tile_starts(size: int, tile: int, stride: int):
    if size <= tile:
        return [0]
    starts = list(range(0, size - tile + 1, stride))
    if starts[-1] != size - tile:
        starts.append(size - tile)
    return starts


def _hann_window(tile: int) -> torch.Tensor:
    w = torch.hann_window(tile, periodic=False).clamp_min(1e-3)
    win2d = torch.outer(w, w)
    return win2d.unsqueeze(0)  # [1, tile, tile]
