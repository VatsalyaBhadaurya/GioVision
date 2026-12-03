"""Label remapping from native dataset taxonomies to the GeoVision taxonomy.

Never assume two datasets share label definitions. Each dataset declares an
explicit remap config (configs/remap/<dataset>.yaml). Two mask encodings are
supported:

  type: index  -> single-channel masks with integer class ids
  type: rgb    -> 3-channel masks with class-specific colors

Unmapped native values / colors are sent to ignore_index (never guessed).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple, Union

import numpy as np
import yaml


class LabelRemapper:
    def __init__(self, config_path: Union[str, Path], ignore_index: int = 255):
        self.config_path = Path(config_path)
        if not self.config_path.exists():
            raise FileNotFoundError(f"Remap config not found: {self.config_path}")
        with open(self.config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        self.dataset: str = cfg.get("dataset", self.config_path.stem)
        self.type: str = cfg["type"]
        self.ignore_index: int = int(cfg.get("ignore_index", ignore_index))

        if self.type == "index":
            self._build_index_lut(cfg["mapping"])
        elif self.type == "rgb":
            self._build_rgb_lut(cfg)
        else:
            raise ValueError(f"Unknown remap type '{self.type}' (expected index|rgb).")

    # -- builders ----------------------------------------------------------
    def _resolve(self, value) -> int:
        if isinstance(value, str) and value.lower() == "ignore":
            return self.ignore_index
        return int(value)

    def _build_index_lut(self, mapping: Dict) -> None:
        # 256-entry LUT; unspecified native ids default to ignore.
        lut = np.full(256, self.ignore_index, dtype=np.int64)
        for native_id, target in mapping.items():
            native_id = int(native_id)
            if not 0 <= native_id < 256:
                raise ValueError(f"Native index {native_id} out of [0,255].")
            lut[native_id] = self._resolve(target)
        self._lut = lut

    def _build_rgb_lut(self, cfg: Dict) -> None:
        self._rgb_map: Dict[Tuple[int, int, int], int] = {}
        for entry in cfg["mapping"]:
            color = tuple(int(c) for c in entry["color"])
            if len(color) != 3:
                raise ValueError(f"RGB color must have 3 channels, got {color}.")
            self._rgb_map[color] = self._resolve(entry["to"])
        default = cfg.get("default", "ignore")
        self._rgb_default = self._resolve(default)

    # -- application -------------------------------------------------------
    def __call__(self, mask: np.ndarray) -> np.ndarray:
        return self.remap(mask)

    def remap(self, mask: np.ndarray) -> np.ndarray:
        """Convert a native mask to a canonical (H, W) int64 label mask."""
        if self.type == "index":
            if mask.ndim == 3:
                # some index masks are stored as grayscale-in-RGB; collapse if uniform
                if mask.shape[2] in (3, 4) and np.all(mask[..., 0:1] == mask[..., :3]):
                    mask = mask[..., 0]
                else:
                    raise ValueError(
                        f"Index remap expects single-channel mask, got shape {mask.shape}."
                    )
            if mask.dtype != np.uint8 and mask.max() > 255:
                raise ValueError("Index mask has values > 255; cannot remap via 8-bit LUT.")
            return self._lut[mask.astype(np.int64)]

        # rgb
        if mask.ndim != 3 or mask.shape[2] < 3:
            raise ValueError(f"RGB remap expects (H, W, 3) mask, got shape {mask.shape}.")
        rgb = mask[..., :3].astype(np.int64)
        out = np.full(rgb.shape[:2], self._rgb_default, dtype=np.int64)
        for color, target in self._rgb_map.items():
            match = (rgb[..., 0] == color[0]) & (rgb[..., 1] == color[1]) & (rgb[..., 2] == color[2])
            out[match] = target
        return out
