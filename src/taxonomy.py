"""Canonical GeoVision class taxonomy.

The taxonomy is the single source of truth for class ids, names and colors.
It is loaded from a YAML file (configs/classes.yaml) so the schema is never
hardcoded throughout the codebase.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np
import yaml


@dataclass(frozen=True)
class ClassInfo:
    id: int
    name: str
    color: Tuple[int, int, int]
    description: str = ""


class Taxonomy:
    """Immutable view over the canonical class schema."""

    def __init__(self, classes: Sequence[ClassInfo], ignore_index: int):
        if not classes:
            raise ValueError("Taxonomy must contain at least one class.")
        ids = [c.id for c in classes]
        if sorted(ids) != list(range(len(ids))):
            raise ValueError(
                f"Class ids must be contiguous 0..N-1, got {sorted(ids)}."
            )
        if ignore_index in ids:
            raise ValueError(
                f"ignore_index={ignore_index} collides with a valid class id."
            )
        self._classes: List[ClassInfo] = sorted(classes, key=lambda c: c.id)
        self.ignore_index = int(ignore_index)

    # -- constructors ------------------------------------------------------
    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "Taxonomy":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Taxonomy config not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        ignore_index = int(cfg.get("ignore_index", 255))
        classes = [
            ClassInfo(
                id=int(c["id"]),
                name=str(c["name"]),
                color=tuple(int(v) for v in c["color"]),
                description=str(c.get("description", "")),
            )
            for c in cfg["classes"]
        ]
        return cls(classes, ignore_index)

    # -- accessors ---------------------------------------------------------
    @property
    def num_classes(self) -> int:
        return len(self._classes)

    @property
    def names(self) -> List[str]:
        return [c.name for c in self._classes]

    @property
    def classes(self) -> List[ClassInfo]:
        return list(self._classes)

    def name(self, class_id: int) -> str:
        return self._classes[class_id].name

    def color_map(self) -> np.ndarray:
        """Return an (num_classes, 3) uint8 array of RGB colors."""
        return np.array([c.color for c in self._classes], dtype=np.uint8)

    def colorize(self, mask: np.ndarray) -> np.ndarray:
        """Map a (H, W) label mask to an (H, W, 3) uint8 RGB image.

        ignore_index pixels are rendered black.
        """
        if mask.ndim != 2:
            raise ValueError(f"Expected 2D mask, got shape {mask.shape}.")
        colors = self.color_map()
        rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
        valid = (mask >= 0) & (mask < self.num_classes)
        rgb[valid] = colors[mask[valid]]
        return rgb

    def __len__(self) -> int:
        return self.num_classes

    def __repr__(self) -> str:
        return (
            f"Taxonomy(num_classes={self.num_classes}, "
            f"ignore_index={self.ignore_index}, names={self.names})"
        )
