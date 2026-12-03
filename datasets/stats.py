"""Dataset statistics: class pixel frequencies and inverse-frequency weights."""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


def compute_class_pixel_counts(dataset: Dataset, num_classes: int, ignore_index: int) -> np.ndarray:
    """Count ground-truth pixels per class over a dataset (uses its transforms)."""
    counts = np.zeros(num_classes, dtype=np.int64)
    loader = DataLoader(dataset, batch_size=1, num_workers=0, shuffle=False)
    for batch in tqdm(loader, desc="Scanning class frequencies", leave=False):
        mask = batch["mask"].numpy().reshape(-1)
        mask = mask[mask != ignore_index]
        mask = mask[(mask >= 0) & (mask < num_classes)]
        counts += np.bincount(mask, minlength=num_classes)
    return counts


def inverse_frequency_weights(
    counts: np.ndarray, normalize: bool = True, clip: Optional[float] = 10.0
) -> torch.Tensor:
    """Median-frequency-balanced class weights from pixel counts.

    Classes absent from the training data receive weight 0 so they do not
    dominate the loss with a spurious large weight.
    """
    counts = counts.astype(np.float64)
    freq = counts / max(counts.sum(), 1.0)
    present = counts > 0
    weights = np.zeros_like(freq)
    if present.any():
        median = np.median(freq[present])
        weights[present] = median / (freq[present] + 1e-12)
        if clip is not None:
            weights[present] = np.clip(weights[present], 1.0 / clip, clip)
        if normalize:
            weights[present] = weights[present] / weights[present].mean()
    return torch.tensor(weights, dtype=torch.float32)
