"""Learning-rate schedulers with linear warmup."""
from __future__ import annotations

import math
from typing import Optional

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def build_scheduler(
    optimizer: Optimizer,
    kind: str,
    total_steps: int,
    warmup_steps: int = 0,
    poly_power: float = 0.9,
) -> Optional[LambdaLR]:
    kind = (kind or "none").lower()
    if kind == "none":
        return None

    warmup_steps = max(0, min(warmup_steps, total_steps - 1))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, progress)
        if kind == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        if kind == "poly":
            return (1.0 - progress) ** poly_power
        raise ValueError(f"Unknown scheduler '{kind}' (expected cosine|poly|none).")

    return LambdaLR(optimizer, lr_lambda)
