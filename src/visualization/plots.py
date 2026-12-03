"""Matplotlib plots for training curves, per-class IoU and confusion matrices."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Union

import matplotlib

matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt
import numpy as np


def plot_training_curves(history: List[Dict], out_path: Union[str, Path]) -> None:
    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(epochs, [h["train_loss"] for h in history], label="train", marker="o", ms=3)
    ax1.plot(epochs, [h["val_loss"] for h in history], label="val", marker="o", ms=3)
    ax1.set_xlabel("epoch"); ax1.set_ylabel("loss"); ax1.set_title("Loss"); ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs, [h["mIoU"] for h in history], color="tab:green", marker="o", ms=3, label="mIoU")
    ax2.plot(epochs, [h["pixel_accuracy"] for h in history], color="tab:blue", marker="o", ms=3, label="pixel acc")
    ax2.set_xlabel("epoch"); ax2.set_ylabel("score"); ax2.set_title("Validation mIoU / Pixel Acc")
    ax2.set_ylim(0, 1); ax2.legend(); ax2.grid(alpha=0.3)

    fig.tight_layout()
    _save(fig, out_path)


def plot_per_class_iou(per_class_iou: Dict[str, float], out_path: Union[str, Path]) -> None:
    names = list(per_class_iou.keys())
    vals = [per_class_iou[n] for n in names]
    fig, ax = plt.subplots(figsize=(max(6, len(names) * 0.8), 4.5))
    bars = ax.bar(names, vals, color="tab:cyan", edgecolor="black", linewidth=0.5)
    ax.set_ylim(0, 1); ax.set_ylabel("IoU"); ax.set_title("Per-class IoU")
    ax.axhline(np.mean(vals), color="red", ls="--", lw=1, label=f"mIoU={np.mean(vals):.3f}")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    plt.xticks(rotation=45, ha="right"); ax.legend()
    fig.tight_layout()
    _save(fig, out_path)


def plot_confusion_matrix(
    cm: np.ndarray, class_names: List[str], out_path: Union[str, Path], normalize: bool = True
) -> None:
    mat = cm.astype(np.float64)
    if normalize:
        row_sums = mat.sum(axis=1, keepdims=True)
        mat = np.divide(mat, row_sums, out=np.zeros_like(mat), where=row_sums > 0)

    fig, ax = plt.subplots(figsize=(max(6, len(class_names)), max(5, len(class_names) * 0.9)))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(class_names))); ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right"); ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Ground truth")
    ax.set_title("Confusion matrix" + (" (row-normalized)" if normalize else ""))
    thresh = mat.max() / 2 if mat.max() > 0 else 0.5
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            txt = f"{mat[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
            ax.text(j, i, txt, ha="center", va="center",
                    color="white" if mat[i, j] > thresh else "black", fontsize=7)
    fig.tight_layout()
    _save(fig, out_path)


def _save(fig, out_path: Union[str, Path]) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
