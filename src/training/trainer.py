"""Reproducible training loop with AMP, grad accumulation, scheduling,
checkpointing, early stopping and JSON/curve logging.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..common import count_parameters
from .metrics import SegmentationMetrics
from .scheduler import build_scheduler


@dataclass
class TrainState:
    epoch: int = 0
    best_miou: float = -1.0
    epochs_no_improve: int = 0
    history: List[Dict] = field(default_factory=list)


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        loss_fn: nn.Module,
        cfg,
        device: torch.device,
        run_dir: Path,
        num_classes: int,
        ignore_index: int,
        class_names: List[str],
        logger,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.loss_fn = loss_fn
        self.cfg = cfg
        self.device = device
        self.run_dir = Path(run_dir)
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.class_names = class_names
        self.logger = logger

        tcfg = cfg.train
        self.epochs = int(tcfg.epochs)
        self.grad_accum = max(1, int(tcfg.get("grad_accum_steps", 1)))
        self.amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
        self.clip_grad = float(tcfg.get("clip_grad_norm", 0) or 0)
        self.log_interval = int(tcfg.get("log_interval", 20))
        self.patience = int(tcfg.get("early_stopping_patience", 0) or 0)

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=float(tcfg.lr),
            weight_decay=float(tcfg.get("weight_decay", 0.01)),
        )
        steps_per_epoch = max(1, len(train_loader) // self.grad_accum)
        total_steps = steps_per_epoch * self.epochs
        warmup_steps = steps_per_epoch * int(tcfg.get("warmup_epochs", 0))
        self.scheduler = build_scheduler(
            self.optimizer, tcfg.get("scheduler", "cosine"), total_steps, warmup_steps
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.state = TrainState()
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

    # -- epochs ------------------------------------------------------------
    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        running = 0.0
        n = 0
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [train]", leave=False)
        for step, batch in enumerate(pbar):
            images = batch["image"].to(self.device, non_blocking=True)
            masks = batch["mask"].to(self.device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=self.amp):
                logits = self.model(images)
                loss = self.loss_fn(logits, masks) / self.grad_accum

            self.scaler.scale(loss).backward()

            if (step + 1) % self.grad_accum == 0:
                if self.clip_grad > 0:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                if self.scheduler is not None:
                    self.scheduler.step()

            running += loss.item() * self.grad_accum * images.size(0)
            n += images.size(0)
            if step % self.log_interval == 0:
                lr = self.optimizer.param_groups[0]["lr"]
                pbar.set_postfix(loss=f"{loss.item() * self.grad_accum:.4f}", lr=f"{lr:.2e}")
        return running / max(1, n)

    @torch.no_grad()
    def _validate(self, epoch: int) -> Dict:
        self.model.eval()
        metrics = SegmentationMetrics(self.num_classes, self.ignore_index, self.class_names)
        running = 0.0
        n = 0
        for batch in tqdm(self.val_loader, desc=f"Epoch {epoch} [val]", leave=False):
            images = batch["image"].to(self.device, non_blocking=True)
            masks = batch["mask"].to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=self.amp):
                logits = self.model(images)
                loss = self.loss_fn(logits, masks)
            metrics.update(logits.float(), masks)
            running += loss.item() * images.size(0)
            n += images.size(0)
        result = metrics.compute()
        result["val_loss"] = running / max(1, n)
        return result

    # -- checkpointing -----------------------------------------------------
    def _save_checkpoint(self, name: str, metrics: Dict) -> None:
        ckpt = {
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "epoch": self.state.epoch,
            "best_miou": self.state.best_miou,
            "config": self.cfg.to_dict(),
            "num_classes": self.num_classes,
            "ignore_index": self.ignore_index,
            "class_names": self.class_names,
            "metrics": metrics,
        }
        torch.save(ckpt, self.ckpt_dir / name)

    def _dump_history(self) -> None:
        with open(self.run_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(self.state.history, f, indent=2)

    # -- driver ------------------------------------------------------------
    def fit(self) -> TrainState:
        self.logger.info(
            "Model params: %s | AMP: %s | grad_accum: %d",
            f"{count_parameters(self.model):,}",
            self.amp,
            self.grad_accum,
        )
        save_best_only = bool(self.cfg.output.get("save_best_only", True))

        for epoch in range(1, self.epochs + 1):
            self.state.epoch = epoch
            t0 = time.time()
            train_loss = self._train_epoch(epoch)
            val = self._validate(epoch)
            dt = time.time() - t0

            record = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val["val_loss"],
                "mIoU": val["mIoU"],
                "pixel_accuracy": val["pixel_accuracy"],
                "mean_pixel_accuracy": val["mean_pixel_accuracy"],
                "mean_dice": val["mean_dice"],
                "per_class_iou": val["per_class_iou"],
                "lr": self.optimizer.param_groups[0]["lr"],
                "seconds": dt,
            }
            self.state.history.append(record)
            self._dump_history()
            self.logger.info(
                "Epoch %d/%d | train %.4f | val %.4f | mIoU %.4f | pixAcc %.4f | %.1fs",
                epoch, self.epochs, train_loss, val["val_loss"], val["mIoU"],
                val["pixel_accuracy"], dt,
            )

            improved = val["mIoU"] > self.state.best_miou
            if improved:
                self.state.best_miou = val["mIoU"]
                self.state.epochs_no_improve = 0
                self._save_checkpoint("best.pt", val)
                self.logger.info("  new best mIoU %.4f -> saved best.pt", val["mIoU"])
            else:
                self.state.epochs_no_improve += 1

            if not save_best_only:
                self._save_checkpoint("last.pt", val)

            if self.patience > 0 and self.state.epochs_no_improve >= self.patience:
                self.logger.info(
                    "Early stopping: no mIoU improvement for %d epochs.", self.patience
                )
                break

        self.logger.info("Training finished. Best mIoU: %.4f", self.state.best_miou)
        return self.state
