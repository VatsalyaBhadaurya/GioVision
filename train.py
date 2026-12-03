"""GeoVision training entry point.

Examples:
    python train.py --config configs/base.yaml
    python train.py --config configs/base.yaml --arch segformer --epochs 60 --batch-size 6
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import torch

from src.common import get_device, set_seed, setup_logging
from src.config import load_config, save_config
from src.datamodule import build_dataset, build_loader, build_train_val_loaders
from src.taxonomy import Taxonomy
from src.training.losses import build_loss
from src.training.trainer import Trainer
from src.visualization.plots import plot_per_class_iou, plot_training_curves
from datasets.stats import compute_class_pixel_counts, inverse_frequency_weights
from models.builder import build_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a GeoVision segmentation model.")
    p.add_argument("--config", default="configs/base.yaml")
    # Common CLI overrides (dotted keys map into the YAML).
    p.add_argument("--arch", dest="model.arch")
    p.add_argument("--encoder", dest="model.encoder")
    p.add_argument("--epochs", dest="train.epochs", type=int)
    p.add_argument("--batch-size", dest="train.batch_size", type=int)
    p.add_argument("--lr", dest="train.lr", type=float)
    p.add_argument("--image-size", dest="data.image_size", type=int)
    p.add_argument("--dataset", dest="data.dataset")
    p.add_argument("--manifest", dest="data.manifest")
    p.add_argument("--root", dest="data.root")
    p.add_argument("--remap", dest="data.remap_config")
    p.add_argument("--run-name", dest="output.run_name")
    p.add_argument("--seed", dest="seed", type=int)
    p.add_argument("--no-amp", dest="train.amp", action="store_const", const=False)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {k: v for k, v in vars(args).items() if k != "config" and v is not None}
    cfg = load_config(args.config, overrides)

    set_seed(int(cfg.seed))
    device = get_device()

    run_name = cfg.output.get("run_name") or f"{datetime.now():%Y%m%d_%H%M%S}_{cfg.model.arch}"
    run_dir = Path(cfg.output.get("dir", "runs")) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(run_dir / "train.log")
    logger.info("Run dir: %s | device: %s", run_dir, device)

    taxonomy = Taxonomy.from_yaml(cfg.classes_config)
    logger.info("Taxonomy: %s", taxonomy)
    save_config(cfg, run_dir / "config.yaml")

    train_loader, val_loader = build_train_val_loaders(cfg, taxonomy)
    logger.info("Train samples: %d | Val samples: %d", len(train_loader.dataset), len(val_loader.dataset))

    # Class weights.
    class_weights = None
    cw_cfg = cfg.loss.get("class_weights")
    if cw_cfg == "auto":
        logger.info("Computing inverse-frequency class weights from the train split...")
        scan_ds = build_dataset(cfg, taxonomy, split="train", train=False)
        counts = compute_class_pixel_counts(scan_ds, taxonomy.num_classes, taxonomy.ignore_index)
        class_weights = inverse_frequency_weights(counts).to(device)
        logger.info("Class pixel counts: %s", dict(zip(taxonomy.names, counts.tolist())))
        logger.info("Class weights: %s", [round(w, 3) for w in class_weights.tolist()])
    elif isinstance(cw_cfg, (list, tuple)):
        class_weights = torch.tensor([float(w) for w in cw_cfg], dtype=torch.float32).to(device)

    model = build_model(cfg.model, taxonomy.num_classes)
    loss_fn = build_loss(cfg.loss, taxonomy.ignore_index, class_weights)

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        cfg=cfg,
        device=device,
        run_dir=run_dir,
        num_classes=taxonomy.num_classes,
        ignore_index=taxonomy.ignore_index,
        class_names=taxonomy.names,
        logger=logger,
    )
    state = trainer.fit()

    if state.history:
        plot_training_curves(state.history, run_dir / "training_curves.png")
        plot_per_class_iou(state.history[-1]["per_class_iou"], run_dir / "final_per_class_iou.png")
        logger.info("Saved curves to %s", run_dir)
    logger.info("Best checkpoint: %s (mIoU=%.4f)", run_dir / "checkpoints" / "best.pt", state.best_miou)


if __name__ == "__main__":
    main()
