"""GeoVision evaluation entry point.

Example:
    python evaluate.py --checkpoint runs/<run>/checkpoints/best.pt --split test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.common import get_device, setup_logging
from src.config import Config, load_config
from src.datamodule import build_dataset, build_loader
from src.evaluation.evaluator import evaluate_model
from src.taxonomy import Taxonomy
from models.builder import build_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a GeoVision checkpoint.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default=None, help="Override config; defaults to the one in the checkpoint.")
    p.add_argument("--split", default="test")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--num-qualitative", type=int, default=8)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    logger = setup_logging()

    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = load_config(args.config) if args.config else Config(ckpt["config"])

    taxonomy = Taxonomy.from_yaml(cfg.classes_config)
    model = build_model(cfg.model, taxonomy.num_classes)
    model.load_state_dict(ckpt["model_state"])
    logger.info("Loaded checkpoint %s (trained epoch %s)", args.checkpoint, ckpt.get("epoch"))

    dataset = build_dataset(cfg, taxonomy, split=args.split, train=False)
    loader = build_loader(cfg, dataset, shuffle=False, batch_size=args.batch_size or int(cfg.train.batch_size))
    logger.info("Evaluating %d samples on split='%s'", len(dataset), args.split)

    out_dir = Path(args.out_dir) if args.out_dir else Path(args.checkpoint).parent.parent / f"eval_{args.split}"
    result = evaluate_model(model, loader, taxonomy, device, out_dir, args.num_qualitative)

    logger.info("mIoU=%.4f | pixel_acc=%.4f | mean_dice=%.4f",
                result["mIoU"], result["pixel_accuracy"], result["mean_dice"])
    logger.info("Per-class IoU:")
    for name, iou in result["per_class_iou"].items():
        present = result["class_present"][name]
        logger.info("  %-14s %.4f %s", name, iou, "" if present else "(absent in GT)")
    logger.info("Artifacts written to %s", out_dir)
    print(json.dumps({k: v for k, v in result.items() if not k.startswith("per_class")}, indent=2))


if __name__ == "__main__":
    main()
