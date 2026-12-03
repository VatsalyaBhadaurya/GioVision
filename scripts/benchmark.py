"""Measure model parameter count and inference latency / throughput.

Example:
    python scripts/benchmark.py --arch segformer --image-size 512
    python scripts/benchmark.py --checkpoint runs/<run>/checkpoints/best.pt
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common import count_parameters, get_device  # noqa: E402
from src.config import Config  # noqa: E402
from models.builder import build_model  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="Benchmark a GeoVision model.")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--arch", default="unet")
    p.add_argument("--encoder", default="resnet34")
    p.add_argument("--num-classes", type=int, default=9)
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    device = torch.device("cpu") if args.cpu else get_device()

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device)
        cfg = Config(ckpt["config"])
        model = build_model(cfg.model, ckpt["num_classes"])
        model.load_state_dict(ckpt["model_state"])
        arch = cfg.model.arch
    else:
        model = build_model(
            {"arch": args.arch, "encoder": args.encoder, "encoder_weights": None, "in_channels": 3},
            args.num_classes,
        )
        arch = args.arch

    model = model.to(device).eval()
    params = count_parameters(model)
    x = torch.randn(args.batch_size, 3, args.image_size, args.image_size, device=device)

    with torch.no_grad():
        for _ in range(args.warmup):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.iters):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

    per_batch_ms = elapsed / args.iters * 1000
    imgs_per_s = args.batch_size * args.iters / elapsed

    print(f"arch            : {arch}")
    print(f"device          : {device}")
    print(f"input           : {args.batch_size}x3x{args.image_size}x{args.image_size}")
    print(f"parameters      : {params:,} ({params / 1e6:.2f} M)")
    print(f"latency / batch : {per_batch_ms:.2f} ms")
    print(f"throughput      : {imgs_per_s:.1f} images/s")


if __name__ == "__main__":
    main()
