"""Build datasets and dataloaders from a config + taxonomy."""
from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch.utils.data import DataLoader

from datasets.remap import LabelRemapper
from datasets.segmentation_dataset import SegmentationDataset

from .preprocessing.transforms import build_eval_transforms, build_train_transforms
from .taxonomy import Taxonomy


def build_dataset(cfg, taxonomy: Taxonomy, split: str, train: bool) -> SegmentationDataset:
    dcfg = cfg.data
    remapper = LabelRemapper(dcfg.remap_config, ignore_index=taxonomy.ignore_index)
    image_size = int(dcfg.image_size)
    if train:
        tfm = build_train_transforms(image_size, cfg.augmentation, taxonomy.ignore_index)
    else:
        tfm = build_eval_transforms(image_size, taxonomy.ignore_index)
    return SegmentationDataset(
        manifest=dcfg.manifest,
        split=split,
        num_classes=taxonomy.num_classes,
        ignore_index=taxonomy.ignore_index,
        remapper=remapper,
        transform=tfm,
        root=dcfg.get("root"),
    )


def build_loader(cfg, dataset, shuffle: bool, batch_size: Optional[int] = None) -> DataLoader:
    dcfg = cfg.data
    tcfg = cfg.train
    return DataLoader(
        dataset,
        batch_size=batch_size or int(tcfg.batch_size),
        shuffle=shuffle,
        num_workers=int(dcfg.get("num_workers", 4)),
        pin_memory=bool(dcfg.get("pin_memory", True)),
        drop_last=shuffle,
        persistent_workers=int(dcfg.get("num_workers", 4)) > 0,
    )


def build_train_val_loaders(cfg, taxonomy: Taxonomy) -> Tuple[DataLoader, DataLoader]:
    train_ds = build_dataset(cfg, taxonomy, split="train", train=True)
    val_ds = build_dataset(cfg, taxonomy, split="val", train=False)
    train_loader = build_loader(cfg, train_ds, shuffle=True)
    val_loader = build_loader(cfg, val_ds, shuffle=False, batch_size=max(1, int(cfg.train.batch_size)))
    return train_loader, val_loader
