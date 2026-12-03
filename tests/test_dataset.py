import csv

import numpy as np
import pytest
from PIL import Image

from datasets.remap import LabelRemapper
from datasets.segmentation_dataset import SegmentationDataset
from src.preprocessing.transforms import build_eval_transforms


def _make_dataset(tmp_path, labels=(0, 1, 3, 4)):
    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()
    rows = []
    for i in range(3):
        img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[:32, :32] = labels[i % len(labels)]
        Image.fromarray(img).save(tmp_path / "images" / f"{i}.png")
        Image.fromarray(mask).save(tmp_path / "masks" / f"{i}.png")
        rows.append({"image_path": f"images/{i}.png", "mask_path": f"masks/{i}.png", "split": "train"})
    with open(tmp_path / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_path", "mask_path", "split"])
        w.writeheader()
        w.writerows(rows)
    return tmp_path / "manifest.csv"


def test_dataset_loads_and_transforms(tmp_path):
    manifest = _make_dataset(tmp_path)
    remapper = LabelRemapper("configs/remap/synthetic.yaml")
    tfm = build_eval_transforms(64, ignore_index=255)
    ds = SegmentationDataset(manifest, "train", num_classes=9, ignore_index=255,
                             remapper=remapper, transform=tfm, root=tmp_path)
    assert len(ds) == 3
    sample = ds[0]
    assert sample["image"].shape == (3, 64, 64)
    assert sample["mask"].shape == (64, 64)
    assert sample["mask"].dtype.is_floating_point is False


def test_dataset_missing_split_raises(tmp_path):
    manifest = _make_dataset(tmp_path)
    with pytest.raises(ValueError):
        SegmentationDataset(manifest, "nonexistent", num_classes=9, ignore_index=255, root=tmp_path)


def test_label_out_of_range_detected(tmp_path):
    # Write a mask with a label (50) outside the 9-class taxonomy and identity remap.
    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()
    Image.fromarray(np.zeros((32, 32, 3), np.uint8)).save(tmp_path / "images" / "a.png")
    bad = np.full((32, 32), 50, dtype=np.uint8)
    Image.fromarray(bad).save(tmp_path / "masks" / "a.png")
    with open(tmp_path / "m.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image_path", "mask_path", "split"])
        w.writeheader()
        w.writerow({"image_path": "images/a.png", "mask_path": "masks/a.png", "split": "train"})
    # No remapper -> raw label 50 should trip the range validation.
    ds = SegmentationDataset(tmp_path / "m.csv", "train", num_classes=9, ignore_index=255, root=tmp_path)
    with pytest.raises(ValueError):
        _ = ds[0]
