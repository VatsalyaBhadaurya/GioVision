import numpy as np
import pytest
import torch

from src.training.metrics import SegmentationMetrics


def test_perfect_prediction():
    m = SegmentationMetrics(num_classes=3, ignore_index=255)
    target = torch.randint(0, 3, (2, 8, 8))
    m.update(target.clone(), target)  # preds == target
    res = m.compute()
    assert res["pixel_accuracy"] == pytest.approx(1.0)
    assert res["mIoU"] == pytest.approx(1.0)


def test_ignore_index_excluded():
    m = SegmentationMetrics(num_classes=2, ignore_index=255)
    target = torch.zeros(1, 4, 4, dtype=torch.long)
    target[0, 0, 0] = 255  # ignored
    preds = torch.zeros(1, 4, 4, dtype=torch.long)
    m.update(preds, target)
    # all non-ignored predicted correctly -> pixel acc 1.0, ignored pixel not counted
    res = m.compute()
    assert res["pixel_accuracy"] == pytest.approx(1.0)
    assert m.confusion_matrix().sum() == 15


def test_absent_class_not_in_mean():
    m = SegmentationMetrics(num_classes=3, ignore_index=255)
    target = torch.zeros(1, 4, 4, dtype=torch.long)  # only class 0 present
    m.update(target.clone(), target)
    res = m.compute()
    # class 1 and 2 absent -> excluded from mIoU; mIoU should be 1.0
    assert res["mIoU"] == pytest.approx(1.0)
    assert res["class_present"]["1"] is False


def test_logits_input():
    m = SegmentationMetrics(num_classes=3, ignore_index=255)
    logits = torch.randn(1, 3, 8, 8)
    target = torch.randint(0, 3, (1, 8, 8))
    m.update(logits, target)
    assert np.isfinite(m.compute()["mIoU"])
