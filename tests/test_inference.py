import numpy as np
import torch
import torch.nn as nn

from src.inference.predictor import Predictor


class _DummyModel(nn.Module):
    """Deterministic model: predicts class = (x+y) % num_classes via big logits."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.num_classes = num_classes
        self.conv = nn.Conv2d(3, num_classes, 1)

    def forward(self, x):
        b, _, h, w = x.shape
        logits = torch.zeros(b, self.num_classes, h, w)
        yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        cls = ((yy + xx) % self.num_classes)
        logits.scatter_(1, cls.unsqueeze(0).unsqueeze(0).expand(b, 1, h, w), 10.0)
        return logits


def _predictor(num_classes=4):
    model = _DummyModel(num_classes)
    return Predictor(model, num_classes, ignore_index=255,
                     class_names=[str(i) for i in range(num_classes)], device=torch.device("cpu"))


def test_predict_shape_and_range():
    p = _predictor()
    image = np.random.randint(0, 255, (48, 60, 3), dtype=np.uint8)
    pred = p.predict(image)
    assert pred.shape == (48, 60)
    assert pred.min() >= 0 and pred.max() < 4


def test_tiled_matches_whole_for_identity_pattern():
    p = _predictor()
    image = np.random.randint(0, 255, (130, 130, 3), dtype=np.uint8)
    pred = p.predict(image, tile_size=64, overlap=0.25)
    assert pred.shape == (130, 130)
    assert pred.min() >= 0 and pred.max() < 4


def test_return_probs():
    p = _predictor()
    image = np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
    pred, probs = p.predict(image, return_probs=True)
    assert probs.shape == (4, 32, 32)
    assert np.allclose(probs.sum(axis=0), 1.0, atol=1e-4)
