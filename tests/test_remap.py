import numpy as np

from datasets.remap import LabelRemapper


def test_index_remap_loveda():
    rm = LabelRemapper("configs/remap/loveda.yaml")
    native = np.array([[0, 1, 2], [3, 4, 6]], dtype=np.uint8)
    out = rm(native)
    # 0->ignore, 1->0 (bg), 2->4 (building), 3->5 (road), 4->3 (water), 6->1 (veg)
    assert out[0, 0] == 255
    assert out[0, 1] == 0
    assert out[0, 2] == 4
    assert out[1, 0] == 5
    assert out[1, 1] == 3
    assert out[1, 2] == 1


def test_unmapped_index_goes_to_ignore():
    rm = LabelRemapper("configs/remap/landcover_ai.yaml")
    native = np.array([[99]], dtype=np.uint8)  # not in mapping
    assert rm(native)[0, 0] == 255


def test_rgb_remap_deepglobe():
    rm = LabelRemapper("configs/remap/deepglobe.yaml")
    mask = np.zeros((2, 2, 3), dtype=np.uint8)
    mask[0, 0] = (0, 0, 255)     # water -> 3
    mask[0, 1] = (0, 255, 0)     # forest -> 1
    mask[1, 0] = (0, 0, 0)       # unknown -> ignore
    mask[1, 1] = (123, 7, 9)     # unlisted -> default ignore
    out = rm(mask)
    assert out[0, 0] == 3
    assert out[0, 1] == 1
    assert out[1, 0] == 255
    assert out[1, 1] == 255
