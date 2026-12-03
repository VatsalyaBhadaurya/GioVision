import numpy as np
import pytest

from src.taxonomy import ClassInfo, Taxonomy


def test_load_from_yaml():
    tax = Taxonomy.from_yaml("configs/classes.yaml")
    assert tax.num_classes == 9
    assert tax.ignore_index == 255
    assert tax.names[0] == "background"
    assert tax.color_map().shape == (9, 3)


def test_colorize_respects_ignore():
    tax = Taxonomy.from_yaml("configs/classes.yaml")
    mask = np.array([[0, 1], [255, 3]], dtype=np.int64)
    rgb = tax.colorize(mask)
    assert rgb.shape == (2, 2, 3)
    # ignore pixel rendered black
    assert tuple(rgb[1, 0]) == (0, 0, 0)
    assert tuple(rgb[0, 1]) == tax.classes[1].color


def test_contiguous_id_validation():
    with pytest.raises(ValueError):
        Taxonomy([ClassInfo(0, "a", (0, 0, 0)), ClassInfo(2, "b", (1, 1, 1))], ignore_index=255)


def test_ignore_collision_rejected():
    with pytest.raises(ValueError):
        Taxonomy([ClassInfo(0, "a", (0, 0, 0))], ignore_index=0)
