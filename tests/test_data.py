import numpy as np
import pytest
from PIL import Image

from int8audit.data import ArrayDataset, ImageFolder, Preprocess


def test_preprocess_constant_image():
    img = Image.new("RGB", (40, 30), (124, 116, 104))
    out = Preprocess(32, 24)(img)
    assert out.shape == (3, 24, 24)
    assert out.dtype == np.float32
    assert np.abs(out).max() < 0.02


def test_imagefolder_numeric_order(tmp_path):
    for name in ["10", "0", "2"]:
        (tmp_path / name).mkdir()
        Image.new("RGB", (8, 8), (0, 0, 0)).save(tmp_path / name / "a.png")
    ds = ImageFolder(tmp_path, Preprocess(8, 8))
    assert list(ds.labels) == [0, 2, 10]
    x, y = ds[2]
    assert x.shape == (3, 8, 8) and y == 10


def test_bad_interpolation_raises():
    with pytest.raises(ValueError):
        Preprocess(32, 24, interpolation="lanczos-ish")


def test_array_dataset():
    ds = ArrayDataset(np.zeros((3, 3, 4, 4), np.float32), np.array([1, 2, 3]))
    assert len(ds) == 3 and ds[1][1] == 2


def test_imagefolder_skips_hidden_dirs(tmp_path):
    for name in ["0", "1", ".ipynb_checkpoints"]:
        (tmp_path / name).mkdir()
        Image.new("RGB", (8, 8), (0, 0, 0)).save(tmp_path / name / "a.png")
    ds = ImageFolder(tmp_path, Preprocess(8, 8))
    assert list(ds.labels) == [0, 1]  # numeric labels kept despite the hidden folder
