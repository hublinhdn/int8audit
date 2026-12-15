import numpy as np
import pytest

from int8audit.calibrate import SampleReader, draw, split_pool
from int8audit.data import ArrayDataset


def test_draw_is_seeded_sorted_and_sized():
    a, b, c = draw(2000, 256, 1), draw(2000, 256, 1), draw(2000, 256, 2)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert len(a) == 256 and np.all(np.diff(a) > 0)


def test_draw_too_large_names_both_numbers():
    with pytest.raises(ValueError) as e:
        draw(100, 256, 1)
    assert "256" in str(e.value) and "100" in str(e.value)


def test_split_pool_disjoint_and_complete():
    calib, ev = split_pool(1000, 200, 0)
    assert len(calib) == 200 and len(ev) == 800
    assert not set(calib) & set(ev)
    assert sorted(set(calib) | set(ev)) == list(range(1000))


def test_sample_reader_batches_and_rewinds():
    ds = ArrayDataset(np.arange(40 * 3 * 2 * 2, dtype=np.float32).reshape(40, 3, 2, 2), np.zeros(40))
    r = SampleReader(ds, np.arange(40), "input", batch=16)
    sizes = []
    while (b := r.get_next()) is not None:
        sizes.append(b["input"].shape[0])
    assert sizes == [8, 8, 8, 8, 8]  # equal batches: histogram calibrators stack them into one array
    r.rewind()
    assert np.array_equal(r.get_next()["input"][0], ds[0][0])
