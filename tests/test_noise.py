import math

import numpy as np
import pytest

from int8audit.data import ArrayDataset
from int8audit.evaluate import Evaluator
from int8audit.noise import NoiseResult, compare, measure
from int8audit.quantize import RULES, Rule


def _res(values, seeds=None):
    seeds = seeds or list(range(1, len(values) + 1))
    return NoiseResult("m", "r", 256, seeds, list(values), {})


def test_result_statistics():
    r = _res([0.5, 0.6, 0.7])
    assert r.mean == pytest.approx(0.6) and r.sd == pytest.approx(0.1)
    assert r.min == 0.5 and r.max == 0.7
    assert math.isnan(_res([0.5]).sd)


def test_compare_clear_difference():
    c = compare(_res([0.50, 0.51, 0.49]), _res([0.40, 0.41, 0.39]))
    assert c.verdict == "a>b" and c.diff == pytest.approx(0.10) and not c.flips


def test_compare_within_noise_with_flips():
    c = compare(_res([0.50, 0.52, 0.48]), _res([0.51, 0.49, 0.50]))
    assert c.verdict == "within noise" and c.flips


def test_compare_needs_two_values():
    with pytest.raises(ValueError):
        compare(_res([0.5]), _res([0.4, 0.5]))


def test_measure_three_seeds(tiny_model, tiny_data, tmp_path):
    x, y = tiny_data
    ds = ArrayDataset(x, y)
    ev = Evaluator(ds, np.arange(100, 200), "top1")
    r = measure(tiny_model, ds, np.arange(100), ev, RULES["minmax"], n_calib=32, seeds=(1, 2, 3),
                workdir=tmp_path)
    assert len(r.values) == 3 and all(0.0 <= v <= 1.0 for v in r.values) and not r.failures


def test_measure_records_failures_and_continues(tiny_model, tiny_data, tmp_path):
    x, y = tiny_data
    ds = ArrayDataset(x, y)
    ev = Evaluator(ds, np.arange(100, 200), "top1")
    r = measure(tiny_model, ds, np.arange(100), ev, Rule("bad", "bogus"), n_calib=32, seeds=(1, 2, 3),
                workdir=tmp_path)
    assert r.values == [] and sorted(r.failures) == [1, 2, 3]


def test_measure_fixed_batch_model(tiny_model_fixed_batch, tiny_data, tmp_path):
    x, y = tiny_data
    ds = ArrayDataset(x, y)
    ev = Evaluator(ds, np.arange(100, 130), "top1")
    r = measure(tiny_model_fixed_batch, ds, np.arange(100), ev, RULES["minmax"], n_calib=8, seeds=(1,),
                workdir=tmp_path)
    assert not r.failures and len(r.values) == 1


def test_threshold_floor_when_draws_are_identical():
    c = compare(_res([0.500, 0.500]), _res([0.501, 0.501]), resolution=0.01)
    assert c.threshold == pytest.approx(0.01) and c.verdict == "within noise"


def test_paired_verdict_is_sharper_when_the_draws_are_shared():
    a = _res([0.50, 0.52, 0.48])
    b = _res([0.49, 0.51, 0.47])  # one point below a on every draw
    c = compare(a, b)
    assert c.verdict == "within noise"
    assert c.paired_verdict == "a>b" and c.paired_threshold == pytest.approx(0.0)


def test_no_paired_verdict_without_shared_draws():
    c = compare(_res([0.50, 0.52, 0.48]), _res([0.49, 0.51, 0.47], seeds=[7, 8, 9]))
    assert c.paired_verdict is None and c.paired_threshold is None
