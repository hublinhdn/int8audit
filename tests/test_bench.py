import numpy as np

from int8audit.bench import latency_round_robin, size_mb
from int8audit.calibrate import SampleReader
from int8audit.data import ArrayDataset
from int8audit.quantize import RULES, quantize


def test_round_robin_latency(tiny_model, tiny_data, tmp_path):
    x, y = tiny_data
    q = quantize(tiny_model, tmp_path / "q.onnx", SampleReader(ArrayDataset(x, y), np.arange(32), "input"),
                 RULES["minmax"])
    res = latency_round_robin([str(tiny_model), str(q)], (1, 3, 16, 16), iters=5, warmup=1, rounds=2)
    assert set(res) == {str(tiny_model), str(q)}
    for lat in res.values():
        assert len(lat.round_medians) == 2
        assert lat.median_ms > 0 and lat.p95_ms > 0


def test_size_mb(tiny_model):
    assert size_mb(tiny_model) > 0
