import math

import numpy as np
import onnx

from int8audit.calibrate import SampleReader
from int8audit.data import ArrayDataset
from int8audit.locate import tensor_errors
from int8audit.quantize import RULES, quantize


def test_tensor_errors_on_tiny_model(tiny_model, tiny_data, tmp_path):
    x, y = tiny_data
    ds = ArrayDataset(x, y)
    q = quantize(tiny_model, tmp_path / "q.onnx", SampleReader(ds, np.arange(64), "input"), RULES["minmax"])
    errs = tensor_errors(tiny_model, q, SampleReader(ds, np.arange(64, 96), "input"))
    assert errs
    names = {t for n in onnx.load(str(tiny_model)).graph.node for t in list(n.input) + list(n.output)}
    for e in errs:
        assert e.name in names
        assert math.isfinite(e.qdq_sqnr_db) and math.isfinite(e.xmodel_sqnr_db)
