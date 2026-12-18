import math

import numpy as np
import onnx
import pytest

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
        # +inf is an exact reproduction (a Flatten reuses its input's grid); never NaN or -inf
        for v in (e.qdq_sqnr_db, e.xmodel_sqnr_db):
            assert not math.isnan(v) and v > -math.inf


def _dead_relu_model(path):
    """input -> Conv (bias -50, so its output is negative everywhere) -> Relu -> Add(input): the Conv output
    is all negative, so the Relu that follows zeroes it whatever its quantization does to the negative side."""
    from onnx import TensorProto, helper, numpy_helper
    w = np.full((3, 3, 1, 1), 0.1, np.float32)
    b = np.full(3, -50.0, np.float32)
    nodes = [helper.make_node("Conv", ["input", "w", "b"], ["c"]),
             helper.make_node("Relu", ["c"], ["r"]),
             helper.make_node("Add", ["r", "input"], ["out"])]
    g = helper.make_graph(nodes, "dead", [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", 3, 8, 8])],
                          [helper.make_tensor_value_info("out", TensorProto.FLOAT, ["N", 3, 8, 8])],
                          [numpy_helper.from_array(w, "w"), numpy_helper.from_array(b, "b")])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    onnx.save(m, str(path))
    return path


def test_tensor_feeding_only_relu_is_measured_after_the_relu(tiny_model, tiny_data, tmp_path):
    x, y = tiny_data
    ds = ArrayDataset(x, y)
    q = quantize(tiny_model, tmp_path / "q.onnx", SampleReader(ds, np.arange(64), "input"), RULES["minmax"],
                 keep_removable_activations=True)
    errs = {e.name: e for e in tensor_errors(tiny_model, q, SampleReader(ds, np.arange(64, 96), "input"))}
    assert errs["c1"].measured_after == "Relu" and errs["c2"].measured_after == "Relu"
    assert errs["r1"].measured_after == "" and errs["logits"].measured_after == ""


@pytest.mark.parametrize("keep", [False, True])
def test_negative_tensor_clamped_by_the_following_relu_shows_no_error(tmp_path, keep):
    """The MobileNetV3 false positive: a Conv output that is negative everywhere is quantized on a [0, max]
    grid, so every value becomes 0; the Relu after it gives 0 too, so nothing downstream changes. Measured
    before the Relu its SQNR was 0 dB, the worst of the model; measured as the Relu sees it there is no error.
    Without keep_removable_activations the Relu is gone and the same error appears under the Relu's output
    name, whose pre-quantization value is then the raw Conv output."""
    model = _dead_relu_model(tmp_path / "dead.onnx")
    x = np.random.default_rng(0).standard_normal((48, 3, 8, 8)).astype(np.float32)
    ds = ArrayDataset(x, np.zeros(48, np.int64))
    q = quantize(model, tmp_path / "q.onnx", SampleReader(ds, np.arange(32), "input"), RULES["minmax"],
                 keep_removable_activations=keep)
    errs = {e.name: e for e in tensor_errors(model, q, SampleReader(ds, np.arange(32, 48), "input"))}
    # all zero after the Relu, before and after quantization: no error at all
    assert errs["r"].qdq_sqnr_db == math.inf and errs["r"].xmodel_sqnr_db == math.inf
    if keep:  # the Relu is a node of its own, and the Conv output before it has its own QDQ pair
        assert errs["c"].measured_after == "Relu"
        assert errs["c"].qdq_sqnr_db == math.inf and errs["c"].xmodel_sqnr_db == math.inf
    else:  # ONNX Runtime dropped the Relu and the Conv writes "r" directly, its clamp done by the QDQ grid
        assert "c" not in errs


def test_sqnr_is_infinite_without_error_and_matches_onnxruntime_otherwise():
    from onnxruntime.quantization.qdq_loss_debug import compute_signal_to_quantization_noice_ratio as ort_sqnr

    from int8audit.locate import sqnr
    a = np.random.default_rng(0).standard_normal((4, 5)).astype(np.float32)
    b = a + 0.01
    assert sqnr([a], [a]) == math.inf
    assert sqnr([np.zeros_like(a)], [np.zeros_like(a)]) == math.inf
    assert sqnr([a], [b]) == pytest.approx(ort_sqnr([a], [b]))


def test_the_graph_input_comes_first_in_graph_order(tiny_model, tiny_data, tmp_path):
    x, y = tiny_data
    ds = ArrayDataset(x, y)
    q = quantize(tiny_model, tmp_path / "q.onnx", SampleReader(ds, np.arange(64), "input"), RULES["minmax"])
    names = [e.name for e in tensor_errors(tiny_model, q, SampleReader(ds, np.arange(64, 96), "input"))]
    assert "input" in names, "the test needs a model whose input is quantized"
    assert names[0] == "input"
