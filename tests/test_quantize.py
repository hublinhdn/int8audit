import importlib

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from int8audit.calibrate import SampleReader
from int8audit.data import ArrayDataset
from int8audit.quantize import RULES, Rule, input_spec, quantize, scales


def _reader(tiny_data):
    x, y = tiny_data
    return SampleReader(ArrayDataset(x, y), np.arange(64), "input")


def test_minmax_produces_qdq_graph(tiny_model, tiny_data, tmp_path):
    out = quantize(tiny_model, tmp_path / "q.onnx", _reader(tiny_data), RULES["minmax"])
    ops = {n.op_type for n in onnx.load(str(out)).graph.node}
    assert "QuantizeLinear" in ops and "DequantizeLinear" in ops


def test_entropy_default_equals_minmax_scales(tiny_model, tiny_data, tmp_path):
    a = scales(quantize(tiny_model, tmp_path / "mm.onnx", _reader(tiny_data), RULES["minmax"]))
    b = scales(quantize(tiny_model, tmp_path / "ent.onnx", _reader(tiny_data), RULES["entropy_default"]))
    assert a.keys() == b.keys() and len(a) > 0
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_entropy2048_differs_from_minmax(tiny_model, tiny_data, tmp_path):
    a = scales(quantize(tiny_model, tmp_path / "mm.onnx", _reader(tiny_data), RULES["minmax"]))
    b = scales(quantize(tiny_model, tmp_path / "e2k.onnx", _reader(tiny_data), RULES["entropy2048"]))
    assert any(not np.array_equal(a[k], b[k]) for k in a)


class _FailingReader:
    def get_next(self):
        raise RuntimeError("reader failed")

    def rewind(self):
        pass


def test_calibrator_patch_is_restored_after_failure(tiny_model, tmp_path):
    ortq = importlib.import_module("onnxruntime.quantization.quantize")
    original = ortq.create_calibrator
    with pytest.raises(RuntimeError, match="reader failed"):
        quantize(tiny_model, tmp_path / "q.onnx", _FailingReader(), RULES["entropy2048"])
    assert ortq.create_calibrator is original


def test_unknown_method_raises(tiny_model, tiny_data, tmp_path):
    with pytest.raises(ValueError):
        quantize(tiny_model, tmp_path / "q.onnx", _reader(tiny_data), Rule("x", "bogus"))


def test_input_spec_rejects_two_inputs(tmp_path):
    a = helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 2])
    b = helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 2])
    c = helper.make_tensor_value_info("c", TensorProto.FLOAT, [1, 2])
    g = helper.make_graph([helper.make_node("Add", ["a", "b"], ["c"])], "two", [a, b], [c])
    path = tmp_path / "two.onnx"
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), str(path))
    with pytest.raises(ValueError):
        input_spec(path)


def test_input_spec_reads_name_and_shape(tiny_model):
    name, shape = input_spec(tiny_model)
    assert name == "input" and shape[1:] == [3, 16, 16]


@pytest.mark.parametrize("rule", ["percentile99.99", "entropy2048", "entropy_default"])
def test_histogram_rules_at_size_not_multiple_of_16(tiny_model, tiny_data, tmp_path, rule):
    x, y = tiny_data
    reader = SampleReader(ArrayDataset(x, y), np.arange(40), "input")
    out = quantize(tiny_model, tmp_path / "q.onnx", reader, RULES[rule])
    assert scales(out)
