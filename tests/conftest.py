"""Shared test fixtures: a tiny ONNX classifier and data it classifies perfectly in FP32.

Nothing here downloads anything, so the whole suite runs offline in CI.
"""
import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper


def _build_tiny(path, batch_dim):
    rng = np.random.default_rng(0)
    w1 = rng.standard_normal((8, 3, 3, 3)).astype(np.float32) * 0.5
    b1 = rng.standard_normal(8).astype(np.float32) * 0.1
    w2 = rng.standard_normal((8, 1, 3, 3)).astype(np.float32) * 0.5
    b2 = rng.standard_normal(8).astype(np.float32) * 0.1
    w3 = rng.standard_normal((10, 8)).astype(np.float32)
    b3 = rng.standard_normal(10).astype(np.float32) * 0.1
    inits = [numpy_helper.from_array(a, n) for a, n in
             [(w1, "w1"), (b1, "b1"), (w2, "w2"), (b2, "b2"), (w3, "w3"), (b3, "b3")]]
    nodes = [
        helper.make_node("Conv", ["input", "w1", "b1"], ["c1"], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c1"], ["r1"]),
        helper.make_node("Conv", ["r1", "w2", "b2"], ["c2"], pads=[1, 1, 1, 1], group=8),
        helper.make_node("Relu", ["c2"], ["r2"]),
        helper.make_node("GlobalAveragePool", ["r2"], ["g"]),
        helper.make_node("Flatten", ["g"], ["f"]),
        helper.make_node("Gemm", ["f", "w3", "b3"], ["logits"], transB=1),
    ]
    graph = helper.make_graph(
        nodes, "tiny",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [batch_dim, 3, 16, 16])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [batch_dim, 10])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


@pytest.fixture
def tiny_model(tmp_path):
    return _build_tiny(tmp_path / "tiny.onnx", "N")


@pytest.fixture
def tiny_model_fixed_batch(tmp_path):
    return _build_tiny(tmp_path / "tiny_fixed.onnx", 1)


@pytest.fixture
def tiny_data(tmp_path):
    """200 samples and labels equal to the FP32 model's own predictions (FP32 top 1 is exactly 1.0)."""
    x = np.random.default_rng(1).standard_normal((200, 3, 16, 16)).astype(np.float32)
    model = _build_tiny(tmp_path / "tiny_for_labels.onnx", "N")
    sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    (logits,) = sess.run(None, {"input": x})
    return x, logits.argmax(1).astype(np.int64)
