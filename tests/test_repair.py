import numpy as np
import onnx
import onnxruntime as ort
import pytest

from int8audit.calibrate import SampleReader
from int8audit.data import ArrayDataset
from int8audit.locate import TensorError
from int8audit.quantize import RULES, quantize
from int8audit.repair import choose, keep_fp32, ladder, quantized_activations, rank_tensors


def _run(path, x):
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return sess.run(None, {"input": x})[0]


@pytest.fixture
def tiny_int8(tiny_model, tiny_data, tmp_path):
    x, y = tiny_data
    return quantize(tiny_model, tmp_path / "q.onnx", SampleReader(ArrayDataset(x, y), np.arange(64), "input"),
                    RULES["minmax"], keep_removable_activations=True)


def _q_inputs(path):
    return {n.input[0] for n in onnx.load(str(path)).graph.node if n.op_type == "QuantizeLinear"}


def test_quantized_activations_excludes_weights(tiny_int8):
    acts = quantized_activations(tiny_int8)
    assert "input" in acts
    inits = {i.name for i in onnx.load(str(tiny_int8)).graph.initializer}
    assert not set(acts) & inits


def test_keep_fp32_removes_only_the_named_activation(tiny_int8, tmp_path):
    acts = quantized_activations(tiny_int8)
    target = acts[1]
    out = tmp_path / "h.onnx"
    assert keep_fp32(tiny_int8, [target], out) == 1
    left = _q_inputs(out)
    assert target not in left
    assert left == set(_q_inputs(tiny_int8)) - {target}
    onnx.checker.check_model(onnx.load(str(out)))


def test_default_quantization_folds_relu_into_qdq(tiny_model, tiny_data, tmp_path):
    """Why repair quantizes with keep_removable_activations: by default the ReLU exists only as the clamp of a
    QDQ pair, so removing that pair would remove the ReLU too."""
    x, y = tiny_data
    reader = SampleReader(ArrayDataset(x, y), np.arange(64), "input")
    folded = quantize(tiny_model, tmp_path / "a.onnx", reader, RULES["minmax"])
    kept = quantize(tiny_model, tmp_path / "b.onnx", reader, RULES["minmax"], keep_removable_activations=True)
    relus = lambda p: sum(n.op_type == "Relu" for n in onnx.load(str(p)).graph.node)  # noqa: E731
    assert relus(folded) == 0
    assert relus(kept) == 2


def test_keep_all_activations_matches_fp32_closer(tiny_model, tiny_int8, tiny_data, tmp_path):
    x, _ = tiny_data
    ref = _run(tiny_model, x[100:140])
    out = tmp_path / "all.onnx"
    n = keep_fp32(tiny_int8, quantized_activations(tiny_int8), out)
    assert n == len(quantized_activations(tiny_int8))
    err_int8 = np.abs(_run(tiny_int8, x[100:140]) - ref).mean()
    err_hybrid = np.abs(_run(out, x[100:140]) - ref).mean()
    assert err_hybrid < err_int8
    assert err_hybrid < 0.05 * np.abs(ref).mean()


def test_keep_fp32_drops_scales_nothing_uses(tiny_int8, tmp_path):
    out = tmp_path / "h.onnx"
    keep_fp32(tiny_int8, quantized_activations(tiny_int8), out)
    g = onnx.load(str(out)).graph
    used = {x for n in g.node for x in n.input}
    assert {i.name for i in g.initializer} <= used


def test_keep_fp32_ignores_unknown_and_weight_names(tiny_int8, tmp_path):
    out = tmp_path / "h.onnx"
    assert keep_fp32(tiny_int8, ["no_such_tensor", "w1"], out) == 0
    assert _q_inputs(out) == _q_inputs(tiny_int8)


def test_keep_fp32_rewires_graph_output(tmp_path):
    from onnx import TensorProto, helper
    nodes = [helper.make_node("Relu", ["x"], ["r"]),
             helper.make_node("QuantizeLinear", ["r", "s", "z"], ["r_q"]),
             helper.make_node("DequantizeLinear", ["r_q", "s", "z"], ["r_dq"]),
             helper.make_node("Relu", ["r_dq"], ["y1"]),
             helper.make_node("Identity", ["r_dq"], ["y2"])]
    inits = [helper.make_tensor("s", TensorProto.FLOAT, [], [0.1]),
             helper.make_tensor("z", TensorProto.UINT8, [], [0])]
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
                              [helper.make_tensor_value_info("y1", TensorProto.FLOAT, [2]),
                               helper.make_tensor_value_info("r_dq", TensorProto.FLOAT, [2])], inits)
    src = tmp_path / "g.onnx"
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(src))
    out = tmp_path / "h.onnx"
    assert keep_fp32(src, ["r"], out) == 1
    m = onnx.load(str(out))
    onnx.checker.check_model(m)
    assert not [n for n in m.graph.node if n.op_type in ("QuantizeLinear", "DequantizeLinear")]
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    y1, y2 = sess.run(None, {"x": np.array([-1.0, 0.333], np.float32)})
    np.testing.assert_allclose(y2, [0.0, 0.333], rtol=1e-6)


ERRS = [TensorError("a", 30.0, 20.0), TensorError("b", 5.0, 25.0), TensorError("c", 15.0, 10.0)]


def test_rank_tensors_orders():
    assert rank_tensors(ERRS, "qdq") == ["b", "c", "a"]
    assert rank_tensors(ERRS, "xmodel") == ["c", "a", "b"]
    assert rank_tensors(ERRS, "order") == ["a", "b", "c"]
    r = rank_tensors(ERRS, "random", seed=0)
    assert sorted(r) == ["a", "b", "c"] and r == rank_tensors(ERRS, "random", seed=0)


def test_rank_tensors_rejects_unknown_order():
    with pytest.raises(ValueError, match="rank_by"):
        rank_tensors(ERRS, "best")


def test_rank_tensors_nan_sqnr_goes_last():
    errs = [TensorError("a", float("nan"), 1.0), TensorError("b", 3.0, 1.0)]
    assert rank_tensors(errs, "qdq") == ["b", "a"]


def test_ladder_clips_dedupes_and_expands_all():
    assert ladder(10, [1, 2, 4, 8, 16, "all"]) == [1, 2, 4, 8, 10]
    assert ladder(3, [2, 2, 1]) == [2, 1]
    assert ladder(0, [1, "all"]) == []


def test_ladder_rejects_bad_steps():
    with pytest.raises(ValueError, match="positive"):
        ladder(10, [0, 1])
    with pytest.raises(ValueError, match="step"):
        ladder(10, ["most"])


def test_choose_smallest_within_threshold():
    assert choose(0.70, {1: 0.40, 4: 0.695, 8: 0.699}, threshold=0.01) == 4
    assert choose(0.70, {1: 0.40, 4: 0.60}, threshold=0.01) is None
    assert choose(0.70, {8: 0.699, 2: 0.692}, threshold=0.01) == 2
    assert choose(0.70, {2: float("nan"), 4: 0.695}, threshold=0.01) == 4


def test_keep_fp32_accepts_the_name_of_a_quantized_graph_output(tiny_int8, tmp_path):
    # ONNX Runtime renames the producer of a quantized graph output to <name>_QuantizeLinear_Input;
    # locate reports the tensor under the graph output's own name
    assert "logits" not in quantized_activations(tiny_int8)
    out = tmp_path / "h.onnx"
    assert keep_fp32(tiny_int8, ["logits"], out) == 1
    assert not [n for n in onnx.load(str(out)).graph.node if n.op_type == "QuantizeLinear"
                and n.input[0].startswith("logits")]


def _weight_dq_readers(path):
    """Compute nodes whose weight or bias is a DequantizeLinear of an initializer."""
    g = onnx.load(str(path)).graph
    inits = {i.name for i in g.initializer}
    dq = {n.output[0] for n in g.node if n.op_type == "DequantizeLinear" and n.input[0] in inits}
    return [n.name for n in g.node if n.op_type in ("Conv", "Gemm", "MatMul") and set(n.input[1:]) & dq]


def test_fold_turns_every_weight_of_an_all_fp32_hybrid_into_fp32(tiny_int8, tiny_data, tmp_path):
    """With every activation kept in FP32, ONNX Runtime can fuse nothing into an integer kernel, so each weight
    would be dequantized on every run and its Conv denied the fast FP32 path; folding stores it in FP32."""
    from int8audit.repair import fold_unfused_weights
    x, _ = tiny_data
    hybrid = tmp_path / "h.onnx"
    keep_fp32(tiny_int8, quantized_activations(tiny_int8), hybrid)
    assert _weight_dq_readers(hybrid)
    out = tmp_path / "f.onnx"
    n = fold_unfused_weights(hybrid, out)
    assert n == 6  # weight and bias of three compute nodes
    assert _weight_dq_readers(out) == []
    onnx.checker.check_model(onnx.load(str(out)))
    np.testing.assert_allclose(_run(out, x[:40]), _run(hybrid, x[:40]), rtol=1e-5, atol=1e-5)


def test_fold_leaves_the_integer_kernels_alone(tiny_int8, tmp_path):
    """A node ONNX Runtime still fuses into an integer kernel keeps its INT8 weight: nothing to fold."""
    from int8audit.repair import fold_unfused_weights
    out = tmp_path / "f.onnx"
    assert fold_unfused_weights(tiny_int8, out) == 0
    assert _weight_dq_readers(out) == _weight_dq_readers(tiny_int8)


def test_fold_of_a_partial_hybrid_folds_only_the_nodes_that_lost_their_qdq(tiny_int8, tiny_data, tmp_path):
    from int8audit.repair import fold_unfused_weights
    x, _ = tiny_data
    acts = quantized_activations(tiny_int8)
    hybrid = tmp_path / "h.onnx"
    keep_fp32(tiny_int8, [acts[0]], hybrid)  # the graph input: the first Conv loses its integer kernel
    out = tmp_path / "f.onnx"
    n = fold_unfused_weights(hybrid, out)
    assert 0 < n < 6
    assert len(_weight_dq_readers(out)) == len(_weight_dq_readers(hybrid)) - 1
    np.testing.assert_allclose(_run(out, x[:40]), _run(hybrid, x[:40]), rtol=1e-5, atol=1e-5)
