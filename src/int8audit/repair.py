"""Training-free repair: keep the activation tensors that quantize worst in floating point.

The unit is the activation tensor, the same unit the localization step (F4) measures. A tensor is kept in
FP32 by removing its QuantizeLinear/DequantizeLinear pair from the QDQ model; weights stay INT8. Excluding
nodes through ONNX Runtime's ``nodes_to_exclude`` is not used: a tensor shared with neighbouring nodes stays
quantized when only one of its nodes is excluded.
"""
from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path

import numpy as np
import onnx

RANK_BY = ("qdq", "xmodel", "random", "order")
_OUTPUT_SUFFIX = "_QuantizeLinear_Input"  # ONNX Runtime renames the producer of a quantized graph output to this


def quantized_name(name: str, quantized) -> str | None:
    """The QuantizeLinear input that carries tensor `name`, or None. A quantized graph output `X` is read by
    its QuantizeLinear as `X_QuantizeLinear_Input`, while the localization step reports it as `X`."""
    if name in quantized:
        return name
    alt = name + _OUTPUT_SUFFIX
    return alt if alt in quantized else None


def quantized_activations(int8_path) -> list[str]:
    """Activation tensors (not initializers) that have a QuantizeLinear node, in graph order."""
    graph = onnx.load(str(int8_path)).graph
    inits = {i.name for i in graph.initializer}
    seen, out = set(), []
    for n in graph.node:
        if n.op_type == "QuantizeLinear" and n.input[0] not in inits and n.input[0] not in seen:
            seen.add(n.input[0])
            out.append(n.input[0])
    return out


def keep_fp32(int8_path, tensors, out_path) -> int:
    """Write a copy of `int8_path` in which every activation tensor in `tensors` stays FP32.

    Each QuantizeLinear reading such a tensor, and every DequantizeLinear reading its output, is removed;
    nodes and graph outputs that read a removed DequantizeLinear output read the original tensor instead.
    Names that are not quantized activations are ignored. Returns how many tensors were kept in FP32.
    """
    model = onnx.load(str(int8_path))
    graph = model.graph
    quantized = set(quantized_activations(int8_path))
    wanted = {q for q in (quantized_name(t, quantized) for t in tensors) if q is not None}
    nodes = list(graph.node)
    q_out = {n.output[0]: n.input[0] for n in nodes if n.op_type == "QuantizeLinear" and n.input[0] in wanted}
    rename, dropped = {}, set()
    for i, n in enumerate(nodes):
        if n.op_type == "QuantizeLinear" and n.output[0] in q_out:
            dropped.add(i)
        elif n.op_type == "DequantizeLinear" and n.input[0] in q_out:
            dropped.add(i)
            rename[n.output[0]] = q_out[n.input[0]]
    kept = [n for i, n in enumerate(nodes) if i not in dropped]
    for n in kept:
        for j, name in enumerate(n.input):
            if name in rename:
                n.input[j] = rename[name]
    out_names = {o.name for o in graph.output}
    # a graph output that was a DequantizeLinear output keeps its name: forward the FP32 tensor to it
    extra = []
    for old, new in rename.items():
        if old in out_names:
            extra.append(onnx.helper.make_node("Identity", [new], [old], name=f"int8audit_keep_{old}"))
    del graph.node[:]
    graph.node.extend(kept + extra)
    used = {x for n in graph.node for x in n.input}
    unused = [i for i in graph.initializer if i.name not in used]
    for init in unused:  # the scales and zero points of the removed pairs
        graph.initializer.remove(init)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))
    return len(set(q_out.values()))


def _sort_key(value: float) -> float:
    return math.inf if value != value else value


def rank_tensors(errors, by: str = "qdq", seed: int = 0) -> list[str]:
    """Order tensor names for the repair ladder, the first to keep in FP32 first.

    "qdq": lowest isolated SQNR first; "xmodel": lowest accumulated SQNR first; "order": graph order;
    "random": a seeded shuffle, a baseline for judging whether the SQNR order helps. NaN SQNR goes last.
    """
    if by not in RANK_BY:
        raise ValueError(f"rank_by must be one of {list(RANK_BY)}, got {by!r}")
    names = [e.name for e in errors]
    if by == "order":
        return names
    if by == "random":
        return [names[i] for i in np.random.default_rng(seed).permutation(len(names))]
    attr = "qdq_sqnr_db" if by == "qdq" else "xmodel_sqnr_db"
    return [e.name for e in sorted(errors, key=lambda e: _sort_key(getattr(e, attr)))]


def ladder(n_total: int, steps) -> list[int]:
    """Numbers of tensors to keep in FP32, from configured `steps` (positive integers or "all").

    Steps larger than `n_total` are clipped to it; repeats are dropped; the configured order is kept.
    """
    out = []
    for s in steps:
        if s == "all":
            k = n_total
        elif isinstance(s, int) and not isinstance(s, bool):
            if s <= 0:
                raise ValueError(f"repair steps must be positive integers or 'all', got {s}")
            k = min(s, n_total)
        else:
            raise ValueError(f"repair step must be a positive integer or 'all', got {s!r}")
        if k > 0 and k not in out:
            out.append(k)
    return out


def choose(fp32_value: float, means: dict, threshold: float):
    """Smallest step whose mean metric is within `threshold` of FP32 (higher is better); None if none is."""
    ok = [k for k, v in means.items() if v == v and fp32_value - v <= threshold]
    return min(ok) if ok else None


_COMPUTE = ("Conv", "FusedConv", "Gemm", "MatMul")


def _unfused_weights(path) -> set[str]:
    """Dequantized weight and bias tensors that ONNX Runtime feeds to a floating-point compute node, read from
    the graph it optimizes (extended level, where it fuses QDQ patterns into integer kernels). Tensor names
    survive that optimization; node names may not exist at all."""
    import onnxruntime as ort

    with tempfile.TemporaryDirectory() as tmp:
        opt = os.path.join(tmp, "optimized.onnx")
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        so.optimized_model_filepath = opt
        ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        graph = onnx.load(opt).graph
    dq_out = {n.output[0] for n in graph.node if n.op_type == "DequantizeLinear"}
    return {i for n in graph.node if n.op_type in _COMPUTE for i in n.input[1:3] if i in dq_out}


def _dequantize(q, scale, zero_point, axis) -> np.ndarray:
    """DequantizeLinear as ONNX Runtime computes it: (q - zero_point) * scale in float32."""
    if scale.ndim == 1 and q.ndim > 1:
        shape = [1] * q.ndim
        shape[axis] = -1
        scale = scale.reshape(shape)
        zero_point = zero_point.reshape(shape) if zero_point.ndim else zero_point
    return (q.astype(np.int64) - zero_point.astype(np.int64)).astype(np.float32) * scale.astype(np.float32)


def fold_unfused_weights(path, out_path) -> int:
    """Write a copy of `path` in which the weights of the nodes ONNX Runtime no longer fuses into integer
    kernels are stored in FP32. Returns how many weight and bias tensors were folded.

    Once a node's activations are kept in FP32 it runs as a floating-point operation on a weight that is
    dequantized again on every run; the weight is then not a constant, so ONNX Runtime also gives up its
    fastest FP32 path for that node. Storing the dequantized weight makes the node an ordinary FP32 node: the
    numbers are those the DequantizeLinear produced, and the file grows by the FP32 size of those weights.
    Nodes that ONNX Runtime still fuses keep their INT8 weights.
    """
    from onnx import numpy_helper

    unfused = _unfused_weights(path)
    model = onnx.load(str(path))
    graph = model.graph
    inits = {i.name: i for i in graph.initializer}
    producer = {o: n for n in graph.node for o in n.output}
    readers = {}
    for n in graph.node:
        for name in n.input:
            readers[name] = readers.get(name, 0) + 1
    dropped, added, folded = set(), [], 0
    for n in graph.node:
        if n.op_type not in _COMPUTE:
            continue
        for j in (1, 2):
            if j >= len(n.input) or n.input[j] not in unfused:
                continue
            dq = producer.get(n.input[j])
            if dq is None or dq.op_type != "DequantizeLinear" or dq.input[0] not in inits:
                continue
            arr = lambda k: numpy_helper.to_array(inits[dq.input[k]])  # noqa: E731
            zero_point = arr(2) if len(dq.input) > 2 and dq.input[2] else np.zeros((), np.int64)
            axis = next((a.i for a in dq.attribute if a.name == "axis"), 1)
            value = _dequantize(arr(0), arr(1), zero_point, axis)
            name = f"{n.input[j]}_fp32"
            added.append(numpy_helper.from_array(value, name))
            readers[n.input[j]] -= 1
            if readers[n.input[j]] == 0:
                dropped.add(id(dq))
            n.input[j] = name
            folded += 1
    kept = [n for n in graph.node if id(n) not in dropped]
    del graph.node[:]
    graph.node.extend(kept)
    graph.initializer.extend(added)
    used = {x for n in graph.node for x in n.input}
    for init in [i for i in graph.initializer if i.name not in used]:
        graph.initializer.remove(init)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))
    return folded
