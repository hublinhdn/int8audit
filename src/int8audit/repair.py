"""Training-free repair: keep the activation tensors that quantize worst in floating point.

The unit is the activation tensor, the same unit the localization step (F4) measures. A tensor is kept in
FP32 by removing its QuantizeLinear/DequantizeLinear pair from the QDQ model; weights stay INT8. Excluding
nodes through ONNX Runtime's ``nodes_to_exclude`` is not used: a tensor shared with neighbouring nodes stays
quantized when only one of its nodes is excluded.
"""
from __future__ import annotations

import math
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
