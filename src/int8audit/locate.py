"""Per-tensor quantization error, computed with ONNX Runtime's own debugging module.

The activations are collected and matched by ``onnxruntime.quantization.qdq_loss_debug``, on the same
pre-processed graph the quantizer saw, and the result is returned in graph order. Two corrections are made
before the error is computed, both about what the next operation does to the tensor:

* A tensor that feeds only a ReLU (or only one Clip with constant bounds) is measured as that operation sees
  it, after the ReLU. ONNX Runtime quantizes such a tensor on the grid of the ReLU output, [0, max], so its
  negative values all become 0; the ReLU would zero them anyway, so that is not an error, yet measured before
  the ReLU it looks like the worst tensor of the model. The ReLU's output, when ONNX Runtime has dropped the
  ReLU and the producer writes that name directly, is measured the same way.
* A tensor reproduced exactly has infinite SQNR. ONNX Runtime clamps both norms to machine epsilon, which
  gives 0 dB, the worst possible score, to a tensor that is zero before and after quantization.
"""
from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass

import numpy as np
import onnx
from onnx import numpy_helper
from onnxruntime.quantization.qdq_loss_debug import (
    collect_activations,
    compute_activation_error,
    compute_signal_to_quantization_noice_ratio,
    create_activation_matching,
    modify_model_output_intermediate_tensors,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

# Bumped whenever the measurement changes what it reports, so that a ranking measured before is not reused.
# 2: tensors are measured as their ReLU or Clip sees them, and an exact reproduction is infinite SQNR.
MEASURE_VERSION = 2


@dataclass
class TensorError:
    """SQNR in dB of one activation tensor: `qdq_sqnr_db` is the error its own quantize/dequantize pair
    adds; `xmodel_sqnr_db` is the error it carries relative to the FP32 model, including everything
    accumulated upstream. `measured_after` names the operation (ReLU or Clip) the tensor was passed through
    before measuring, because that operation is its only reader; empty when it was measured as it is."""

    name: str
    qdq_sqnr_db: float
    xmodel_sqnr_db: float
    measured_after: str = ""


def sqnr(x, y) -> float:
    """ONNX Runtime's SQNR, except that an exact reproduction is infinite rather than 0 dB."""
    left = np.concatenate([np.asarray(a).ravel() for a in x])
    right = np.concatenate([np.asarray(a).ravel() for a in y])
    if left.shape == right.shape and not np.any(left != right):
        return math.inf
    return compute_signal_to_quantization_noice_ratio(x, y)


def _clamp(node, inits):
    """(label, function) for a ReLU, or a Clip whose bounds are constants; None for anything else."""
    if node.op_type == "Relu":
        return "Relu", lambda a: np.maximum(a, 0)
    if node.op_type != "Clip":
        return None
    attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
    bounds = [attrs.get("min", -math.inf), attrs.get("max", math.inf)]
    for i in (1, 2):
        if len(node.input) > i and node.input[i]:
            if node.input[i] not in inits:
                return None
            bounds[i - 1] = float(numpy_helper.to_array(inits[node.input[i]]))
    lo, hi = bounds
    return f"Clip({lo:g},{hi:g})", lambda a: np.clip(a, lo, hi)


def _clamps(graph) -> dict:
    """Tensor name -> (label, function, is_reader) for tensors measured through a ReLU or Clip: `is_reader` is
    True for a tensor whose only reader is that operation, False for the operation's own output."""
    inits = {i.name: i for i in graph.initializer}
    readers = {}
    for n in graph.node:
        for name in n.input:
            readers.setdefault(name, []).append(n)
    out = {}
    for n in graph.node:
        c = _clamp(n, inits)
        if c is not None:
            out[n.output[0]] = (*c, False)
    for name, nodes in readers.items():
        found = [_clamp(n, inits) if n.input[0] == name else None for n in nodes]
        if None not in found and len({f[0] for f in found}) == 1:
            out[name] = (*found[0], True)
    return out


def tensor_errors(fp32_path, int8_path, reader) -> list[TensorError]:
    with tempfile.TemporaryDirectory() as tmp:
        pre = os.path.join(tmp, "fp32_pre.onnx")
        quant_pre_process(str(fp32_path), pre)
        aug_float = os.path.join(tmp, "fp32_aug.onnx")
        aug_qdq = os.path.join(tmp, "qdq_aug.onnx")
        modify_model_output_intermediate_tensors(pre, aug_float)
        modify_model_output_intermediate_tensors(str(int8_path), aug_qdq)
        reader.rewind()
        float_acts = collect_activations(aug_float, reader)
        reader.rewind()
        qdq_acts = collect_activations(aug_qdq, reader)
        matching = create_activation_matching(qdq_acts, float_acts)
        graph = onnx.load(pre).graph
        clamps = _clamps(graph)
        order = [i.name for i in graph.input] + [t for n in graph.node for t in n.output]
    after = {}
    for name, match in matching.items():
        if name in clamps:
            label, fn, is_reader = clamps[name]
            for key in ("pre_qdq", "post_qdq", "float"):
                if match.get(key):
                    match[key] = [fn(a) for a in match[key]]
            if is_reader:
                after[name] = label
    errors = compute_activation_error(matching, err_func=sqnr)
    rank = {name: i for i, name in enumerate(order)}
    out = [TensorError(name, e["qdq_err"], e.get("xmodel_err", float("nan")), after.get(name, ""))
           for name, e in errors.items()]
    return sorted(out, key=lambda t: rank.get(t.name, len(rank)))
