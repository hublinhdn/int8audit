"""Per-tensor quantization error, computed by ONNX Runtime's own debugging module.

All numerical work here is done by ``onnxruntime.quantization.qdq_loss_debug``; this module only runs it
on the same pre-processed graph the quantizer saw and returns the result in graph order.
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass

import onnx
from onnxruntime.quantization.qdq_loss_debug import (
    collect_activations,
    compute_activation_error,
    create_activation_matching,
    modify_model_output_intermediate_tensors,
)
from onnxruntime.quantization.shape_inference import quant_pre_process


@dataclass
class TensorError:
    """SQNR in dB of one activation tensor: `qdq_sqnr_db` is the error its own quantize/dequantize pair
    adds; `xmodel_sqnr_db` is the error it carries relative to the FP32 model, including everything
    accumulated upstream."""

    name: str
    qdq_sqnr_db: float
    xmodel_sqnr_db: float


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
        errors = compute_activation_error(create_activation_matching(qdq_acts, float_acts))
        order = [t for n in onnx.load(pre).graph.node for t in n.output]
    rank = {name: i for i, name in enumerate(order)}
    out = [TensorError(name, e["qdq_err"], e.get("xmodel_err", float("nan"))) for name, e in errors.items()]
    return sorted(out, key=lambda t: rank.get(t.name, len(rank)))
