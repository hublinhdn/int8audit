"""Static INT8 post-training quantization with ONNX Runtime, one named calibration rule at a time.

Configuration used for every rule: QDQ format, per-channel symmetric int8 weights, per-tensor asymmetric
uint8 activations, ONNX Runtime's own pre-processing (``quant_pre_process``) applied first.
"""
from __future__ import annotations

import contextlib
import importlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process


@dataclass(frozen=True)
class Rule:
    """A calibration rule: method "minmax", "percentile" or "entropy".

    `percentile` is required for "percentile". `entropy_bins` sets the Entropy calibrator's histogram bin
    count; None keeps ONNX Runtime's default.
    """

    name: str
    method: str
    percentile: float | None = None
    entropy_bins: int | None = None


RULES: dict[str, Rule] = {
    "minmax": Rule("minmax", "minmax"),
    "percentile99.9": Rule("percentile99.9", "percentile", percentile=99.9),
    "percentile99.99": Rule("percentile99.99", "percentile", percentile=99.99),
    "entropy_default": Rule("entropy_default", "entropy"),
    "entropy2048": Rule("entropy2048", "entropy", entropy_bins=2048),
}

_METHODS = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
            "entropy": CalibrationMethod.Entropy}


def input_spec(model_path) -> tuple[str, list]:
    """Name and shape of the model's single float32 input; ValueError for anything else."""
    model = onnx.load(str(model_path))
    init_names = {i.name for i in model.graph.initializer}
    inputs = [i for i in model.graph.input if i.name not in init_names]
    if len(inputs) != 1:
        raise ValueError(f"int8audit supports models with exactly one input; this model has {len(inputs)}: "
                         f"{[i.name for i in inputs]}")
    inp = inputs[0]
    if inp.type.tensor_type.elem_type != TensorProto.FLOAT:
        raise ValueError(f"input {inp.name!r} must be float32")
    shape = [d.dim_value if d.HasField("dim_value") else d.dim_param for d in inp.type.tensor_type.shape.dim]
    return inp.name, shape


def scales(model_path) -> dict[str, np.ndarray]:
    """Every initializer whose name ends with "_scale" (the quantization scales of a QDQ model)."""
    model = onnx.load(str(model_path))
    return {i.name: numpy_helper.to_array(i) for i in model.graph.initializer if i.name.endswith("_scale")}


@contextlib.contextmanager
def _entropy_bins(num_bins: int | None):
    """Give the Entropy calibrator `num_bins` histogram bins for the duration of the block.

    ``quantize_static`` does not pass a bin count to the calibrator it creates, so the module-level
    ``create_calibrator`` is wrapped while the block runs and always restored afterwards.
    """
    if num_bins is None:
        yield
        return
    ortq = importlib.import_module("onnxruntime.quantization.quantize")
    original = ortq.create_calibrator

    def create_calibrator(*args, **kwargs):
        if kwargs.get("calibrate_method") == CalibrationMethod.Entropy:
            extra = dict(kwargs.get("extra_options") or {})
            extra["num_bins"] = num_bins
            kwargs["extra_options"] = extra
        return original(*args, **kwargs)

    ortq.create_calibrator = create_calibrator
    try:
        yield
    finally:
        ortq.create_calibrator = original


def quantize(fp32_path, out_path, reader, rule: Rule, per_channel: bool = True,
             nodes_to_exclude: list[str] | None = None, keep_removable_activations: bool = False) -> Path:
    """Quantize `fp32_path` with `rule`, calibrating on `reader`; returns the path of the INT8 model.

    By default ONNX Runtime drops a ReLU or Clip that follows a quantized node and lets the clamp of the
    QDQ pair do its work. `keep_removable_activations` keeps those nodes, which repair needs: it removes
    QDQ pairs, and a ReLU that existed only as a clamp would disappear with them.
    """
    if rule.method not in _METHODS:
        raise ValueError(f"unknown calibration method {rule.method!r}; expected one of {sorted(_METHODS)}")
    if rule.method == "percentile" and rule.percentile is None:
        raise ValueError(f"rule {rule.name!r} uses percentile calibration but sets no percentile")
    input_spec(fp32_path)
    extra = {"CalibPercentile": rule.percentile} if rule.method == "percentile" else {}
    if keep_removable_activations:
        extra["QDQKeepRemovableActivations"] = True
    out_path = Path(out_path)
    with tempfile.TemporaryDirectory() as tmp:
        pre = os.path.join(tmp, "preprocessed.onnx")
        quant_pre_process(str(fp32_path), pre)
        with _entropy_bins(rule.entropy_bins if rule.method == "entropy" else None):
            reader.rewind()
            quantize_static(pre, str(out_path), reader, quant_format=QuantFormat.QDQ, per_channel=per_channel,
                            activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                            calibrate_method=_METHODS[rule.method], nodes_to_exclude=nodes_to_exclude or [],
                            extra_options=extra)
    return out_path
