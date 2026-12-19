# int8audit

A noise-aware toolkit for auditing 8-bit post-training quantization of ONNX models.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25404274.svg)](https://doi.org/10.5281/zenodo.25404274)

Version 1.0.0 is archived at Zenodo as [10.5281/zenodo.25404275](https://doi.org/10.5281/zenodo.25404275); the badge above
resolves to the latest version. `CITATION.cff` gives the citation.

int8audit takes an FP32 ONNX model, a source of calibration images and an evaluation metric, and answers the
deployment question: is the INT8 version of this model usable, and is the difference I see real? Every answer
is measured as task accuracy on the INT8 graph that ONNX Runtime actually runs, on the CPU.

## What it does

| | Function | Question it answers |
|---|---|---|
| F1 | Calibration sweep: MinMax, percentile, entropy with an explicit bin count, calibration set size | Which calibration rule keeps the accuracy? |
| F2 | Calibration noise floor over repeated calibration draws, and noise-aware comparison of two models | Is an INT8 difference larger than the noise? |
| F3 | Configuration checks for settings that silently invalidate a comparison | Is my setup comparing what I think it compares? |
| F4 | Per-tensor SQNR, isolated and accumulated, computed by ONNX Runtime's `qdq_loss_debug` | Where does the network break? |
| F5 | Model size and CPU latency, timed round robin | How much smaller and faster is it? |
| F6 | Training-free repair: keep the worst-quantizing activation tensors in FP32, step by step, and report the smallest hybrid within a drop threshold | INT8 failed; what does fixing it cost? |

Measuring task accuracy with a user metric (F1) and per-tensor error (F4) are offered by other tools as well;
int8audit uses ONNX Runtime's own quantizer and debugging module for them. What it adds is F2 and F3: every
INT8 result comes with its calibration noise, and comparisons are only called when they exceed it.

## Install

```bash
pip install -e .            # core: numpy, onnx, onnxruntime, pillow, pyyaml, sympy
pip install -e .[examples]  # adds torch and torchvision, only to export the example models
```

## Quickstart (CPU, a few minutes)

```bash
python scripts/fetch_data.py imagenette --root data
python scripts/export_torchvision.py --out models --models resnet18,mobilenet_v3_large
int8audit run --config configs/quickstart.yaml
```

The report is written to `runs/quickstart/report.md`, next to `results.csv` (one row per calibration draw) and
`latency.csv`.

## Usage

An audit is described by a YAML file (see `configs/quickstart.yaml`):

| Key | Meaning |
|---|---|
| `models` | list of `{name, path}` of FP32 ONNX models with one float32 input |
| `data` | `{kind: imagefolder, root, preprocess: {resize, crop, interpolation, mode}}` (mode `crop`, the default, or `squash`) or `{kind: npz, path}` with arrays `x`, `y` |
| `split` | `{pool_size, seed}`: the calibration pool, disjoint from the evaluation images |
| `eval_limit` | optional: evaluate on a seeded random subset of this size |
| `rules` | any of `minmax`, `percentile99.9`, `percentile99.99`, `entropy_default`, `entropy2048` |
| `n_calib`, `seeds` | calibration set sizes, and the seeds of the repeated calibration draws |
| `metric` | a registered metric: `top1`, `top1_imagenette`, `retrieval_map`, or your own |
| `out` | output folder; `latency` sets `threads`, `rounds`, `iters`, `warmup` |
| `repair` | optional, for `repair`: `{threshold, steps, rank_by, locate_images, seed, fold_weights}`; `threshold` is the largest acceptable mean drop from FP32; `steps` (default `[1, 2, 4, 8, 16, 32, 64, 128, all]`) are numbers of tensors kept in FP32; `rank_by` is `qdq` (lowest isolated SQNR first, the default), `xmodel`, `order` or `random`; `fold_weights` (default `true`) stores the weights of the nodes a hybrid runs in FP32 in FP32 |

Commands: `check` (configuration findings only, also written to `findings.csv`; exits 1 on an error), `sweep`
(every rule and size, first seed), `noise` (every seed), `locate` (per-tensor SQNR), `repair` (the F6 ladder on
the first rule and size, every seed), `bench` (latency of FP32, INT8 and any repair hybrids already built),
`report`, and `run` (check, noise, bench, report).

Repair works on activation tensors, the unit `locate` measures: a tensor is kept in FP32 by removing its
quantize/dequantize pair. A node that loses its pair can no longer run as an integer kernel; ONNX Runtime then
runs it in FP32 on a weight dequantized at every run, which also denies it the fast FP32 convolution path, so a
hybrid can be slower than FP32. With `fold_weights` (the default) those weights, and only those, are stored in
FP32 instead: the numbers do not change, the file grows by their FP32 size, and the latency of such nodes is
that of FP32. Weights of nodes that still run as integer kernels stay INT8.
`locate` measures a tensor whose only reader is a ReLU (or one Clip with constant bounds) as that operation
sees it: ONNX Runtime quantizes such a tensor on the ReLU's [0, max] grid, so its negative values become 0,
which the ReLU would do anyway. Measured before the ReLU this looks like the worst tensor of the model; the
`measured_after` column says which tensors were measured this way. A tensor reproduced exactly has infinite
SQNR. It does not use ONNX Runtime's `nodes_to_exclude`, because a
tensor shared by several nodes stays quantized when only one of them is excluded. The ladder starts from an INT8
model quantized with ReLU and Clip nodes kept (ONNX Runtime otherwise folds them into the quantization clamp,
which repair would then remove).
Measurements already in `results.csv` for the same model file are skipped; `--overwrite` starts afresh.

## Extending

```python
import numpy as np
from int8audit.evaluate import register_metric

@register_metric("top5")
def top5(outputs: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean([y in np.argsort(-o)[:5] for o, y in zip(outputs, labels)]))
```

## License

MIT, see `LICENSE`. Datasets used by the examples keep their own terms and are not redistributed here.
