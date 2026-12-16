# Changelog

## Unreleased

- Calibration rules (MinMax, percentile, entropy with default or 2048 bins), seeded calibration draws and a
  calibration pool disjoint from the evaluation images.
- Calibration noise floor over repeated draws and noise-aware comparison of two INT8 results.
- Configuration checks: entropy calibrator with a single threshold candidate, rules compared at different
  calibration sizes, results from a single draw, calibration and evaluation overlap.
- Per-tensor SQNR through ONNX Runtime's `qdq_loss_debug`; round-robin CPU latency and model size.
- Training-free repair (F6): a ladder that keeps the worst-quantizing activation tensors in FP32, measured over
  every calibration draw, with the smallest hybrid within a drop threshold reported and compared with the
  plain calibration rules; latency of the hybrids; readable labels and file sizes in the latency table.
- Markdown report, resumable results table keyed by the model file's SHA-256, YAML configuration, command line.
- Quickstart: on an Apple M1 Pro CPU, `int8audit run` with two models, three rules and three draws on 1,000
  evaluation images took about 4 minutes (measured on ImageNetV2 images with the same configuration shape).
