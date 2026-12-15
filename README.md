# int8audit

Task-level auditing of 8-bit post-training quantization of ONNX models.

> **Status: under development.** No release yet; the interface described below is the planned one.

int8audit takes an FP32 ONNX model, a source of calibration images and an evaluation function, and answers
the deployment question: is the INT8 version of this model usable, and is the difference I see real? Every
answer is measured as task accuracy on the INT8 graph that ONNX Runtime actually runs.

## Planned functionality

| | Function | Question it answers |
|---|---|---|
| F1 | Calibration sweep (MinMax, percentile, entropy with an explicit bin count, calibration set size) | Which calibration rule keeps the accuracy? |
| F2 | Calibration noise floor over repeated calibration draws, and noise-aware comparison of two models | Is an INT8 difference larger than the noise? |
| F3 | Configuration checks for settings that silently invalidate a comparison | Is my setup comparing what I think it compares? |
| F4 | Localization: per-tensor SQNR, isolated and accumulated along the network | Where does the network break? |
| F5 | Deployment cost: model size and CPU latency, timed round robin | How much smaller and faster is it? |

## License

MIT, see `LICENSE`. Datasets used by the examples keep their own terms and are not redistributed here.
