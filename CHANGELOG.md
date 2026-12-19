# Changelog

## Unreleased

- README and CITATION.cff give the Zenodo DOIs of the 1.0.0 release (10.5281/zenodo.25404275) and of all
  versions (10.5281/zenodo.25404274); the README no longer calls the package a pre-release.
- REPRODUCE.md points to the Zenodo record of the six EmbedKD ONNX models of E2 and E4c (10.5281/zenodo.25404718).

## 1.0.0 (2026-12-19)

Verified before tagging:

- `expected/` holds the recorded results of eight examples (quickstart, E1, E2, E4, E4 with a random ranking,
  E4b, E4c, E5), recorded from tag `expected-src-4` (commit e294eb4, whose `src/` tree is the one released here)
  on an Intel Core i7-13700F with ONNX Runtime 1.26.0; `verify.sh` passed on every example.
- Against the previous recording (tag `expected-1`), every accuracy and SQNR value is unchanged. Three things
  differ, all from changes listed below: `locate` files list the graph input first; the random ranking of E4 is
  drawn over that order, so the same seed picks other tensors and the random control's numbers change; every
  example now has a `findings.csv`.
- On an Apple M1 Pro the quickstart, E1 and E4b pass with `--tol 0.005 --tol-db 1.5` (measured at tag
  `expected-src-2`; REPRODUCE.md gives the differences).
- 157 tests and the linter pass.

- Comparisons of two results measured on the same calibration draws also give a paired verdict (the noise rule
  applied to the per-draw differences), in two new report columns.
- The repair table marks a step as borderline when the threshold lies within two standard deviations of its
  drop; the report text now says that kept nodes store their weights in FP32 with `fold_weights`.
- `locate` lists the graph inputs first, before the node outputs, so its order is the graph order.

- E5: a configuration with deliberate traps (`configs/e5_config_traps.yaml`), in `verify.sh all`; nothing is
  measured, `int8audit check` is expected to exit 1. `check` writes its findings to `findings.csv`, which
  `verify.sh` compares exactly, and flags a single seed (`SINGLE_DRAW`) from the configuration.

- `scripts/expected.py compare`: with `--tol-db`, the repair ranking accepts two tensors trading places when their
  expected SQNRs are at most twice the tolerance apart (measured on ARM); random and graph-order rankings still
  match exactly. REPRODUCE.md and KNOWN_ISSUES.md give the differences measured on an Apple M1 Pro.

- E4c: F6 repair on the E2 retrieval teacher (EmbedKD ResNet-50, CUB-200-2011), `configs/e4c_repair_retrieval.yaml`, in `verify.sh all`.

- Calibration rules (MinMax, percentile, entropy with default or 2048 bins), seeded calibration draws and a
  calibration pool disjoint from the evaluation images.
- Calibration noise floor over repeated draws and noise-aware comparison of two INT8 results.
- Configuration checks: entropy calibrator with a single threshold candidate, rules compared at different
  calibration sizes, results from a single draw, calibration and evaluation overlap.
- Per-tensor SQNR through ONNX Runtime's `qdq_loss_debug`; round-robin CPU latency and model size.
- Training-free repair (F6): a ladder that keeps the worst-quantizing activation tensors in FP32, measured over
  every calibration draw, with the smallest hybrid within a drop threshold reported and compared with the
  plain calibration rules; latency of the hybrids; readable labels and file sizes in the latency table.
- Per-tensor SQNR measures a tensor read only by a ReLU or Clip after that operation, and an exact
  reproduction as infinite SQNR; before, a Conv output that is negative everywhere scored 0 dB, the worst of
  the model, though the ReLU after it zeroes it either way (`measured_after` column; rankings are measured
  again).
- Repair hybrids store the weights of the nodes they run in FP32 in FP32 (`fold_weights`, default on); before,
  ONNX Runtime dequantized those weights at every run and lost its fast FP32 path, so hybrids ran slower than
  FP32.
- `verify.sh` and `scripts/expected.py`: re-run the published examples and compare them file by file with
  `expected/` (accuracy, per-tensor SQNR, repair rankings; latency is printed, not compared); `--out` writes a
  command's output to another folder.
- Markdown report, resumable results table keyed by the model file's SHA-256, YAML configuration, command line.
- Quickstart: on an Apple M1 Pro CPU, `int8audit run` with two models, three rules and three draws on 1,000
  evaluation images took about 4 minutes (measured on ImageNetV2 images with the same configuration shape).
