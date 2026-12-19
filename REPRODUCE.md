# Reproducing the published results

Every published accuracy, per-tensor SQNR and repair ranking is stored in `expected/`, one folder per example,
and `verify.sh` re-runs an example from scratch and compares it with that folder file by file.
`expected/MANIFEST.json` records, for each example, the commit and tag of the code that produced it, the
machine, the library versions and the SHA-256 of every file.

Latency is not part of `expected/`: it depends on the machine and on its load. `verify.sh --latency` times the
models and prints the table, without comparing it.

## Levels

| Level | Command | What it checks | Needs |
|---|---|---|---|
| Unit tests | `pytest -q` | the package, offline, on a tiny generated model | nothing |
| Quickstart | `bash verify.sh` | calibration, noise and evaluation end to end, 2 models | Imagenette (99 MB) |
| One example | `bash verify.sh e4b` | one published example | its data and models |
| Everything | `bash verify.sh all` | quickstart, E1, E2, E4, E4 random order, E4b, E4c, E5 | all data and models; many hours |

`verify.sh` ends with `verify.sh: PASS` or `verify.sh: FAIL (...)`, and exits with 0 or 1. For each example it
prints the largest difference it saw, so a mismatch shows its size.

## Data and models

```bash
pip install -e .[examples]                          # torch and torchvision, only to export the models
python scripts/fetch_data.py imagenette --root data  # quickstart
python scripts/fetch_data.py imagenetv2 --root data  # E1, E3, E4, E4b
python scripts/export_torchvision.py --out models --models resnet18,mobilenet_v3_large,efficientnet_b0
python scripts/prepare_cub200.py --cub data/CUB_200_2011 --out data/cub200_test   # E2, E4c, CUB-200-2011 by hand
EMBEDKD=/path/to/embedkd OUT=models/embedkd_d1 bash scripts/export_embedkd.sh     # E2, E4c, EmbedKD checkpoints
```

The six EmbedKD models of E2 and E4c can also be downloaded as ONNX files from Zenodo,
[10.5281/zenodo.25404718](https://doi.org/10.5281/zenodo.25404718): put the six `.onnx` files in
`models/embedkd_d1/` and check them with the `SHA256SUMS` file of that record. These are the files the recorded
results were measured on, so no export is needed.

Every row of a result carries the SHA-256 of the ONNX model it was measured on. If an exported model differs
from the reference export (another torch version, for instance), `verify.sh` says so by name: the values of
that model are then not comparable, and the difference lies in the export, not in int8audit.

## Determinism

int8audit seeds every calibration draw and the evaluation subset, so a rerun quantizes the same images and
evaluates the same images.
Every model runs on ONNX Runtime's CPU execution provider, including the embedding extraction of the
retrieval examples, so GPU math modes such as TF32 do not enter the results; `tests/test_cpu_only.py` keeps it so.
The model files themselves are pinned by their SHA-256 in `results.csv`.

1. Same machine, same library versions: the rerun is expected to be identical in every stored digit, and
   `verify.sh` requires exactly that by default.
2. Another x86-64 machine: INT8 kernels depend on the instruction set (AVX2, AVX-VNNI, AVX-512 VNNI), so small
   differences are possible. Not measured: no second x86-64 machine was checked. The Apple M1 Pro
   difference in item 3 is the only cross-machine difference measured so far.
3. ARM, including Apple Silicon: ONNX Runtime uses other INT8 kernels. Measured on an Apple M1 Pro
   (macOS, Python 3.13, the same library versions as `requirements.lock`, the same model files and images)
   against the x86 reference, for `quickstart`, `e1` and `e4b`: FP32 results identical; INT8 accuracy up to
   0.00475 apart on a single calibration draw. Averaged over the draws of a cell, the difference was at most
   0.00185 in `e1`, well inside the spread between its draws (median standard deviation 0.008), and at most
   0.00213 in `e4b`, as large as the spread between draws of its percentile ladders; per-tensor SQNR of the
   repair ranking up to 1.0 dB apart
   (median 0.01 to 0.03 dB), which reorders tensors with nearly equal SQNR. The tensors kept in FP32 were the
   same at every repair step up to 64; at 128, 127 of 128. To check on such a machine:

   ```bash
   bash verify.sh --tol 0.005 --tol-db 1.5 quickstart e1 e4b
   ```

   With `--tol-db`, two tensors of the repair ranking may trade places only if their expected SQNRs are at
   most twice that tolerance apart; a ranking by graph order or at random must still match exactly. One ARM
   machine was measured; treat these tolerances as observed, not as bounds.

## Recording expected results (maintainers)

```bash
git tag <tag> && bash verify.sh --record all
```

`--record` refuses to run with uncommitted changes under `src/`, `configs/` or `scripts/`, runs each example
into `runs/expected_src/<name>`, and rewrites `expected/<name>` and its entry in `expected/MANIFEST.json`.
Examples not named keep their entry. Commit `expected/` afterwards.
