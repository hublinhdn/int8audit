"""Calibration noise floor (repeat the calibration draw) and noise-aware comparison of two INT8 results."""
from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from .calibrate import SampleReader, batch_for, draw
from .quantize import Rule, input_spec, quantize


@dataclass
class NoiseResult:
    """Metric values of one model under one rule and calibration size, one per successful calibration draw.

    `seeds[i]` produced `values[i]`; draws that failed are in `failures` (seed -> error message).
    """

    model: str
    rule: str
    n_calib: int
    seeds: list[int]
    values: list[float]
    failures: dict[int, str] = field(default_factory=dict)

    @property
    def mean(self) -> float:
        return statistics.fmean(self.values) if self.values else math.nan

    @property
    def sd(self) -> float:
        return statistics.stdev(self.values) if len(self.values) >= 2 else math.nan

    @property
    def min(self) -> float:
        return min(self.values) if self.values else math.nan

    @property
    def max(self) -> float:
        return max(self.values) if self.values else math.nan


@dataclass
class Comparison:
    diff: float
    threshold: float
    verdict: str
    flips: bool
    paired_verdict: str | None = None
    paired_threshold: float | None = None


def measure(model_path, calib_dataset, calib_pool, evaluator, rule: Rule, n_calib: int = 256,
            seeds=(1, 2, 3, 4, 5), workdir=".") -> NoiseResult:
    """Quantize `model_path` once per seed, each time calibrating on a fresh draw of `n_calib` samples
    from `calib_pool` (indices into `calib_dataset`), and score every INT8 model with `evaluator`."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    name, shape = input_spec(model_path)
    ok_seeds, values, failures = [], [], {}
    for seed in seeds:
        out = workdir / f"{Path(model_path).stem}_{rule.name}_n{n_calib}_s{seed}.onnx"
        try:
            idx = [calib_pool[i] for i in draw(len(calib_pool), n_calib, seed)]
            quantize(model_path, out, SampleReader(calib_dataset, idx, name, batch_for(shape)), rule)
            values.append(evaluator(out))
            ok_seeds.append(seed)
        except Exception as exc:  # one failed draw must not lose the others
            failures[seed] = f"{type(exc).__name__}: {exc}"
    return NoiseResult(Path(model_path).stem, rule.name, n_calib, ok_seeds, values, failures)


def compare(a: NoiseResult, b: NoiseResult, k: float = 2.0, resolution: float = 0.0) -> Comparison:
    """Call a and b different only when their mean difference exceeds k pooled standard deviations.

    The standard deviations are those of the calibration draws only: this is a guard against reading
    calibration noise as a difference, not a significance test (evaluation-set sampling noise is not in it).
    `resolution` is a floor for the threshold, typically one evaluation sample (1 / number of samples), so
    draws that happen to give identical values do not make any difference look real.

    `flips` is True when both were measured on the same calibration draws and the per-draw difference
    changes sign, i.e. a single calibration could have reported either order.

    When both were measured on the same draws, the paired verdict applies the same rule to the per-draw
    differences: different only when the mean difference exceeds k times their standard deviation (with the
    same floor). Draw-to-draw noise shared by both models cancels, so it is sharper than the unpaired verdict.
    """
    if len(a.values) < 2 or len(b.values) < 2:
        raise ValueError("compare needs at least two calibration draws on each side to estimate the noise")
    diff = a.mean - b.mean
    threshold = max(k * math.sqrt((a.sd ** 2 + b.sd ** 2) / 2), resolution)
    verdict = _verdict(diff, threshold)
    flips, paired_verdict, paired_threshold = False, None, None
    if a.seeds == b.seeds:
        per_draw = [x - y for x, y in zip(a.values, b.values)]
        flips = any(d > 0 for d in per_draw) and any(d < 0 for d in per_draw)
        paired_threshold = max(k * statistics.stdev(per_draw), resolution)
        paired_verdict = _verdict(diff, paired_threshold)
    return Comparison(diff, threshold, verdict, flips, paired_verdict, paired_threshold)


def _verdict(diff: float, threshold: float) -> str:
    return "within noise" if abs(diff) <= threshold else ("a>b" if diff > 0 else "b>a")
