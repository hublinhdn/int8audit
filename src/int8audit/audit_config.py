"""Checks of the quantization setup itself: settings that silently make a comparison mean something else."""
from __future__ import annotations

import inspect
from dataclasses import dataclass

from onnxruntime.quantization.calibrate import EntropyCalibrater

from .noise import NoiseResult
from .quantize import Rule


@dataclass
class Finding:
    code: str
    severity: str  # "info" | "warning" | "error"
    message: str


def _entropy_defaults() -> tuple[int, int]:
    """The installed ONNX Runtime's default (num_bins, num_quantized_bins) for the Entropy calibrator."""
    params = inspect.signature(EntropyCalibrater.__init__).parameters
    return params["num_bins"].default, params["num_quantized_bins"].default


def entropy_candidates(num_bins: int, num_quantized_bins: int) -> int:
    """Threshold candidates the Entropy calibrator searches (its loop over the histogram's half width)."""
    return num_bins // 2 - num_quantized_bins // 2 + 1


def check_rule(rule: Rule) -> list[Finding]:
    if rule.method != "entropy":
        return []
    default_bins, quantized_bins = _entropy_defaults()
    bins = rule.entropy_bins or default_bins
    n = entropy_candidates(bins, quantized_bins)
    if n <= 1:
        return [Finding("ENTROPY_SINGLE_THRESHOLD", "warning",
                        f"rule {rule.name!r}: the Entropy calibrator has {bins} histogram bins and "
                        f"{quantized_bins} quantized bins, so it searches {n} threshold candidate "
                        "and returns the observed range; its result equals MinMax. "
                        "Use a rule with more bins, such as 'entropy2048'.")]
    return []


def check_comparison(results: list[NoiseResult]) -> list[Finding]:
    found = []
    sizes = sorted({r.n_calib for r in results})
    if len(sizes) > 1:
        found.append(Finding("MISMATCHED_N", "warning",
                             f"results compared at different calibration sizes {sizes}; a difference between "
                             "rules may be a sample-size effect. Compare rules at the same size."))
    for r in results:
        if len(r.values) < 2:
            found.append(Finding("SINGLE_DRAW", "warning",
                                 f"{r.model} / {r.rule} / N={r.n_calib} has {len(r.values)} "
                                 "calibration draw; its calibration noise is unknown, "
                                 "so no difference to it can be judged."))
    return found


def check_seeds(seeds) -> list[Finding]:
    """A configuration with one calibration draw per setting cannot estimate calibration noise."""
    if len(seeds) < 2:
        return [Finding("SINGLE_DRAW", "warning",
                        f"seeds {list(seeds)} give one calibration draw per setting; calibration noise cannot be "
                        "estimated, so no difference between results can be judged. Use at least two seeds.")]
    return []


def check_overlap(calib_idx, eval_idx) -> list[Finding]:
    common = set(map(int, calib_idx)) & set(map(int, eval_idx))
    if common:
        return [Finding("CALIB_EVAL_OVERLAP", "error",
                        f"{len(common)} sample(s) are used both for calibration and for evaluation")]
    return []


def check_pool(pool_size: int, n_calib: list[int]) -> list[Finding]:
    """The calibration pool must hold every calibration size, and should be large enough that draws differ."""
    found = []
    too_big = [n for n in n_calib if n > pool_size]
    if too_big:
        found.append(Finding("CALIB_POOL_TOO_SMALL", "error",
                             f"calibration size(s) {too_big} exceed the calibration pool of {pool_size}"))
    overlap = [n for n in n_calib if pool_size / 2 < n <= pool_size]
    if overlap:
        found.append(Finding("DRAWS_OVERLAP", "warning",
                             f"calibration size(s) {overlap} exceed half the pool of {pool_size}, so repeated draws "
                             "share most of their samples and the calibration noise is underestimated"))
    return found
