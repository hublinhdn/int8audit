"""Markdown report of one audit."""
from __future__ import annotations

from pathlib import Path


def _fmt(x: float) -> str:
    return "n/a" if x != x else f"{x:.4f}"


def _row(*cells) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _table(header: list[str]) -> list[str]:
    return [_row(*header), _row(*["---"] * len(header))]


MEANING = ("A difference is called real only when it exceeds the noise threshold: k times the pooled standard "
           "deviation of the repeated calibration draws, floored at one evaluation sample. This reflects "
           "calibration draw-to-draw noise only; it is not a significance test and leaves out evaluation-set "
           "sampling noise.")


def write_report(out_dir, results, comparisons, findings, latencies, env, metric: str | None = None,
                 fp32: dict | None = None) -> Path:
    """`comparisons` is a list of (label_a, label_b, Comparison); `latencies` maps model path to Latency;
    `fp32` maps model name to its FP32 metric value."""
    fp32 = fp32 or {}
    lines = ["# int8audit report", ""]
    if metric:
        lines += [f"Metric: {metric}", ""]
    lines += ["## Environment", ""]
    lines += [f"- {k}: {v}" for k, v in env.items()]
    lines += ["", "## Results", ""]
    lines += _table(["Model", "Rule", "N", "Draws", "Mean", "SD", "Min", "Max", "FP32", "Drop", "Failed draws"])
    for r in results:
        base = fp32.get(r.model, float("nan"))
        lines.append(_row(r.model, r.rule, r.n_calib, len(r.values), _fmt(r.mean), _fmt(r.sd), _fmt(r.min),
                          _fmt(r.max), _fmt(base), _fmt(base - r.mean), len(r.failures)))
    lines += ["", "## Comparisons", "", MEANING, ""]
    lines += _table(["A", "B", "Mean A minus B", "Noise threshold", "Verdict", "Order flips"])
    for a, b, c in comparisons:
        flips = "yes" if c.flips else "no"
        lines.append(_row(a, b, f"{c.diff:+.4f}", f"{c.threshold:.4f}", c.verdict, flips))
    lines += ["", "## Configuration findings", ""]
    lines += [f"- **{f.severity}** `{f.code}`: {f.message}" for f in findings] or ["- none"]
    lines += ["", "## Latency", ""]
    lines += _table(["Model", "Median (ms)", "p95 (ms)", "Round medians (ms)"])
    for p, lat in latencies.items():
        rounds = ", ".join(f"{m:.2f}" for m in lat.round_medians)
        lines.append(_row(Path(p).name, f"{lat.median_ms:.2f}", f"{lat.p95_ms:.2f}", rounds))
    out = Path(out_dir) / "report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return out
