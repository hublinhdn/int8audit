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
           "sampling noise. When A and B were measured on the same draws, the paired columns apply the same rule "
           "to the per-draw differences, which removes noise the two share.")


BORDERLINE_K = 2.0  # same k as the noise comparison
REPAIR_MEANING = ("Each step keeps the activation tensors that quantize worst in FP32 (their quantize/dequantize "
                  "pair is removed; with fold_weights, the default, the weights of the nodes then run in FP32 are "
                  "stored in FP32), in the order shown by the ranking file. Step 0 is the INT8 model the ladder "
                  "starts from. The chosen step is the smallest whose mean drop from FP32 is within the threshold. "
                  "A step is marked borderline when the threshold lies within two standard deviations of its drop: "
                  "another set of calibration draws could put it on the other side.")


def _repair_lines(sections) -> list[str]:
    lines = ["", "## Repair", "", REPAIR_MEANING]
    for sec in sections:
        lines += ["", f"### {sec['model']} ({sec['rule']}, N={sec['n_calib']}, ranked by {sec['rank_by']})", ""]
        lines.append(f"Threshold: {sec['threshold']:.4f}")
        if sec["chosen"] is None:
            top = max((k for k, _, _ in sec["steps"]), default=0)
            lines.append(f"Chosen: none (no step is within the threshold, up to {top} of {sec['total']} tensors)")
        else:
            lines.append(f"Chosen: {sec['chosen']} of {sec['total']} activation tensors kept in FP32")
        lines += [""] + _table(["Tensors in FP32", "Draws", "Mean", "SD", "Drop", "Size (MB)", "Within threshold"])
        for k, res, size in sec["steps"]:
            drop = sec["fp32"] - res.mean
            within = "yes" if res.values and drop <= sec["threshold"] else "no"
            if len(res.values) > 1 and abs(drop - sec["threshold"]) <= BORDERLINE_K * res.sd:
                within += ", borderline"
            lines.append(_row(k, len(res.values), _fmt(res.mean), _fmt(res.sd), _fmt(drop),
                              _fmt(size) if size is not None else "n/a", within))
    return lines


def write_report(out_dir, results, comparisons, findings, latencies, env, metric: str | None = None,
                 fp32: dict | None = None, sizes: dict | None = None, repair: list | None = None) -> Path:
    """`comparisons` is a list of (label_a, label_b, Comparison); `latencies` maps a model label to Latency and
    `sizes` the same labels to file sizes in MB; `fp32` maps model name to its FP32 metric value; `repair` is a
    list of per-model repair sections (see `_repair_lines`)."""
    fp32 = fp32 or {}
    sizes = sizes or {}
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
    lines += _table(["A", "B", "Mean A minus B", "Noise threshold", "Verdict", "Order flips", "Paired threshold",
                     "Paired verdict"])
    for a, b, c in comparisons:
        flips = "yes" if c.flips else "no"
        paired = (f"{c.paired_threshold:.4f}", c.paired_verdict) if c.paired_verdict else ("n/a", "n/a")
        lines.append(_row(a, b, f"{c.diff:+.4f}", f"{c.threshold:.4f}", c.verdict, flips, *paired))
    lines += ["", "## Configuration findings", ""]
    lines += [f"- **{f.severity}** `{f.code}`: {f.message}" for f in findings] or ["- none"]
    if repair:
        lines += _repair_lines(repair)
    lines += ["", "## Latency", ""]
    lines += _table(["Model", "Size (MB)", "Median (ms)", "p95 (ms)", "Round medians (ms)"])
    for label, lat in latencies.items():
        rounds = ", ".join(f"{m:.2f}" for m in lat.round_medians)
        size = f"{sizes[label]:.2f}" if label in sizes else "n/a"
        lines.append(_row(label, size, f"{lat.median_ms:.2f}", f"{lat.p95_ms:.2f}", rounds))
    out = Path(out_dir) / "report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return out
