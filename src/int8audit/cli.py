"""Command line interface: int8audit {check,sweep,noise,locate,bench,report,run} --config audit.yaml"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import itertools
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .audit_config import check_comparison, check_overlap, check_pool, check_rule
from .bench import Latency, latency_round_robin, size_mb
from .calibrate import SampleReader, batch_for, draw, split_pool
from .config import Config, load_config
from .evaluate import Evaluator
from .locate import tensor_errors
from .noise import NoiseResult, compare
from .provenance import ResultsTable, environment, fingerprint
from .quantize import RULES, input_spec, quantize
from .report import write_report

MEASURING = {"sweep", "noise", "locate", "bench", "run"}


def _setup(cfg: Config):
    ds = cfg.dataset()
    calib, ev_idx = split_pool(len(ds), int(cfg.split["pool_size"]), int(cfg.split.get("seed", 0)))
    if cfg.eval_limit and int(cfg.eval_limit) < len(ev_idx):
        # a seeded random subset: the indices are sorted, so a prefix would cover only the first classes
        rng = np.random.default_rng(int(cfg.split.get("seed", 0)) + 1)
        ev_idx = np.sort(rng.choice(ev_idx, int(cfg.eval_limit), replace=False))
    return ds, calib, Evaluator(ds, ev_idx, cfg.metric)


def _signature(cfg: Config, rule: str) -> str:
    """Everything besides the model file that changes a measurement; part of every result key."""
    payload = {"data": cfg.data, "split": cfg.split, "eval_limit": cfg.eval_limit, "metric": cfg.metric,
               "rule": dataclasses.asdict(RULES[rule]) if rule in RULES else rule,
               "onnxruntime": ort.__version__}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _validate_models(cfg: Config) -> None:
    for model in cfg.models:
        path = cfg.resolve(model["path"])
        if not path.exists():
            raise FileNotFoundError(f"model {model['name']!r}: file not found: {path}")
        try:
            input_spec(path)
        except ValueError as exc:
            raise ValueError(f"model {model['name']!r}: {exc}") from None


def _int8_path(cfg, model, rule, n, seed, sha, sig) -> Path:
    return cfg.out / "models" / f"{model}_{sha[:12]}_{sig[:8]}_{rule}_n{n}_s{seed}.onnx"


def _quantize_one(cfg, ds, calib, model, rule, n, seed) -> Path:
    fp32 = cfg.resolve(model["path"])
    out = _int8_path(cfg, model["name"], rule, n, seed, fingerprint(fp32)["sha256"], _signature(cfg, rule))
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        name, shape = input_spec(fp32)
        idx = [calib[i] for i in draw(len(calib), n, seed)]
        tmp = out.with_suffix(".partial.onnx")
        try:
            quantize(fp32, tmp, SampleReader(ds, idx, name, batch_for(shape)), RULES[rule])
            os.replace(tmp, out)  # only a complete model ever appears under the cached name
        finally:
            tmp.unlink(missing_ok=True)
    return out


def cmd_check(cfg: Config) -> int:
    ds = cfg.dataset()
    pool = int(cfg.split["pool_size"])
    calib, ev_idx = split_pool(len(ds), pool, int(cfg.split.get("seed", 0)))
    findings = ([f for r in cfg.rules for f in check_rule(RULES[r])] + check_pool(pool, cfg.n_calib)
                + check_overlap(calib, ev_idx))
    for f in findings:
        print(f"{f.severity.upper()} {f.code}: {f.message}")
    if not findings:
        print("no configuration findings")
    return 1 if any(f.severity == "error" for f in findings) else 0


def cmd_noise(cfg: Config, seeds=None) -> int:
    ds, calib, evaluator = _setup(cfg)
    table = ResultsTable(cfg.out / "results.csv")
    for model in cfg.models:
        path = cfg.resolve(model["path"])
        sha = fingerprint(path)["sha256"]
        done = table.done_keys(sha)
        sig = _signature(cfg, "fp32")
        if (model["name"], "fp32", 0, 0, sig) not in done:
            table.append(model=model["name"], rule="fp32", n_calib=0, seed=0, metric=cfg.metric,
                         value=evaluator(path), status="ok", message="", model_sha256=sha, run_signature=sig)
        for rule, n, seed in itertools.product(cfg.rules, cfg.n_calib, seeds or cfg.seeds):
            sig = _signature(cfg, rule)
            if (model["name"], rule, n, seed, sig) in done:
                continue
            try:
                value, status, msg = evaluator(_quantize_one(cfg, ds, calib, model, rule, n, seed)), "ok", ""
            except Exception as exc:
                value, status, msg = float("nan"), "failed", f"{type(exc).__name__}: {exc}"
            table.append(model=model["name"], rule=rule, n_calib=n, seed=seed, metric=cfg.metric, value=value,
                         status=status, message=msg, model_sha256=sha, run_signature=sig)
            print(f"{model['name']} {rule} N={n} seed={seed}: {status} {value:.4f}", flush=True)
    return 0


def _locate_indices(cfg: Config, eval_idx, count: int = 32) -> np.ndarray:
    """A seeded random subset of the evaluation images (never calibration images, never a sorted prefix)."""
    rng = np.random.default_rng(int(cfg.split.get("seed", 0)) + 2)
    return np.sort(rng.choice(np.asarray(eval_idx), min(count, len(eval_idx)), replace=False))


def cmd_locate(cfg: Config) -> int:
    ds, calib, evaluator = _setup(cfg)
    idx = _locate_indices(cfg, evaluator.indices)
    for model, rule, n in itertools.product(cfg.models, cfg.rules, cfg.n_calib):
        q = _quantize_one(cfg, ds, calib, model, rule, n, cfg.seeds[0])
        name, shape = input_spec(q)
        errs = tensor_errors(cfg.resolve(model["path"]), q, SampleReader(ds, idx, name, batch_for(shape)))
        out = cfg.out / f"locate_{model['name']}_{rule}_n{n}.csv"
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["tensor", "qdq_sqnr_db", "xmodel_sqnr_db"])
            w.writerows([e.name, f"{e.qdq_sqnr_db:.3f}", f"{e.xmodel_sqnr_db:.3f}"] for e in errs)
        print(f"wrote {out}")
    return 0


def _bench_shape(model_path, dataset) -> tuple[int, ...]:
    """One-sample input shape for timing: fixed dimensions from the model, dynamic ones from the data."""
    _, shape = input_spec(model_path)
    sample = np.asarray(dataset[0][0]).shape
    dims = []
    for i, d in enumerate(shape[1:]):
        if isinstance(d, int) and d > 0:
            dims.append(d)
        elif i < len(sample):
            dims.append(int(sample[i]))
        else:
            raise ValueError(f"cannot resolve input dimension {i + 1} of {model_path}")
    return (1, *dims)


def cmd_bench(cfg: Config) -> int:
    ds, calib, _ = _setup(cfg)
    lat = cfg.latency
    rows = []
    for model in cfg.models:
        fp32 = cfg.resolve(model["path"])
        int8 = _quantize_one(cfg, ds, calib, model, cfg.rules[0], cfg.n_calib[0], cfg.seeds[0])
        res = latency_round_robin([str(fp32), str(int8)], _bench_shape(fp32, ds),
                                  threads=int(lat.get("threads", 1)), warmup=int(lat.get("warmup", 30)),
                                  iters=int(lat.get("iters", 200)), rounds=int(lat.get("rounds", 5)))
        rows += [(p, v) for p, v in res.items()]
    with open(cfg.out / "latency.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model_path", "size_mb", "median_ms", "p95_ms", "round_medians_ms"])
        for p, v in rows:
            rounds = ";".join(f"{m:.4f}" for m in v.round_medians)
            w.writerow([p, f"{size_mb(p):.3f}", f"{v.median_ms:.4f}", f"{v.p95_ms:.4f}", rounds])
    return 0


def _current_rows(cfg) -> list[dict]:
    """Rows measured on the current model files under the current configuration."""
    current = {m["name"]: fingerprint(cfg.resolve(m["path"]))["sha256"] for m in cfg.models}
    sigs = {r: _signature(cfg, r) for r in [*cfg.rules, "fp32"]}
    return [r for r in ResultsTable(cfg.out / "results.csv").rows()
            if r["model_sha256"] == current.get(r["model"]) and r["run_signature"] == sigs.get(r["rule"])]


def _load_results(rows) -> list[NoiseResult]:
    groups = defaultdict(lambda: ([], [], {}))
    for r in rows:
        if r["rule"] == "fp32":
            continue
        seeds, values, failures = groups[(r["model"], r["rule"], int(r["n_calib"]))]
        if r["status"] == "ok":
            seeds.append(int(r["seed"]))
            values.append(float(r["value"]))
        else:
            failures[int(r["seed"])] = r["message"]
    return [NoiseResult(m, rule, n, s, v, f) for (m, rule, n), (s, v, f) in sorted(groups.items())]


def cmd_report(cfg: Config) -> int:
    rows = _current_rows(cfg)
    results = _load_results(rows)
    fp32 = {r["model"]: float(r["value"]) for r in rows if r["rule"] == "fp32" and r["status"] == "ok"}
    ev_size = len(_setup(cfg)[2].indices)
    comps, compared = [], set()
    for a, b in itertools.combinations(results, 2):
        comparable = a.n_calib == b.n_calib and (a.model == b.model or a.rule == b.rule)
        if comparable and min(len(a.values), len(b.values)) >= 2:
            comps.append((f"{a.model} {a.rule}", f"{b.model} {b.rule}", compare(a, b, resolution=1 / ev_size)))
            compared.update([id(a), id(b)])
    findings = [f for r in cfg.rules for f in check_rule(RULES[r])] + check_pool(int(cfg.split["pool_size"]),
                                                                                  cfg.n_calib)
    findings += check_comparison([r for r in results if id(r) in compared] or results[:1])
    latencies = {}
    lat_csv = cfg.out / "latency.csv"
    if lat_csv.exists():
        for row in csv.DictReader(open(lat_csv)):
            rounds = [float(m) for m in row["round_medians_ms"].split(";")]
            latencies[row["model_path"]] = Latency(float(row["median_ms"]), float(row["p95_ms"]), rounds)
    path = write_report(cfg.out, results, comps, findings, latencies, environment(), metric=cfg.metric, fp32=fp32)
    print(f"wrote {path}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="int8audit", description=__doc__)
    ap.add_argument("command", choices=["check", "sweep", "noise", "locate", "bench", "report", "run"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--overwrite", action="store_true",
                    help="with a measuring command: discard earlier results and cached models first")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config)
        _validate_models(cfg)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(f"int8audit: error: {exc}", file=sys.stderr)
        return 2
    cfg.out.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        if args.command not in MEASURING:
            print(f"int8audit: error: --overwrite only applies to {sorted(MEASURING)}", file=sys.stderr)
            return 2
        for name in ["results.csv", "latency.csv", "report.md"]:
            (cfg.out / name).unlink(missing_ok=True)
        for f in (cfg.out / "models").glob("*.onnx"):
            f.unlink()
    commands = {"check": cmd_check, "sweep": lambda c: cmd_noise(c, seeds=c.seeds[:1]), "noise": cmd_noise,
                "locate": cmd_locate, "bench": cmd_bench, "report": cmd_report}
    if args.command in commands:
        return commands[args.command](cfg)
    status = cmd_check(cfg)
    if status:
        return status
    return cmd_noise(cfg) or cmd_bench(cfg) or cmd_report(cfg)


if __name__ == "__main__":
    sys.exit(main())
