"""Command line interface: int8audit {check,sweep,noise,locate,bench,report,run} --config audit.yaml"""
from __future__ import annotations

import argparse
import csv
import itertools
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from .audit_config import check_comparison, check_overlap, check_rule
from .bench import Latency, latency_round_robin
from .calibrate import SampleReader, batch_for, draw, split_pool
from .config import Config, load_config
from .evaluate import Evaluator
from .locate import tensor_errors
from .noise import NoiseResult, compare
from .provenance import ResultsTable, environment, fingerprint
from .quantize import RULES, input_spec, quantize
from .report import write_report


def _setup(cfg: Config):
    ds = cfg.dataset()
    calib, ev_idx = split_pool(len(ds), int(cfg.split["pool_size"]), int(cfg.split.get("seed", 0)))
    if cfg.eval_limit and int(cfg.eval_limit) < len(ev_idx):
        # a seeded random subset: the indices are sorted, so a prefix would cover only the first classes
        rng = np.random.default_rng(int(cfg.split.get("seed", 0)) + 1)
        ev_idx = np.sort(rng.choice(ev_idx, int(cfg.eval_limit), replace=False))
    return ds, calib, Evaluator(ds, ev_idx, cfg.metric)


def _int8_path(cfg, model, rule, n, seed, sha) -> Path:
    return cfg.out / "models" / f"{model}_{sha[:12]}_{rule}_n{n}_s{seed}.onnx"


def _quantize_one(cfg, ds, calib, model, rule, n, seed) -> Path:
    sha = fingerprint(cfg.resolve(model["path"]))["sha256"]
    out = _int8_path(cfg, model["name"], rule, n, seed, sha)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        name, shape = input_spec(cfg.resolve(model["path"]))
        idx = [calib[i] for i in draw(len(calib), n, seed)]
        quantize(cfg.resolve(model["path"]), out, SampleReader(ds, idx, name, batch_for(shape)), RULES[rule])
    return out


def cmd_check(cfg: Config) -> int:
    ds = cfg.dataset()
    calib, ev_idx = split_pool(len(ds), int(cfg.split["pool_size"]), int(cfg.split.get("seed", 0)))
    findings = [f for r in cfg.rules for f in check_rule(RULES[r])] + check_overlap(calib, ev_idx)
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
        if (model["name"], "fp32", 0, 0) not in done:
            table.append(model=model["name"], rule="fp32", n_calib=0, seed=0, metric=cfg.metric,
                         value=evaluator(path), status="ok", message="", model_sha256=sha)
        for rule, n, seed in itertools.product(cfg.rules, cfg.n_calib, seeds or cfg.seeds):
            if (model["name"], rule, n, seed) in done:
                continue
            try:
                value, status, msg = evaluator(_quantize_one(cfg, ds, calib, model, rule, n, seed)), "ok", ""
            except Exception as exc:
                value, status, msg = float("nan"), "failed", f"{type(exc).__name__}: {exc}"
            table.append(model=model["name"], rule=rule, n_calib=n, seed=seed, metric=cfg.metric, value=value,
                         status=status, message=msg, model_sha256=sha)
            print(f"{model['name']} {rule} N={n} seed={seed}: {status} {value:.4f}", flush=True)
    return 0


def cmd_locate(cfg: Config) -> int:
    ds, calib, _ = _setup(cfg)
    for model, rule, n in itertools.product(cfg.models, cfg.rules, cfg.n_calib):
        seed = cfg.seeds[0]
        q = _quantize_one(cfg, ds, calib, model, rule, n, seed)
        name, shape = input_spec(q)
        reader = SampleReader(ds, calib[:32], name, batch_for(shape))
        errs = tensor_errors(cfg.resolve(model["path"]), q, reader)
        out = cfg.out / f"locate_{model['name']}_{rule}_n{n}.csv"
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["tensor", "qdq_sqnr_db", "xmodel_sqnr_db"])
            w.writerows([e.name, f"{e.qdq_sqnr_db:.3f}", f"{e.xmodel_sqnr_db:.3f}"] for e in errs)
        print(f"wrote {out}")
    return 0


def cmd_bench(cfg: Config) -> int:
    ds, calib, _ = _setup(cfg)
    paths = []
    for model in cfg.models:
        paths.append(str(cfg.resolve(model["path"])))
        paths.append(str(_quantize_one(cfg, ds, calib, model, cfg.rules[0], cfg.n_calib[0], cfg.seeds[0])))
    _, shape = input_spec(paths[0])
    x_shape = (1, *[d if isinstance(d, int) and d > 0 else 1 for d in shape[1:]])
    lat = cfg.latency
    res = latency_round_robin(paths, x_shape, threads=int(lat.get("threads", 1)),
                              warmup=int(lat.get("warmup", 30)), iters=int(lat.get("iters", 200)),
                              rounds=int(lat.get("rounds", 5)))
    with open(cfg.out / "latency.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model_path", "median_ms", "p95_ms", "round_medians_ms"])
        for p, v in res.items():
            rounds = ";".join(f"{m:.4f}" for m in v.round_medians)
            w.writerow([p, f"{v.median_ms:.4f}", f"{v.p95_ms:.4f}", rounds])
    return 0


def _load_results(cfg) -> list[NoiseResult]:
    current = {m["name"]: fingerprint(cfg.resolve(m["path"]))["sha256"] for m in cfg.models}
    groups = defaultdict(lambda: ([], [], {}))
    for r in ResultsTable(cfg.out / "results.csv").rows():
        if r["rule"] == "fp32" or r["model_sha256"] != current.get(r["model"]):
            continue
        seeds, values, failures = groups[(r["model"], r["rule"], int(r["n_calib"]))]
        if r["status"] == "ok":
            seeds.append(int(r["seed"]))
            values.append(float(r["value"]))
        else:
            failures[int(r["seed"])] = r["message"]
    return [NoiseResult(m, rule, n, s, v, f) for (m, rule, n), (s, v, f) in sorted(groups.items())]


def cmd_report(cfg: Config) -> int:
    results = _load_results(cfg)
    comps = []
    for a, b in itertools.combinations(results, 2):
        comparable = a.n_calib == b.n_calib and (a.model == b.model or a.rule == b.rule)
        if comparable and min(len(a.values), len(b.values)) >= 2:
            comps.append((f"{a.model} {a.rule}", f"{b.model} {b.rule}", compare(a, b)))
    findings = [f for r in cfg.rules for f in check_rule(RULES[r])] + check_comparison(results)
    latencies = {}
    lat_csv = cfg.out / "latency.csv"
    if lat_csv.exists():
        for row in csv.DictReader(open(lat_csv)):
            rounds = [float(m) for m in row["round_medians_ms"].split(";")]
            latencies[row["model_path"]] = Latency(float(row["median_ms"]), float(row["p95_ms"]), rounds)
    print(f"wrote {write_report(cfg.out, results, comps, findings, latencies, environment())}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="int8audit", description=__doc__)
    ap.add_argument("command", choices=["check", "sweep", "noise", "locate", "bench", "report", "run"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--overwrite", action="store_true", help="discard earlier results in the output folder")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    cfg.out.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        for name in ["results.csv", "latency.csv", "report.md"]:
            (cfg.out / name).unlink(missing_ok=True)
        for f in (cfg.out / "models").glob("*.onnx"):
            f.unlink()
    if args.command == "check":
        return cmd_check(cfg)
    if args.command == "sweep":
        return cmd_noise(cfg, seeds=cfg.seeds[:1])
    if args.command == "noise":
        return cmd_noise(cfg)
    if args.command == "locate":
        return cmd_locate(cfg)
    if args.command == "bench":
        return cmd_bench(cfg)
    if args.command == "report":
        return cmd_report(cfg)
    status = cmd_check(cfg)
    if status:
        return status
    return cmd_noise(cfg) or cmd_bench(cfg) or cmd_report(cfg)


if __name__ == "__main__":
    sys.exit(main())
