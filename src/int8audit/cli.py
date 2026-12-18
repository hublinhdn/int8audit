"""Command line interface: int8audit {check,sweep,noise,locate,repair,bench,report,run} --config audit.yaml"""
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

from . import locate as _locate
from .audit_config import check_comparison, check_overlap, check_pool, check_rule, check_seeds
from .bench import Latency, latency_round_robin, size_mb
from .calibrate import SampleReader, batch_for, draw, split_pool
from .config import Config, load_config
from .evaluate import Evaluator
from .locate import tensor_errors
from .noise import NoiseResult, compare
from .provenance import ResultsTable, environment, fingerprint
from .quantize import RULES, input_spec, quantize
from .repair import choose, fold_unfused_weights, keep_fp32, ladder, quantized_activations, quantized_name, rank_tensors
from .report import write_report

MEASURING = {"sweep", "noise", "locate", "repair", "bench", "run"}


def _setup(cfg: Config):
    ds = cfg.dataset()
    calib, ev_idx = split_pool(len(ds), int(cfg.split["pool_size"]), int(cfg.split.get("seed", 0)))
    if cfg.eval_limit and int(cfg.eval_limit) < len(ev_idx):
        # a seeded random subset: the indices are sorted, so a prefix would cover only the first classes
        rng = np.random.default_rng(int(cfg.split.get("seed", 0)) + 1)
        ev_idx = np.sort(rng.choice(ev_idx, int(cfg.eval_limit), replace=False))
    return ds, calib, Evaluator(ds, ev_idx, cfg.metric)


def _signature(cfg: Config, rule: str, extra: dict | None = None) -> str:
    """Everything besides the model file that changes a measurement; part of every result key."""
    payload = {"data": cfg.data, "split": cfg.split, "eval_limit": cfg.eval_limit, "metric": cfg.metric,
               "rule": dataclasses.asdict(RULES[rule]) if rule in RULES else rule,
               "onnxruntime": ort.__version__}
    if extra:
        payload["extra"] = extra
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


def _int8_path(cfg, model, rule, n, seed, sha, sig, keep=False) -> Path:
    tag = "_keepact" if keep else ""
    return cfg.out / "models" / f"{model}_{sha[:12]}_{sig[:8]}_{rule}_n{n}_s{seed}{tag}.onnx"


def _quantize_one(cfg, ds, calib, model, rule, n, seed, keep=False) -> Path:
    """INT8 model for one draw, cached by name. `keep` keeps ReLU/Clip nodes (the base for repair)."""
    fp32 = cfg.resolve(model["path"])
    out = _int8_path(cfg, model["name"], rule, n, seed, fingerprint(fp32)["sha256"], _signature(cfg, rule), keep)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        name, shape = input_spec(fp32)
        idx = [calib[i] for i in draw(len(calib), n, seed)]
        tmp = out.with_suffix(".partial.onnx")
        try:
            quantize(fp32, tmp, SampleReader(ds, idx, name, batch_for(shape)), RULES[rule],
                     keep_removable_activations=keep)
            os.replace(tmp, out)  # only a complete model ever appears under the cached name
        finally:
            tmp.unlink(missing_ok=True)
    return out


def cmd_check(cfg: Config) -> int:
    ds = cfg.dataset()
    pool = int(cfg.split["pool_size"])
    calib, ev_idx = split_pool(len(ds), pool, int(cfg.split.get("seed", 0)))
    findings = ([f for r in cfg.rules for f in check_rule(RULES[r])] + check_pool(pool, cfg.n_calib)
                + check_seeds(cfg.seeds) + check_overlap(calib, ev_idx))
    with open(cfg.out / "findings.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["code", "severity", "message"])
        w.writerows([f.code, f.severity, f.message] for f in findings)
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
            w.writerow(["tensor", "qdq_sqnr_db", "xmodel_sqnr_db", "measured_after"])
            w.writerows([e.name, f"{e.qdq_sqnr_db:.3f}", f"{e.xmodel_sqnr_db:.3f}", e.measured_after]
                        for e in errs)
        print(f"wrote {out}")
    return 0


def _repair_label(rule: str, k: int) -> str:
    return f"{rule}+keep{k}"


def _repair_signature(cfg: Config) -> str:
    """Signature of repair rows: everything that changes which tensors are kept (the ranking settings, how the
    error is measured, and the rule, calibration size and first seed of the INT8 model the ranking is measured
    on) or what a hybrid file holds (whether its FP32 nodes store FP32 weights); not the threshold or the
    steps."""
    r = cfg.repair
    return _signature(cfg, cfg.rules[0], {"repair": {k: r[k] for k in ("rank_by", "locate_images", "seed",
                                                                       "fold_weights")},
                                          "ranked_on": [cfg.n_calib[0], cfg.seeds[0]],
                                          "keep_removable_activations": True,
                                          "measure": _locate.MEASURE_VERSION})


def _hybrid_path(base: Path, rsig: str, k: int) -> Path:
    return base.with_name(f"{base.stem}_{rsig[:8]}_keep{k}.onnx")


def _measure_fp32(cfg, table, evaluator, model, path, sha) -> None:
    sig = _signature(cfg, "fp32")
    if (model["name"], "fp32", 0, 0, sig) not in table.done_keys(sha):
        table.append(model=model["name"], rule="fp32", n_calib=0, seed=0, metric=cfg.metric,
                     value=evaluator(path), status="ok", message="", model_sha256=sha, run_signature=sig)


def _repair_plan(cfg, ds, calib, evaluator, model, sha, rsig) -> dict:
    """Tensor ranking for one model, computed once on the first seed's INT8 model and kept in a JSON file."""
    r, rule, n = cfg.repair, cfg.rules[0], cfg.n_calib[0]
    path = cfg.out / f"repair_{model['name']}.json"
    if path.exists():
        plan = json.loads(path.read_text())
        if plan.get("model_sha256") == sha and plan.get("repair_signature") == rsig:
            return plan
    base = _quantize_one(cfg, ds, calib, model, rule, n, cfg.seeds[0], keep=True)
    name, shape = input_spec(base)
    idx = _locate_indices(cfg, evaluator.indices, r["locate_images"])
    errs = tensor_errors(cfg.resolve(model["path"]), base, SampleReader(ds, idx, name, batch_for(shape)))
    quantized = set(quantized_activations(base))
    errs = [e for e in errs if quantized_name(e.name, quantized) is not None]
    order = rank_tensors(errs, r["rank_by"], seed=r["seed"])
    by_name = {e.name: e for e in errs}
    plan = {"model": model["name"], "model_sha256": sha, "repair_signature": rsig, "rule": rule, "n_calib": n,
            "rank_by": r["rank_by"], "locate_images": len(idx), "seed": r["seed"],
            "ranking": [{"tensor": t, "qdq_sqnr_db": by_name[t].qdq_sqnr_db,
                         "xmodel_sqnr_db": by_name[t].xmodel_sqnr_db,
                         "measured_after": by_name[t].measured_after} for t in order]}
    path.write_text(json.dumps(plan, indent=1, default=float))
    return plan


def cmd_repair(cfg: Config) -> int:
    status = 0
    ds, calib, evaluator = _setup(cfg)
    table = ResultsTable(cfg.out / "results.csv")
    rule, n, rsig = cfg.rules[0], cfg.n_calib[0], _repair_signature(cfg)
    for model in cfg.models:
        path = cfg.resolve(model["path"])
        sha = fingerprint(path)["sha256"]
        try:
            _measure_fp32(cfg, table, evaluator, model, path, sha)
            plan = _repair_plan(cfg, ds, calib, evaluator, model, sha, rsig)
        except Exception as exc:  # one model that cannot be ranked must not stop the others
            print(f"int8audit: repair of {model['name']} skipped: {type(exc).__name__}: {exc}", file=sys.stderr)
            status = 1
            continue
        tensors = [t["tensor"] for t in plan["ranking"]]
        steps = [0] + ladder(len(tensors), cfg.repair["steps"])
        done = table.done_keys(sha)
        for seed in cfg.seeds:
            for k in steps:
                label = _repair_label(rule, k)
                if (model["name"], label, n, seed, rsig) in done:
                    continue
                try:
                    base = _quantize_one(cfg, ds, calib, model, rule, n, seed, keep=True)
                    target = base if k == 0 else _hybrid_path(base, rsig, k)
                    if not target.exists():
                        tmp = target.with_suffix(".partial.onnx")
                        try:
                            keep_fp32(base, tensors[:k], tmp)
                            if cfg.repair["fold_weights"]:
                                fold_unfused_weights(tmp, tmp)
                            os.replace(tmp, target)
                        finally:
                            tmp.unlink(missing_ok=True)
                    value, state, msg = evaluator(target), "ok", ""
                except Exception as exc:
                    value, state, msg = float("nan"), "failed", f"{type(exc).__name__}: {exc}"
                table.append(model=model["name"], rule=label, n_calib=n, seed=seed, metric=cfg.metric, value=value,
                             status=state, message=msg, model_sha256=sha, run_signature=rsig)
                print(f"{model['name']} {label} N={n} seed={seed}: {state} {value:.4f}", flush=True)
    return status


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


def _bench_models(cfg, ds, calib, model) -> list[tuple[str, Path]]:
    """(label, path) of what to time for one model: FP32, the first INT8 configuration, and the repair hybrids
    of the first seed that have been built."""
    rule, n, seed = cfg.rules[0], cfg.n_calib[0], cfg.seeds[0]
    out = [(f"{model['name']} FP32", cfg.resolve(model["path"])),
           (f"{model['name']} INT8 {rule} N={n} seed={seed}", _quantize_one(cfg, ds, calib, model, rule, n, seed))]
    plan_path = cfg.out / f"repair_{model['name']}.json"
    if cfg.repair and plan_path.exists():
        plan = json.loads(plan_path.read_text())
        rsig = _repair_signature(cfg)
        sha = fingerprint(cfg.resolve(model["path"]))["sha256"]
        if plan.get("repair_signature") == rsig and plan.get("model_sha256") == sha:
            base = _int8_path(cfg, model["name"], rule, n, seed, sha, _signature(cfg, rule), True)
            for k in [0] + ladder(len(plan["ranking"]), cfg.repair["steps"]):
                hybrid = base if k == 0 else _hybrid_path(base, rsig, k)
                if hybrid.exists():
                    out.append((f"{model['name']} INT8 {_repair_label(rule, k)} N={n} seed={seed}", hybrid))
    return out


def cmd_bench(cfg: Config) -> int:
    ds, calib, _ = _setup(cfg)
    lat = cfg.latency
    rows = []
    for model in cfg.models:
        targets = _bench_models(cfg, ds, calib, model)
        res = latency_round_robin([str(p) for _, p in targets], _bench_shape(targets[0][1], ds),
                                  threads=int(lat.get("threads", 1)), warmup=int(lat.get("warmup", 30)),
                                  iters=int(lat.get("iters", 200)), rounds=int(lat.get("rounds", 5)))
        rows += [(label, p, res[str(p)]) for label, p in targets]
    with open(cfg.out / "latency.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "model_path", "size_mb", "median_ms", "p95_ms", "round_medians_ms"])
        for label, p, v in rows:
            rounds = ";".join(f"{m:.4f}" for m in v.round_medians)
            w.writerow([label, p, f"{size_mb(p):.3f}", f"{v.median_ms:.4f}", f"{v.p95_ms:.4f}", rounds])
    return 0


def _is_repair(rule: str) -> bool:
    return "+keep" in rule


def _current_rows(cfg) -> list[dict]:
    """Rows measured on the current model files under the current configuration (repair rows included)."""
    current = {m["name"]: fingerprint(cfg.resolve(m["path"]))["sha256"] for m in cfg.models}
    sigs = {r: _signature(cfg, r) for r in [*cfg.rules, "fp32"]}
    rsig = _repair_signature(cfg) if cfg.repair else None

    def wanted(r):
        if _is_repair(r["rule"]):
            return rsig is not None and r["rule"].startswith(cfg.rules[0] + "+keep") and r["run_signature"] == rsig
        return r["run_signature"] == sigs.get(r["rule"])

    return [r for r in ResultsTable(cfg.out / "results.csv").rows()
            if r["model_sha256"] == current.get(r["model"]) and wanted(r)]


def _repair_sections(cfg, repair_results, fp32) -> list[dict]:
    """One report section per model that has repair results; also returns nothing for models without them."""
    sections = []
    rule, n, seed = cfg.rules[0], cfg.n_calib[0], cfg.seeds[0]
    rsig = _repair_signature(cfg)
    for model in cfg.models:
        mine = {int(r.rule.split("+keep")[1]): r for r in repair_results
                if r.model == model["name"] and r.n_calib == n}
        plan_path = cfg.out / f"repair_{model['name']}.json"
        if not mine or not plan_path.exists():
            continue
        plan = json.loads(plan_path.read_text())
        if plan.get("repair_signature") != rsig:
            continue  # the ranking file belongs to other settings; the rows cannot be described by it
        base = _int8_path(cfg, model["name"], rule, n, seed, plan["model_sha256"], _signature(cfg, rule), True)
        steps = []
        for k in sorted(mine):
            p = base if k == 0 else _hybrid_path(base, rsig, k)
            steps.append((k, mine[k], size_mb(p) if p.exists() else None))
        base_value = fp32.get(model["name"], float("nan"))
        means = {k: r.mean for k, r in mine.items()}
        sections.append({"model": model["name"], "rule": rule, "n_calib": n, "rank_by": plan["rank_by"],
                         "threshold": cfg.repair["threshold"], "total": len(plan["ranking"]), "fp32": base_value,
                         "chosen": choose(base_value, means, cfg.repair["threshold"]), "steps": steps})
    return sections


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


def _label(r: NoiseResult) -> str:
    return f"{r.model} {r.rule} N={r.n_calib}"


def cmd_report(cfg: Config) -> int:
    rows = _current_rows(cfg)
    results = _load_results([r for r in rows if not _is_repair(r["rule"])])
    repair_results = _load_results([r for r in rows if _is_repair(r["rule"])])
    fp32 = {r["model"]: float(r["value"]) for r in rows if r["rule"] == "fp32" and r["status"] == "ok"}
    sections = _repair_sections(cfg, repair_results, fp32) if cfg.repair else []
    ev_size = len(_setup(cfg)[2].indices)
    comps, compared = [], set()
    for a, b in itertools.combinations(results, 2):
        comparable = a.n_calib == b.n_calib and (a.model == b.model or a.rule == b.rule)
        if comparable and min(len(a.values), len(b.values)) >= 2:
            comps.append((_label(a), _label(b), compare(a, b, resolution=1 / ev_size)))
            compared.update([id(a), id(b)])
    chosen = {(s["model"], _repair_label(s["rule"], s["chosen"])) for s in sections if s["chosen"] is not None}
    for h in repair_results:
        if (h.model, h.rule) not in chosen or len(h.values) < 2:
            continue
        for r in results:
            if r.model == h.model and r.n_calib == h.n_calib and len(r.values) >= 2:
                comps.append((_label(h), _label(r), compare(h, r, resolution=1 / ev_size)))
    findings = [f for r in cfg.rules for f in check_rule(RULES[r])] + check_pool(int(cfg.split["pool_size"]),
                                                                                  cfg.n_calib)
    # the report compares only within one calibration size, so the checks run per size
    by_size = defaultdict(list)
    for r in [r for r in results if id(r) in compared] or results[:1]:
        by_size[r.n_calib].append(r)
    for group in by_size.values():
        findings += check_comparison(group)
    latencies, sizes = {}, {}
    lat_csv = cfg.out / "latency.csv"
    if lat_csv.exists():
        for row in csv.DictReader(open(lat_csv)):
            label = row.get("label") or Path(row["model_path"]).name
            rounds = [float(m) for m in row["round_medians_ms"].split(";")]
            latencies[label] = Latency(float(row["median_ms"]), float(row["p95_ms"]), rounds)
            sizes[label] = float(row["size_mb"])
    path = write_report(cfg.out, results, comps, findings, latencies, environment(), metric=cfg.metric, fp32=fp32,
                        sizes=sizes, repair=sections)
    print(f"wrote {path}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="int8audit", description=__doc__)
    ap.add_argument("command", choices=["check", "sweep", "noise", "locate", "repair", "bench", "report", "run"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--overwrite", action="store_true",
                    help="with a measuring command: discard earlier results and cached models first")
    ap.add_argument("--out", help="write to this folder instead of the configuration's 'out' (used by verify.sh)")
    args = ap.parse_args(argv)
    try:
        cfg = load_config(args.config)
        if args.out:
            cfg.out = Path(args.out).resolve()
        _validate_models(cfg)
        if args.command == "repair" and cfg.repair is None:
            raise ValueError("the repair command needs a 'repair' block in the configuration (at least a threshold)")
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
        for f in cfg.out.glob("repair_*.json"):
            f.unlink()
        for f in (cfg.out / "models").glob("*.onnx"):
            f.unlink()
    commands = {"check": cmd_check, "sweep": lambda c: cmd_noise(c, seeds=c.seeds[:1]), "noise": cmd_noise,
                "locate": cmd_locate, "repair": cmd_repair, "bench": cmd_bench, "report": cmd_report}
    if args.command in commands:
        return commands[args.command](cfg)
    status = cmd_check(cfg)
    if status:
        return status
    return cmd_noise(cfg) or cmd_bench(cfg) or cmd_report(cfg)


if __name__ == "__main__":
    sys.exit(main())
