#!/usr/bin/env python3
"""Record and check the expected results of the published examples.

  python scripts/expected.py make --from runs/expected_src --to expected e1 e4b
  python scripts/expected.py compare expected/e4b runs/verify/e4b [--tol 0] [--tol-db 0]

`make` copies the deterministic outputs of each experiment folder (results.csv without its timestamp column,
locate_*.csv, repair_*.json) and writes expected/MANIFEST.json with the code version, the machine and the
SHA-256 of every file. Latency and the Markdown report are left out: latency depends on the machine and on
its load, and the report is rebuilt from the files that are kept.

`compare` checks a fresh run against one expected folder. By default every value must match exactly; --tol
(accuracy) and --tol-db (SQNR) accept a difference, for a machine other than the reference one. It prints the
largest difference it saw, so a tolerance can be set from a measurement.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import platform
import subprocess
import sys
from pathlib import Path

KEY = ("model", "rule", "n_calib", "seed", "metric")
DROPPED = ("measured_at",)  # the only column that changes between identical runs


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _kept(run_dir: Path) -> list[Path]:
    run_dir = Path(run_dir)
    files = [run_dir / n for n in ("results.csv", "findings.csv") if (run_dir / n).exists()]
    return files + sorted(run_dir.glob("locate_*.csv")) + sorted(run_dir.glob("repair_*.json"))


def _read_results(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def collect(run_dir, out_dir) -> list[Path]:
    """Copy the deterministic outputs of one experiment into out_dir; results.csv is sorted and untimed."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for src in _kept(Path(run_dir)):
        dst = out_dir / src.name
        if src.name == "results.csv":
            rows = _read_results(src)
            fields = [k for k in rows[0] if k not in DROPPED] if rows else []
            rows.sort(key=lambda r: (r["model"], r["rule"] != "fp32", r["rule"], int(r["n_calib"] or 0),
                                     int(r["seed"] or 0), r["metric"]))
            with open(dst, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
        else:
            dst.write_bytes(src.read_bytes())
        written.append(dst)
    return written


def _cpu_flags() -> list[str]:
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return []
    flags = next((line.split(":", 1)[1].split() for line in text.splitlines() if line.startswith("flags")), [])
    return sorted(f for f in flags if f in {"avx2", "avx512f", "avx512_vnni", "avx_vnni", "amx_int8"})


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def write_manifest(expected_dir, experiments, source: dict) -> Path:
    """Record where the named experiments come from; entries of other experiments are kept as they were."""
    from int8audit.provenance import environment  # imported here so `compare` needs nothing installed

    expected_dir = Path(expected_dir)
    path = expected_dir / "MANIFEST.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    env = {**environment(), "cpu": _cpu_model(), "cpu_flags": _cpu_flags()}
    entries = data.get("experiments", {})
    for name in experiments:
        entries[name] = {"source": source, "environment": env}
    files = {p.relative_to(expected_dir).as_posix(): _sha256(p)
             for p in sorted(expected_dir.rglob("*")) if p.is_file() and p.name != "MANIFEST.json"}
    out = {"experiments": dict(sorted(entries.items())), "files": files}
    path.write_text(json.dumps(out, indent=2) + "\n")
    return path


def _git(*args) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout.strip()


def source_version() -> dict:
    """The code that produced the runs: refuses uncommitted changes to the package or the configurations."""
    if _git("status", "--porcelain", "--", "src", "configs", "scripts"):
        raise SystemExit("expected.py: commit the changes under src/, configs/ and scripts/ first")
    try:
        tag = _git("describe", "--exact-match", "--tags", "HEAD")
    except subprocess.CalledProcessError:
        tag = ""
    return {"commit": _git("rev-parse", "HEAD"), "src_tree": _git("rev-parse", "HEAD:src"), "tag": tag}


def describe(manifest_path, experiments, here: dict | None = None) -> list[str]:
    """Where the expected results come from, and what differs on this machine (information, not a failure)."""
    entries = json.loads(Path(manifest_path).read_text())["experiments"]
    if here is None:
        import onnxruntime as ort
        try:
            tree = _git("rev-parse", "HEAD:src")
        except (subprocess.CalledProcessError, FileNotFoundError):
            tree = ""
        here = {"src_tree": tree, "onnxruntime": ort.__version__}
    lines = []
    for name in experiments:
        if name not in entries:
            continue
        src, env = entries[name]["source"], entries[name]["environment"]
        lines.append(f"{name}: expected from tag {src.get('tag') or '(none)'}, commit {src['commit'][:12]}, on "
                     f"{env.get('cpu')} ({env.get('machine')}; {' '.join(env.get('cpu_flags', []))}), "
                     f"{env.get('system')}, Python {env.get('python')}, onnxruntime {env.get('onnxruntime')}")
        if here.get("src_tree") and here["src_tree"] != src["src_tree"]:
            lines.append(f"{name}: note: the source code differs from the version that produced it")
        if here.get("onnxruntime") != env.get("onnxruntime"):
            lines.append(f"{name}: note: onnxruntime differs ({here.get('onnxruntime')} here)")
    return lines


@dataclasses.dataclass
class Report:
    lines: list
    failures: int = 0
    max_value_diff: float = 0.0
    max_db_diff: float = 0.0

    @property
    def ok(self) -> bool:
        return self.failures == 0

    def fail(self, line: str) -> None:
        self.failures += 1
        self.lines.append(f"FAIL {line}")


def _num(text: str) -> float:
    return float(text) if text not in ("", None) else math.nan


def _close(a: float, b: float, tol: float) -> tuple[bool, float]:
    if math.isinf(a) or math.isinf(b) or math.isnan(a) or math.isnan(b):
        same = (a == b) or (math.isnan(a) and math.isnan(b))
        return same, 0.0 if same else math.inf
    d = abs(a - b)
    return d <= tol, d


def _compare_results(exp: Path, run: Path, rep: Report, tol: float) -> None:
    want = {tuple(r[k] for k in KEY): r for r in _read_results(exp)}
    got = {tuple(r[k] for k in KEY): r for r in _read_results(run)}
    for key in sorted(set(want) - set(got)):
        rep.fail(f"results.csv: missing row {' '.join(key)}")
    for key in sorted(set(got) - set(want)):
        rep.fail(f"results.csv: extra row {' '.join(key)}")
    shas = set()
    for key in sorted(set(want) & set(got)):
        w, g = want[key], got[key]
        if w["model_sha256"] != g["model_sha256"]:
            shas.add(w["model"])
        if w["status"] != g["status"]:
            rep.fail(f"results.csv: {' '.join(key)} status {g['status']} (expected {w['status']})")
            continue
        same, d = _close(_num(g["value"]), _num(w["value"]), tol)
        rep.max_value_diff = max(rep.max_value_diff, d if math.isfinite(d) else rep.max_value_diff)
        if not same:
            rep.fail(f"results.csv: {' '.join(key)} = {g['value']} (expected {w['value']}, diff {d:.6g})")
    for model in sorted(shas):
        rep.fail(f"results.csv: model file differs from the reference export for {model} "
                 "(model_sha256); its values are not comparable")


def _compare_locate(exp: Path, run: Path, rep: Report, tol_db: float) -> None:
    want = {r["tensor"]: r for r in _read_results(exp)}
    got = {r["tensor"]: r for r in _read_results(run)}
    if set(want) != set(got):
        rep.fail(f"{exp.name}: tensors differ ({len(set(want) ^ set(got))} not in both)")
    for t in sorted(set(want) & set(got)):
        if want[t].get("measured_after", "") != got[t].get("measured_after", ""):
            rep.fail(f"{exp.name}: {t} measured_after {got[t].get('measured_after')!r}")
        for col in ("qdq_sqnr_db", "xmodel_sqnr_db"):
            same, d = _close(_num(got[t][col]), _num(want[t][col]), tol_db)
            if math.isfinite(d):
                rep.max_db_diff = max(rep.max_db_diff, d)
            if not same:
                rep.fail(f"{exp.name}: {t} {col} = {got[t][col]} (expected {want[t][col]})")


def _compare_findings(exp: Path, run: Path, rep: Report) -> None:
    """Configuration findings carry no measured value, so they must match exactly whatever the tolerance."""
    want = [tuple(r.values()) for r in _read_results(exp)]
    got = [tuple(r.values()) for r in _read_results(run)]
    for row in want:
        if row not in got:
            rep.fail(f"findings.csv: missing {row[0]} ({row[1]}): {row[2]}")
    for row in got:
        if row not in want:
            rep.fail(f"findings.csv: extra {row[0]} ({row[1]}): {row[2]}")


def _compare_repair(exp: Path, run: Path, rep: Report, tol_db: float) -> None:
    want, got = json.loads(exp.read_text()), json.loads(run.read_text())
    for k in sorted(set(want) | set(got)):
        if k != "ranking" and want.get(k) != got.get(k):
            rep.fail(f"{exp.name}: {k} = {got.get(k)!r} (expected {want.get(k)!r})")
    wr, gr = want.get("ranking", []), got.get("ranking", [])
    w_names, g_names = [r["tensor"] for r in wr], [r["tensor"] for r in gr]
    if sorted(w_names) != sorted(g_names) or len(set(w_names)) != len(w_names):
        rep.fail(f"{exp.name}: the ranking holds different tensors")
        return
    by_name = {r["tensor"]: r for r in gr}
    for w in wr:
        g = by_name[w["tensor"]]
        for col in ("qdq_sqnr_db", "xmodel_sqnr_db"):
            same, d = _close(float(g[col]), float(w[col]), tol_db)
            if math.isfinite(d):
                rep.max_db_diff = max(rep.max_db_diff, d)
            if not same:
                rep.fail(f"{exp.name}: ranking {w['tensor']} {col} = {g[col]} (expected {w[col]})")
    if w_names != g_names:
        _compare_order(exp, want.get("rank_by", "qdq"), wr, g_names, rep, tol_db)


def _compare_order(exp: Path, rank_by: str, wr: list[dict], g_names: list[str], rep: Report, tol_db: float) -> None:
    """Accept a reordered SQNR ranking only where two tensors could trade places within the tolerance.

    Each SQNR may move by tol_db, so two tensors whose expected SQNRs are at most 2 * tol_db apart may swap.
    A "random" or "order" ranking does not depend on SQNR and must match exactly.
    """
    col = {"qdq": "qdq_sqnr_db", "xmodel": "xmodel_sqnr_db"}.get(rank_by)
    if col is None:
        rep.fail(f"{exp.name}: the ranking of tensors differs (rank_by {rank_by} must match exactly)")
        return
    pos = {t: i for i, t in enumerate(g_names)}
    sqnr = [float(w[col]) for w in wr]
    swaps = 0
    for i in range(len(wr)):
        for j in range(i + 1, len(wr)):
            if pos[wr[i]["tensor"]] < pos[wr[j]["tensor"]]:
                continue
            same, _ = _close(sqnr[i], sqnr[j], 2 * tol_db)
            if not same:
                rep.fail(f"{exp.name}: the ranking of tensors differs: {wr[j]['tensor']} now precedes "
                         f"{wr[i]['tensor']} ({col} {sqnr[j]:.6g} vs {sqnr[i]:.6g}, more than 2 x {tol_db:g} dB apart)")
                return
            swaps += 1
    rep.lines.append(f"{exp.name}: {swaps} swaps of tensors within 2 x {tol_db:g} dB accepted in the ranking")


def compare(expected_dir, run_dir, tol: float = 0.0, tol_db: float = 0.0) -> Report:
    expected_dir, run_dir = Path(expected_dir), Path(run_dir)
    rep = Report(lines=[])
    for exp in _kept(expected_dir):
        run = run_dir / exp.name
        if not run.exists():
            rep.fail(f"{exp.name}: not produced by this run")
        elif exp.name == "results.csv":
            _compare_results(exp, run, rep, tol)
        elif exp.name == "findings.csv":
            _compare_findings(exp, run, rep)
        elif exp.name.startswith("locate_"):
            _compare_locate(exp, run, rep, tol_db)
        else:
            _compare_repair(exp, run, rep, tol_db)
    rep.lines.append(f"largest difference: accuracy {rep.max_value_diff:.6g}, SQNR {rep.max_db_diff:.6g} dB")
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make", help="record expected results from one folder per experiment")
    mk.add_argument("--from", dest="src", required=True, help="folder holding one run folder per experiment")
    mk.add_argument("--to", default="expected")
    mk.add_argument("experiments", nargs="+", help="experiment folders under --from to record")
    cp = sub.add_parser("compare", help="check a run folder against an expected folder")
    cp.add_argument("expected")
    cp.add_argument("run")
    cp.add_argument("--tol", type=float, default=0.0, help="largest accepted accuracy difference")
    cp.add_argument("--tol-db", type=float, default=0.0, help="largest accepted SQNR difference (dB)")
    ab = sub.add_parser("about", help="print where the expected results come from")
    ab.add_argument("manifest")
    ab.add_argument("experiments", nargs="+")
    args = ap.parse_args(argv)
    if args.cmd == "about":
        print("\n".join(describe(args.manifest, args.experiments)))
        return 0
    if args.cmd == "make":
        source = source_version()
        for name in args.experiments:
            target = Path(args.to) / name
            if target.exists():
                for old in target.iterdir():
                    old.unlink()
            files = collect(Path(args.src) / name, target)
            print(f"{name}: {len(files)} files")
        print(f"wrote {write_manifest(args.to, args.experiments, source)}")
        return 0
    rep = compare(args.expected, args.run, args.tol, args.tol_db)
    for line in rep.lines:
        print(line)
    print("PASS" if rep.ok else f"FAIL ({rep.failures} differences)")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
