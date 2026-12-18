import csv
import importlib.util
import json
import sys
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "expected", Path(__file__).resolve().parents[1] / "scripts" / "expected.py")
expected = importlib.util.module_from_spec(_SPEC)
sys.modules["expected"] = expected  # dataclasses look their module up by name
_SPEC.loader.exec_module(expected)

FIELDS = ["model", "rule", "n_calib", "seed", "metric", "value", "status", "message", "model_sha256",
          "run_signature", "onnxruntime", "measured_at"]


def _results(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({**dict.fromkeys(FIELDS, ""), "status": "ok", "metric": "top1", "model_sha256": "aa",
                        "run_signature": "s1", "onnxruntime": "1.26.0", "measured_at": "2026-12-17T07:00:00",
                        **r})


def _run(tmp_path, name, values=(0.5, 0.25), sqnr="18.5"):
    run = tmp_path / name
    _results(run / "results.csv", [
        {"model": "m", "rule": "minmax", "n_calib": "64", "seed": "2", "value": str(values[1])},
        {"model": "m", "rule": "fp32", "n_calib": "0", "seed": "0", "value": str(values[0])},
    ])
    (run / "locate_m_minmax_n64.csv").write_text(
        f"tensor,qdq_sqnr_db,xmodel_sqnr_db,measured_after\nt1,{sqnr},3.0,\nt2,inf,40.0,Relu\n")
    (run / "repair_m.json").write_text(json.dumps({
        "model": "m", "model_sha256": "aa", "repair_signature": "r1", "rule": "minmax", "n_calib": 64,
        "ranking": [{"tensor": "t1", "qdq_sqnr_db": float(sqnr), "xmodel_sqnr_db": 3.0, "measured_after": ""}]}))
    (run / "latency.csv").write_text("label,model_path,size_mb,median_ms,p95_ms,round_medians_ms\n")
    (run / "report.md").write_text("# report\n")
    return run


def test_make_keeps_only_deterministic_files_without_timestamps(tmp_path):
    out = tmp_path / "expected" / "e1"
    files = expected.collect(_run(tmp_path, "run"), out)
    assert sorted(p.name for p in files) == ["locate_m_minmax_n64.csv", "repair_m.json", "results.csv"]
    rows = list(csv.DictReader(open(out / "results.csv")))
    assert "measured_at" not in rows[0]
    assert [r["rule"] for r in rows] == ["fp32", "minmax"]  # sorted, so reruns write identical files


def test_identical_runs_pass(tmp_path):
    exp = tmp_path / "expected"
    expected.collect(_run(tmp_path, "a"), exp)
    report = expected.compare(exp, _run(tmp_path, "b"))
    assert report.ok, report.lines
    assert report.max_value_diff == 0.0


def test_a_changed_accuracy_fails_and_reports_its_size(tmp_path):
    exp = tmp_path / "expected"
    expected.collect(_run(tmp_path, "a"), exp)
    report = expected.compare(exp, _run(tmp_path, "b", values=(0.5, 0.2525)))
    assert not report.ok
    assert abs(report.max_value_diff - 0.0025) < 1e-12
    assert any("minmax" in line and "0.25" in line for line in report.lines)


def test_a_tolerance_accepts_small_differences(tmp_path):
    exp = tmp_path / "expected"
    expected.collect(_run(tmp_path, "a"), exp)
    assert expected.compare(exp, _run(tmp_path, "b", values=(0.5, 0.2525)), tol=0.003).ok


def test_missing_and_extra_rows_fail(tmp_path):
    exp = tmp_path / "expected"
    expected.collect(_run(tmp_path, "a"), exp)
    run = _run(tmp_path, "b")
    _results(run / "results.csv", [{"model": "m", "rule": "fp32", "n_calib": "0", "seed": "0", "value": "0.5"},
                                   {"model": "m", "rule": "minmax", "n_calib": "64", "seed": "3", "value": "0.25"}])
    report = expected.compare(exp, run)
    assert not report.ok
    text = "\n".join(report.lines)
    assert "missing" in text and "extra" in text


def test_a_different_model_file_is_named_as_the_cause(tmp_path):
    exp = tmp_path / "expected"
    expected.collect(_run(tmp_path, "a"), exp)
    run = _run(tmp_path, "b")
    rows = list(csv.DictReader(open(run / "results.csv")))
    _results(run / "results.csv", [{**r, "model_sha256": "bb"} for r in rows])
    report = expected.compare(exp, run)
    assert not report.ok
    assert any("model file differs" in line for line in report.lines)


def test_sqnr_differences_use_their_own_tolerance(tmp_path):
    exp = tmp_path / "expected"
    expected.collect(_run(tmp_path, "a"), exp)
    run = _run(tmp_path, "b", sqnr="18.6")
    assert not expected.compare(exp, run).ok
    assert expected.compare(exp, run, tol_db=0.2).ok


def test_a_reordered_repair_ranking_fails(tmp_path):
    exp = tmp_path / "expected"
    expected.collect(_run(tmp_path, "a"), exp)
    run = _run(tmp_path, "b")
    plan = json.loads((run / "repair_m.json").read_text())
    plan["ranking"] = [{**plan["ranking"][0], "tensor": "t9"}]
    (run / "repair_m.json").write_text(json.dumps(plan))
    report = expected.compare(exp, run)
    assert not report.ok
    assert any("ranking" in line for line in report.lines)


def test_a_missing_file_fails(tmp_path):
    exp = tmp_path / "expected"
    expected.collect(_run(tmp_path, "a"), exp)
    run = _run(tmp_path, "b")
    (run / "repair_m.json").unlink()
    report = expected.compare(exp, run)
    assert not report.ok
    assert any("repair_m.json" in line for line in report.lines)


def test_manifest_lists_every_file_with_its_hash(tmp_path):
    exp = tmp_path / "expected"
    expected.collect(_run(tmp_path, "a"), exp / "e1")
    manifest = expected.write_manifest(exp, ["e1"], source={"commit": "abc", "src_tree": "def", "tag": "t"})
    data = json.loads(manifest.read_text())
    assert set(data["files"]) == {"e1/locate_m_minmax_n64.csv", "e1/repair_m.json", "e1/results.csv"}
    assert data["experiments"]["e1"]["source"]["commit"] == "abc"
    assert "onnxruntime" in data["experiments"]["e1"]["environment"]


def test_recording_one_experiment_keeps_the_others(tmp_path):
    exp = tmp_path / "expected"
    expected.collect(_run(tmp_path, "a"), exp / "e1")
    expected.write_manifest(exp, ["e1"], source={"commit": "abc", "src_tree": "def", "tag": "t1"})
    expected.collect(_run(tmp_path, "b"), exp / "e4b")
    data = json.loads(expected.write_manifest(exp, ["e4b"], source={"commit": "xyz", "src_tree": "def",
                                                                     "tag": "t2"}).read_text())
    assert data["experiments"]["e1"]["source"]["commit"] == "abc"
    assert data["experiments"]["e4b"]["source"]["commit"] == "xyz"
    assert "e1/results.csv" in data["files"] and "e4b/results.csv" in data["files"]


def test_describe_names_the_reference_and_what_differs_here(tmp_path):
    exp = tmp_path / "expected"
    expected.collect(_run(tmp_path, "a"), exp / "e1")
    expected.write_manifest(exp, ["e1"], source={"commit": "abc", "src_tree": "def", "tag": "t1"})
    lines = expected.describe(exp / "MANIFEST.json", ["e1"], here={"src_tree": "zzz", "onnxruntime": "1.26.0"})
    text = "\n".join(lines)
    assert "t1" in text and "abc" in text
    assert "source code differs" in text
    assert "onnxruntime differs" not in text


def _set_ranking(run, ranking, rank_by=None):
    plan = json.loads((run / "repair_m.json").read_text())
    plan["ranking"] = [{"tensor": t, "qdq_sqnr_db": q, "xmodel_sqnr_db": 3.0, "measured_after": ""}
                       for t, q in ranking]
    if rank_by is not None:
        plan["rank_by"] = rank_by
    (run / "repair_m.json").write_text(json.dumps(plan))


def _ranked_pair(tmp_path, expected_ranking, run_ranking, rank_by=None):
    exp = tmp_path / "expected"
    a = _run(tmp_path, "a")
    _set_ranking(a, expected_ranking, rank_by)
    expected.collect(a, exp)
    run = _run(tmp_path, "b")
    _set_ranking(run, run_ranking, rank_by)
    return exp, run


def test_a_swap_of_near_tied_tensors_passes_within_the_db_tolerance(tmp_path):
    # Each SQNR may move by tol_db on another machine, so two tensors less than 2 * tol_db apart may trade places.
    exp, run = _ranked_pair(tmp_path, [("t1", 18.5), ("t2", 18.6), ("t3", 30.0)],
                            [("t2", 18.55), ("t1", 18.58), ("t3", 30.0)], rank_by="qdq")
    assert not expected.compare(exp, run).ok
    assert expected.compare(exp, run, tol_db=0.1).ok


def test_a_swap_of_tensors_further_apart_than_the_tolerance_allows_fails(tmp_path):
    exp, run = _ranked_pair(tmp_path, [("t1", 10.0), ("t2", 20.0)], [("t2", 20.0), ("t1", 10.0)], rank_by="qdq")
    report = expected.compare(exp, run, tol_db=1.0)
    assert not report.ok
    assert any("ranking" in line and "t1" in line and "t2" in line for line in report.lines)


def test_a_swap_still_checks_each_tensors_sqnr(tmp_path):
    exp, run = _ranked_pair(tmp_path, [("t1", 18.5), ("t2", 18.6)], [("t2", 18.6), ("t1", 19.5)], rank_by="qdq")
    report = expected.compare(exp, run, tol_db=0.1)
    assert not report.ok
    assert any("t1 qdq_sqnr_db" in line for line in report.lines)


def test_a_random_ranking_must_match_exactly_whatever_the_tolerance(tmp_path):
    exp, run = _ranked_pair(tmp_path, [("t1", 18.5), ("t2", 18.6)], [("t2", 18.6), ("t1", 18.5)], rank_by="random")
    assert not expected.compare(exp, run, tol_db=1.0).ok


def test_findings_are_kept_and_compared_exactly(tmp_path):
    a = _run(tmp_path, "a")
    (a / "findings.csv").write_text("code,severity,message\nSINGLE_DRAW,warning,one draw\n")
    exp = tmp_path / "expected"
    expected.collect(a, exp)
    assert (exp / "findings.csv").exists()
    b = _run(tmp_path, "b")
    (b / "findings.csv").write_text("code,severity,message\nSINGLE_DRAW,warning,one draw\n")
    assert expected.compare(exp, b).ok
    (b / "findings.csv").write_text("code,severity,message\n")
    report = expected.compare(exp, b, tol=1.0, tol_db=10.0)
    assert not report.ok
    assert any("findings.csv" in line and "SINGLE_DRAW" in line for line in report.lines)
