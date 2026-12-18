import hashlib

from int8audit.audit_config import Finding
from int8audit.bench import Latency
from int8audit.noise import Comparison, NoiseResult
from int8audit.provenance import ResultsTable, environment, fingerprint
from int8audit.report import write_report


def test_fingerprint_sha256(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"int8audit")
    fp = fingerprint(p)
    assert fp["sha256"] == hashlib.sha256(b"int8audit").hexdigest() and fp["size"] == 9


def test_environment_has_versions():
    env = environment()
    assert {"python", "numpy", "onnx", "onnxruntime", "machine"} <= set(env)


def test_results_table_done_keys(tmp_path):
    t = ResultsTable(tmp_path / "results.csv")
    t.append(model="m", rule="minmax", n_calib=256, seed=1, metric="top1", value=0.5, status="ok", message="",
             model_sha256="x", run_signature="s")
    t.append(model="m", rule="minmax", n_calib=256, seed=2, metric="top1", value=0.6, status="ok", message="",
             model_sha256="x", run_signature="s")
    assert t.done_keys() == {("m", "minmax", 256, 1, "s"), ("m", "minmax", 256, 2, "s")}


def test_write_report_sections(tmp_path):
    res = [NoiseResult("m", "minmax", 256, [1, 2], [0.5, 0.6], {})]
    comps = [("m minmax", "m percentile99.99", Comparison(0.01, 0.02, "within noise", True))]
    finds = [Finding("ENTROPY_SINGLE_THRESHOLD", "warning", "entropy equals minmax")]
    lats = {"m.onnx": Latency(1.0, 1.5, [1.0, 1.1])}
    path = write_report(tmp_path, res, comps, finds, lats, environment())
    text = path.read_text()
    for h in ["## Environment", "## Results", "## Comparisons", "## Configuration findings", "## Latency"]:
        assert h in text
    assert "ENTROPY_SINGLE_THRESHOLD" in text and "within noise" in text


def test_failed_rows_are_not_done(tmp_path):
    t = ResultsTable(tmp_path / "results.csv")
    t.append(model="m", rule="minmax", n_calib=256, seed=1, metric="top1", value=float("nan"), status="failed",
             message="boom", model_sha256="x", run_signature="s")
    assert t.done_keys("x") == set()


def test_comparisons_show_the_paired_verdict(tmp_path):
    res = [NoiseResult("m", "minmax", 256, [1, 2], [0.5, 0.6], {})]
    comps = [("a", "b", Comparison(0.01, 0.02, "within noise", False, "a>b", 0.004))]
    text = write_report(tmp_path, res, comps, [], {}, environment()).read_text()
    assert "Paired verdict" in text and "| a>b |" in text


def test_a_repair_step_within_two_sd_of_the_threshold_is_borderline(tmp_path):
    steps = [(0, NoiseResult("m", "minmax", 256, [1, 2], [0.80, 0.80], {}), 1.0),
             (64, NoiseResult("m", "minmax", 256, [1, 2, 3], [0.88997, 0.89, 0.88994], {}), 2.0),
             (128, NoiseResult("m", "minmax", 256, [1, 2], [0.8946, 0.8946], {}), 3.0)]
    sec = {"model": "m", "rule": "minmax", "n_calib": 256, "rank_by": "qdq", "threshold": 0.01, "chosen": 128,
           "total": 128, "fp32": 0.9, "steps": steps}
    text = write_report(tmp_path, [], [], [], {}, environment(), repair=[sec]).read_text()
    rows = {line.split("|")[1].strip(): line.split("|")[-2].strip() for line in text.splitlines()
            if line.startswith("| ") and line.split("|")[1].strip().isdigit()}
    assert rows["0"] == "no" and rows["128"] == "yes"
    assert rows["64"] == "no, borderline"
