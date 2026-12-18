"""End to end: verify.sh records expected results, passes on a rerun, and fails when a value changes."""
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _repo(tmp_path, tiny_model, tiny_data):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "configs").mkdir()
    (repo / "models").mkdir()
    shutil.copy(ROOT / "verify.sh", repo / "verify.sh")
    shutil.copy(ROOT / "scripts" / "expected.py", repo / "scripts" / "expected.py")
    shutil.copy(tiny_model, repo / "models" / "tiny.onnx")
    x, y = tiny_data
    np.savez(repo / "data.npz", x=x, y=y)
    cfg = {"models": [{"name": "tiny", "path": "../models/tiny.onnx"}],
           "data": {"kind": "npz", "path": "../data.npz"}, "split": {"pool_size": 100, "seed": 0},
           "rules": ["minmax", "percentile99.99"], "n_calib": [32], "seeds": [1, 2], "metric": "top1",
           "out": "../runs/quickstart"}
    (repo / "configs" / "quickstart.yaml").write_text(yaml.safe_dump(cfg))
    (repo / "src").mkdir()
    (repo / "src" / "placeholder").write_text("x\n")
    for args in (["init", "-q"], ["add", "-A"],
                 ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init"]):
        subprocess.run(["git", *args], cwd=repo, check=True)
    return repo


def _verify(repo, *args):
    bindir = Path(sys.executable).parent
    env = {"PATH": f"{bindir}:/usr/bin:/bin", "INT8AUDIT": str(bindir / "int8audit"), "PYTHON": sys.executable}
    return subprocess.run(["bash", "verify.sh", *args], cwd=repo, env=env, capture_output=True, text=True)


def test_record_then_verify_passes_and_a_changed_value_fails(tmp_path, tiny_model, tiny_data):
    repo = _repo(tmp_path, tiny_model, tiny_data)
    rec = _verify(repo, "--record", "quickstart")
    assert rec.returncode == 0, rec.stdout + rec.stderr
    assert (repo / "expected" / "quickstart" / "results.csv").exists()
    assert (repo / "expected" / "MANIFEST.json").exists()

    ok = _verify(repo, "quickstart")
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "verify.sh: PASS" in ok.stdout

    path = repo / "expected" / "quickstart" / "results.csv"
    rows = list(csv.DictReader(open(path)))
    rows[-1]["value"] = str(float(rows[-1]["value"]) + 0.01)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    bad = _verify(repo, "quickstart")
    assert bad.returncode == 1
    assert "verify.sh: FAIL (quickstart)" in bad.stdout


def test_record_refuses_uncommitted_changes(tmp_path, tiny_model, tiny_data):
    repo = _repo(tmp_path, tiny_model, tiny_data)
    (repo / "configs" / "quickstart.yaml").write_text("changed: true\n")
    rec = _verify(repo, "--record", "quickstart")
    assert rec.returncode == 2
    assert "commit the changes" in rec.stderr


def test_clean_removes_the_quantized_models_but_keeps_the_results(tmp_path, tiny_model, tiny_data):
    repo = _repo(tmp_path, tiny_model, tiny_data)
    assert _verify(repo, "--record", "quickstart").returncode == 0
    assert (repo / "runs" / "expected_src" / "quickstart" / "models").is_dir()
    ok = _verify(repo, "--clean", "quickstart")
    assert ok.returncode == 0, ok.stdout + ok.stderr
    out = repo / "runs" / "verify" / "quickstart"
    assert (out / "results.csv").exists() and not (out / "models").exists()


def test_the_retrieval_repair_example_is_a_known_name(tmp_path, tiny_model, tiny_data):
    repo = _repo(tmp_path, tiny_model, tiny_data)
    res = _verify(repo, "e4c")
    assert "unknown argument" not in res.stderr
    assert "MANIFEST.json is missing" in res.stderr


def test_every_configuration_named_in_verify_sh_exists():
    import re
    text = (ROOT / "verify.sh").read_text()
    paths = re.findall(r"echo (configs/\S+\.yaml)", text)
    assert "configs/e4c_repair_retrieval.yaml" in paths
    assert [p for p in paths if not (ROOT / p).is_file()] == []


def test_the_configuration_trap_example_is_a_known_name(tmp_path, tiny_model, tiny_data):
    repo = _repo(tmp_path, tiny_model, tiny_data)
    res = _verify(repo, "e5")
    assert "unknown argument" not in res.stderr
    assert "MANIFEST.json is missing" in res.stderr
