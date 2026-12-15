import csv

import numpy as np
import pytest
import yaml

from int8audit.cli import main
from int8audit.config import load_config


def _config(tmp_path, tiny_model, tiny_data, **over):
    x, y = tiny_data
    np.savez(tmp_path / "data.npz", x=x, y=y)
    cfg = {"models": [{"name": "tiny", "path": str(tiny_model)}],
           "data": {"kind": "npz", "path": "data.npz"},
           "split": {"pool_size": 100, "seed": 0},
           "rules": ["minmax", "entropy_default"], "n_calib": [32], "seeds": [1, 2],
           "metric": "top1", "out": "out",
           "latency": {"threads": 1, "rounds": 2, "iters": 3, "warmup": 1}}
    cfg.update(over)
    path = tmp_path / "audit.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_check_reports_entropy_finding(tmp_path, tiny_model, tiny_data, capsys):
    assert main(["check", "--config", str(_config(tmp_path, tiny_model, tiny_data))]) == 0
    assert "ENTROPY_SINGLE_THRESHOLD" in capsys.readouterr().out


def test_run_writes_report_and_is_resumable(tmp_path, tiny_model, tiny_data):
    cfg = _config(tmp_path, tiny_model, tiny_data)
    assert main(["run", "--config", str(cfg)]) == 0
    report = (tmp_path / "out" / "report.md").read_text()
    assert "## Comparisons" in report and "ENTROPY_SINGLE_THRESHOLD" in report
    results = tmp_path / "out" / "results.csv"
    n_rows = len(list(csv.DictReader(open(results))))
    assert n_rows == 1 + 2 * 2  # fp32 + two rules x two seeds
    assert main(["run", "--config", str(cfg)]) == 0
    assert len(list(csv.DictReader(open(results)))) == n_rows


def test_overwrite_starts_fresh(tmp_path, tiny_model, tiny_data):
    cfg = _config(tmp_path, tiny_model, tiny_data, rules=["minmax"], seeds=[1])
    main(["noise", "--config", str(cfg)])
    main(["noise", "--config", str(cfg), "--overwrite"])
    assert len(list(csv.DictReader(open(tmp_path / "out" / "results.csv")))) == 2


def test_unknown_key_is_named(tmp_path, tiny_model, tiny_data):
    with pytest.raises(ValueError, match="foo"):
        load_config(_config(tmp_path, tiny_model, tiny_data, foo=1))


def test_unknown_rule_is_named(tmp_path, tiny_model, tiny_data):
    with pytest.raises(ValueError, match="nope"):
        load_config(_config(tmp_path, tiny_model, tiny_data, rules=["nope"]))


def test_changed_model_file_is_measured_again(tmp_path, tiny_model, tiny_model_fixed_batch, tiny_data):
    cfg = _config(tmp_path, tiny_model, tiny_data, rules=["minmax"], seeds=[1])
    main(["noise", "--config", str(cfg)])
    tiny_model.write_bytes(tiny_model_fixed_batch.read_bytes())  # same path, different file
    main(["noise", "--config", str(cfg)])
    rows = list(csv.DictReader(open(tmp_path / "out" / "results.csv")))
    assert len(rows) == 4 and len({r["model_sha256"] for r in rows}) == 2
    main(["report", "--config", str(cfg)])
    report = (tmp_path / "out" / "report.md").read_text()
    assert "| tiny | minmax | 32 | 1 |" in report  # only the current file's single draw is reported


def test_eval_limit_caps_the_evaluation_set(tmp_path, tiny_model, tiny_data):
    from int8audit.cli import _setup

    cfg = load_config(_config(tmp_path, tiny_model, tiny_data, eval_limit=20))
    _, calib, evaluator = _setup(cfg)
    assert len(evaluator.indices) == 20 and len(calib) == 100


def test_eval_limit_is_a_random_subset_not_a_prefix(tmp_path, tiny_model, tiny_data):
    from int8audit.calibrate import split_pool
    from int8audit.cli import _setup

    cfg = load_config(_config(tmp_path, tiny_model, tiny_data, eval_limit=20))
    _, _, evaluator = _setup(cfg)
    _, full_eval = split_pool(200, 100, 0)
    assert set(evaluator.indices) <= set(full_eval)
    # a sorted prefix would cover only the first classes
    assert list(evaluator.indices) != list(full_eval[:20])
