import csv
from pathlib import Path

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


def test_changed_metric_is_measured_again_and_reported(tmp_path, tiny_model, tiny_data):
    cfg = _config(tmp_path, tiny_model, tiny_data, rules=["minmax"], seeds=[1, 2])
    main(["run", "--config", str(cfg)])
    cfg = _config(tmp_path, tiny_model, tiny_data, rules=["minmax"], seeds=[1, 2], metric="retrieval_map")
    main(["run", "--config", str(cfg)])
    rows = list(csv.DictReader(open(tmp_path / "out" / "results.csv")))
    assert len(rows) == 6  # fp32 + 2 draws, measured again under the new metric
    report = (tmp_path / "out" / "report.md").read_text()
    assert "retrieval_map" in report


def test_check_flags_pool_smaller_than_calibration_size(tmp_path, tiny_model, tiny_data, capsys):
    cfg = _config(tmp_path, tiny_model, tiny_data, n_calib=[150])
    assert main(["check", "--config", str(cfg)]) == 1
    assert "CALIB_POOL_TOO_SMALL" in capsys.readouterr().out


def _two_input_model(path):
    import onnx
    from onnx import TensorProto, helper

    a = helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 2])
    b = helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 2])
    c = helper.make_tensor_value_info("c", TensorProto.FLOAT, [1, 2])
    g = helper.make_graph([helper.make_node("Add", ["a", "b"], ["c"])], "two", [a, b], [c])
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), str(path))
    return path


def test_bad_model_fails_cleanly_before_any_measurement(tmp_path, tiny_model, tiny_data, capsys):
    bad = _two_input_model(tmp_path / "two.onnx")
    cfg = _config(tmp_path, tiny_model, tiny_data,
                  models=[{"name": "tiny", "path": str(tiny_model)}, {"name": "two", "path": str(bad)}])
    assert main(["run", "--config", str(cfg)]) == 2
    assert "two" in capsys.readouterr().err
    assert not (tmp_path / "out" / "results.csv").exists()


def test_bench_shape_fills_dynamic_dims_from_data(tmp_path, tiny_model, tiny_data):
    import onnx

    from int8audit.cli import _bench_shape
    from int8audit.data import ArrayDataset

    m = onnx.load(str(tiny_model))
    dims = m.graph.input[0].type.tensor_type.shape.dim
    dims[2].dim_param, dims[3].dim_param = "h", "w"
    path = tmp_path / "dyn.onnx"
    onnx.save(m, str(path))
    x, y = tiny_data
    assert _bench_shape(path, ArrayDataset(x, y)) == (1, 3, 16, 16)


def test_report_shows_fp32_drop_metric_and_meaning(tmp_path, tiny_model, tiny_data):
    cfg = _config(tmp_path, tiny_model, tiny_data, rules=["minmax"], n_calib=[32, 64])
    main(["run", "--config", str(cfg)])
    report = (tmp_path / "out" / "report.md").read_text()
    assert "Metric: top1" in report and "FP32" in report and "Drop" in report
    assert "calibration draw-to-draw noise only" in report
    assert "MISMATCHED_N" not in report  # sizes are never compared with each other


def test_locate_samples_are_a_random_eval_subset(tmp_path, tiny_model, tiny_data):
    from int8audit.cli import _locate_indices, _setup

    cfg = load_config(_config(tmp_path, tiny_model, tiny_data))
    _, calib, evaluator = _setup(cfg)
    idx = _locate_indices(cfg, evaluator.indices, 20)
    assert set(idx) <= set(evaluator.indices) and not set(idx) & set(calib)
    assert list(idx) != list(evaluator.indices[:20])


def test_interrupted_quantization_leaves_no_cached_model(tmp_path, tiny_model, tiny_data, monkeypatch):
    import int8audit.cli as cli

    cfg = load_config(_config(tmp_path, tiny_model, tiny_data))
    ds, calib, _ = cli._setup(cfg)

    def half_written(fp32, out, reader, rule, **kw):
        Path(out).write_bytes(b"partial")
        raise RuntimeError("killed")

    monkeypatch.setattr(cli, "quantize", half_written)
    with pytest.raises(RuntimeError):
        cli._quantize_one(cfg, ds, calib, cfg.models[0], "minmax", 32, 1)
    assert not list((tmp_path / "out" / "models").glob("*.onnx"))


def test_comparison_labels_name_the_calibration_size(tmp_path, tiny_model, tiny_data):
    cfg = _config(tmp_path, tiny_model, tiny_data, n_calib=[32, 64])
    main(["noise", "--config", str(cfg)])
    main(["report", "--config", str(cfg)])
    comps = (tmp_path / "out" / "report.md").read_text().split("## Comparisons")[1].split("## Configuration")[0]
    assert "tiny minmax N=32" in comps and "tiny minmax N=64" in comps
    # every comparison the report makes is within one size, so the mixed-size warning does not apply
    assert "MISMATCHED_N" not in (tmp_path / "out" / "report.md").read_text()


def test_out_option_overrides_the_configured_folder(tmp_path, tiny_model, tiny_data):
    cfg = _config(tmp_path, tiny_model, tiny_data, rules=["minmax"], seeds=[1])
    elsewhere = tmp_path / "verify" / "run"
    assert main(["noise", "--config", str(cfg), "--out", str(elsewhere)]) == 0
    assert (elsewhere / "results.csv").exists()
    assert not (tmp_path / "out" / "results.csv").exists()


def _findings(path):
    return [(r["code"], r["severity"]) for r in csv.DictReader(open(path))]


def test_check_writes_its_findings_to_a_csv(tmp_path, tiny_model, tiny_data):
    cfg = _config(tmp_path, tiny_model, tiny_data, rules=["minmax", "entropy_default"], n_calib=[64, 128], seeds=[1])
    assert main(["check", "--config", str(cfg)]) == 1  # the pool of 100 cannot hold 128 samples
    assert sorted(_findings(tmp_path / "out" / "findings.csv")) == [
        ("CALIB_POOL_TOO_SMALL", "error"), ("DRAWS_OVERLAP", "warning"),
        ("ENTROPY_SINGLE_THRESHOLD", "warning"), ("SINGLE_DRAW", "warning")]


def test_check_without_findings_writes_a_csv_with_only_the_header(tmp_path, tiny_model, tiny_data):
    cfg = _config(tmp_path, tiny_model, tiny_data, rules=["minmax"], n_calib=[32], seeds=[1, 2])
    assert main(["check", "--config", str(cfg)]) == 0
    assert (tmp_path / "out" / "findings.csv").read_text() == "code,severity,message\n"
