import csv
import json

import pytest
from test_cli import _config

from int8audit.cli import main
from int8audit.config import load_config

REPAIR = {"threshold": 0.02, "steps": [1, 2, "all"], "rank_by": "qdq", "locate_images": 16}


def _rows(tmp_path):
    return list(csv.DictReader(open(tmp_path / "out" / "results.csv")))


def _repair_config(tmp_path, tiny_model, tiny_data, **over):
    over.setdefault("rules", ["minmax"])
    over.setdefault("repair", REPAIR)
    return _config(tmp_path, tiny_model, tiny_data, **over)


def test_repair_measures_every_step_for_every_seed(tmp_path, tiny_model, tiny_data):
    cfg = _repair_config(tmp_path, tiny_model, tiny_data)
    assert main(["repair", "--config", str(cfg)]) == 0
    rows = [r for r in _rows(tmp_path) if "+keep" in r["rule"]]
    plan = json.loads((tmp_path / "out" / "repair_tiny.json").read_text())
    n_act = len(plan["ranking"])
    steps = sorted({0, 1, 2, n_act})
    assert sorted({int(r["rule"].split("+keep")[1]) for r in rows}) == steps
    assert len(rows) == len(steps) * 2  # two seeds
    assert all(r["status"] == "ok" for r in rows)
    assert plan["rank_by"] == "qdq" and plan["rule"] == "minmax" and plan["n_calib"] == 32
    assert {"tensor", "qdq_sqnr_db", "xmodel_sqnr_db"} <= set(plan["ranking"][0])


def test_repair_keeping_everything_recovers_fp32(tmp_path, tiny_model, tiny_data):
    cfg = _repair_config(tmp_path, tiny_model, tiny_data)
    main(["repair", "--config", str(cfg)])
    rows = _rows(tmp_path)
    fp32 = [float(r["value"]) for r in rows if r["rule"] == "fp32"]
    n_act = len(json.loads((tmp_path / "out" / "repair_tiny.json").read_text())["ranking"])
    full = [float(r["value"]) for r in rows if r["rule"] == f"minmax+keep{n_act}"]
    assert fp32 == [1.0]
    assert min(full) >= 0.98


def test_repair_rerun_and_threshold_change_measure_nothing_new(tmp_path, tiny_model, tiny_data):
    cfg = _repair_config(tmp_path, tiny_model, tiny_data)
    main(["repair", "--config", str(cfg)])
    n = len(_rows(tmp_path))
    main(["repair", "--config", str(cfg)])
    assert len(_rows(tmp_path)) == n
    cfg = _repair_config(tmp_path, tiny_model, tiny_data, repair={**REPAIR, "threshold": 0.5})
    main(["repair", "--config", str(cfg)])
    assert len(_rows(tmp_path)) == n


def test_repair_new_ranking_is_measured_again(tmp_path, tiny_model, tiny_data):
    main(["repair", "--config", str(_repair_config(tmp_path, tiny_model, tiny_data))])
    n = len(_rows(tmp_path))
    cfg = _repair_config(tmp_path, tiny_model, tiny_data, repair={**REPAIR, "rank_by": "random"})
    main(["repair", "--config", str(cfg)])
    assert len(_rows(tmp_path)) > n
    assert json.loads((tmp_path / "out" / "repair_tiny.json").read_text())["rank_by"] == "random"


def test_repair_failed_step_is_recorded_and_others_continue(tmp_path, tiny_model, tiny_data, monkeypatch):
    import int8audit.cli as cli

    real = cli.keep_fp32

    def flaky(src, tensors, out):
        if len(tensors) == 2:
            raise RuntimeError("boom")
        return real(src, tensors, out)

    monkeypatch.setattr(cli, "keep_fp32", flaky)
    assert main(["repair", "--config", str(_repair_config(tmp_path, tiny_model, tiny_data))]) == 0
    rows = [r for r in _rows(tmp_path) if "+keep" in r["rule"]]
    failed = [r for r in rows if r["status"] == "failed"]
    assert {r["rule"] for r in failed} == {"minmax+keep2"} and "boom" in failed[0]["message"]
    assert sum(r["status"] == "ok" for r in rows) == len(rows) - 2


def test_report_has_repair_section_and_keeps_hybrids_out_of_results(tmp_path, tiny_model, tiny_data):
    cfg = _repair_config(tmp_path, tiny_model, tiny_data, rules=["minmax", "percentile99.99"])
    main(["noise", "--config", str(cfg)])
    main(["repair", "--config", str(cfg)])
    assert main(["report", "--config", str(cfg)]) == 0
    report = (tmp_path / "out" / "report.md").read_text()
    results = report.split("## Results")[1].split("## Comparisons")[0]
    assert "+keep" not in results
    repair = report.split("## Repair")[1]
    assert "Threshold: 0.0200" in repair and "Chosen:" in repair
    assert "| 0 |" in repair


def test_report_says_when_no_step_meets_the_threshold(tmp_path, tiny_model, tiny_data):
    cfg = _repair_config(tmp_path, tiny_model, tiny_data, repair={**REPAIR, "threshold": -1.0})
    main(["repair", "--config", str(cfg)])
    main(["report", "--config", str(cfg)])
    assert "Chosen: none" in (tmp_path / "out" / "report.md").read_text()


def test_repair_without_repair_block_is_an_error(tmp_path, tiny_model, tiny_data, capsys):
    cfg = _config(tmp_path, tiny_model, tiny_data)
    assert main(["repair", "--config", str(cfg)]) == 2
    assert "repair" in capsys.readouterr().err


@pytest.mark.parametrize("block, match", [
    ({"steps": [1]}, "threshold"),
    ({"threshold": 0.01, "rank_by": "best"}, "rank_by"),
    ({"threshold": 0.01, "steps": [0]}, "positive"),
    ({"threshold": 0.01, "budget": 3}, "unknown repair key"),
    ({"threshold": 0.01, "fold_weights": "yes"}, "fold_weights must be true or false"),
])
def test_bad_repair_block_is_named(tmp_path, tiny_model, tiny_data, block, match):
    with pytest.raises(ValueError, match=match):
        load_config(_config(tmp_path, tiny_model, tiny_data, repair=block))


def test_bench_includes_repair_hybrids_with_readable_labels(tmp_path, tiny_model, tiny_data):
    cfg = _repair_config(tmp_path, tiny_model, tiny_data)
    main(["repair", "--config", str(cfg)])
    assert main(["bench", "--config", str(cfg)]) == 0
    rows = list(csv.DictReader(open(tmp_path / "out" / "latency.csv")))
    labels = [r["label"] for r in rows]
    assert "tiny FP32" in labels and "tiny INT8 minmax N=32 seed=1" in labels
    assert any(lab.startswith("tiny INT8 minmax+keep1 ") for lab in labels)
    main(["report", "--config", str(cfg)])
    latency = (tmp_path / "out" / "report.md").read_text().split("## Latency")[1]
    assert "tiny FP32" in latency and "Size (MB)" in latency and ".onnx" not in latency


def test_ranking_covers_every_quantized_activation_including_the_output(tmp_path, tiny_model, tiny_data):
    from int8audit.repair import quantized_activations

    main(["repair", "--config", str(_repair_config(tmp_path, tiny_model, tiny_data))])
    plan = json.loads((tmp_path / "out" / "repair_tiny.json").read_text())
    base = next((tmp_path / "out" / "models").glob("*_s1_keepact.onnx"))
    assert len(plan["ranking"]) == len(quantized_activations(base))


def test_changing_n_calib_gets_a_new_ranking_and_separate_rows(tmp_path, tiny_model, tiny_data):
    main(["repair", "--config", str(_repair_config(tmp_path, tiny_model, tiny_data, n_calib=[8]))])
    cfg32 = _repair_config(tmp_path, tiny_model, tiny_data, n_calib=[32])
    main(["repair", "--config", str(cfg32)])
    assert json.loads((tmp_path / "out" / "repair_tiny.json").read_text())["n_calib"] == 32
    cfg8 = _repair_config(tmp_path, tiny_model, tiny_data, n_calib=[8])
    main(["repair", "--config", str(cfg8)])
    main(["report", "--config", str(cfg8)])
    rows = {(r["rule"], r["seed"]): r["value"] for r in _rows(tmp_path)
            if "+keep" in r["rule"] and r["n_calib"] == "8"}
    repair = (tmp_path / "out" / "report.md").read_text().split("## Repair")[1].split("## Latency")[0]
    assert "N=8" in repair
    v0 = sorted(float(v) for (rule, _), v in rows.items() if rule == "minmax+keep0")
    assert f"{sum(v0) / len(v0):.4f}" in repair


def test_bench_ignores_hybrids_of_an_older_model_file(tmp_path, tiny_model, tiny_model_fixed_batch, tiny_data):
    cfg = _repair_config(tmp_path, tiny_model, tiny_data)
    main(["repair", "--config", str(cfg)])
    cfg = _repair_config(tmp_path, tiny_model, tiny_data,
                         models=[{"name": "tiny", "path": str(tiny_model_fixed_batch)}])
    main(["bench", "--config", str(cfg)])
    labels = [r["label"] for r in csv.DictReader(open(tmp_path / "out" / "latency.csv"))]
    assert not [lab for lab in labels if "+keep" in lab]


def test_report_names_the_ranking_its_rows_came_from(tmp_path, tiny_model, tiny_data):
    qdq = _repair_config(tmp_path, tiny_model, tiny_data)
    main(["repair", "--config", str(qdq)])
    rnd = _repair_config(tmp_path, tiny_model, tiny_data, repair={**REPAIR, "rank_by": "random"})
    main(["repair", "--config", str(rnd)])
    qdq = _repair_config(tmp_path, tiny_model, tiny_data)
    main(["report", "--config", str(qdq)])
    assert "ranked by random" not in (tmp_path / "out" / "report.md").read_text()


def test_one_model_failing_to_rank_does_not_stop_the_others(tmp_path, tiny_model, tiny_data, monkeypatch):
    import int8audit.cli as cli

    real = cli.tensor_errors
    calls = []

    def first_fails(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("cannot rank")
        return real(*a, **k)

    monkeypatch.setattr(cli, "tensor_errors", first_fails)
    cfg = _repair_config(tmp_path, tiny_model, tiny_data,
                         models=[{"name": "a", "path": str(tiny_model)}, {"name": "b", "path": str(tiny_model)}])
    assert main(["repair", "--config", str(cfg)]) == 1
    assert {r["model"] for r in _rows(tmp_path) if "+keep" in r["rule"]} == {"b"}


def test_bench_times_the_repair_starting_point(tmp_path, tiny_model, tiny_data):
    cfg = _repair_config(tmp_path, tiny_model, tiny_data)
    main(["repair", "--config", str(cfg)])
    main(["bench", "--config", str(cfg)])
    labels = [r["label"] for r in csv.DictReader(open(tmp_path / "out" / "latency.csv"))]
    assert any(lab.startswith("tiny INT8 minmax+keep0 ") for lab in labels)


def test_ranking_says_which_tensors_were_measured_after_their_relu(tmp_path, tiny_model, tiny_data):
    main(["repair", "--config", str(_repair_config(tmp_path, tiny_model, tiny_data))])
    plan = json.loads((tmp_path / "out" / "repair_tiny.json").read_text())
    after = {t["tensor"]: t["measured_after"] for t in plan["ranking"]}
    assert after["c1"] == "Relu" and after["c2"] == "Relu" and after["r1"] == ""


def test_a_new_sqnr_measurement_gets_a_new_ranking(tmp_path, tiny_model, tiny_data, monkeypatch):
    import int8audit.cli as cli
    import int8audit.locate as locate
    cfg = load_config(_repair_config(tmp_path, tiny_model, tiny_data))
    before = cli._repair_signature(cfg)
    monkeypatch.setattr(locate, "MEASURE_VERSION", locate.MEASURE_VERSION + 1)
    assert cli._repair_signature(cfg) != before


def _dq_count(path):
    import onnx
    return sum(n.op_type == "DequantizeLinear" for n in onnx.load(str(path)).graph.node)


def test_hybrids_store_the_weights_of_their_fp32_nodes_in_fp32(tmp_path, tiny_model, tiny_data):
    main(["repair", "--config", str(_repair_config(tmp_path, tiny_model, tiny_data))])
    n_act = len(json.loads((tmp_path / "out" / "repair_tiny.json").read_text())["ranking"])
    full = next((tmp_path / "out" / "models").glob(f"*_keep{n_act}.onnx"))
    assert _dq_count(full) == 0  # no activation pair is left, and every weight was folded


def test_fold_weights_false_keeps_int8_weights_and_measures_separately(tmp_path, tiny_model, tiny_data):
    main(["repair", "--config", str(_repair_config(tmp_path, tiny_model, tiny_data))])
    n = len(_rows(tmp_path))
    cfg = _repair_config(tmp_path, tiny_model, tiny_data, repair={**REPAIR, "fold_weights": False})
    main(["repair", "--config", str(cfg)])
    assert len(_rows(tmp_path)) > n  # a different hybrid, so different rows
    n_act = len(json.loads((tmp_path / "out" / "repair_tiny.json").read_text())["ranking"])
    unfolded = [p for p in (tmp_path / "out" / "models").glob(f"*_keep{n_act}.onnx") if _dq_count(p) > 0]
    assert len(unfolded) == 2  # one per seed


def test_locate_csv_has_the_measured_after_column(tmp_path, tiny_model, tiny_data):
    cfg = _repair_config(tmp_path, tiny_model, tiny_data)
    assert main(["locate", "--config", str(cfg)]) == 0
    rows = list(csv.DictReader(open(tmp_path / "out" / "locate_tiny_minmax_n32.csv")))
    assert rows and "measured_after" in rows[0]
