import json

import pytest

import trialnoise
from trialnoise import cli
from trialnoise._evalnoise.data import DataError
from trialnoise.adapters import from_inspect, from_lm_eval


def _inspect_log(path, model="openai/m", run="run1", task="t", samples=None, status="success"):
    samples = samples or [
        {"id": 1, "epoch": 1, "scores": {"match": {"value": "C"}}},
        {"id": 1, "epoch": 2, "scores": {"match": {"value": "I"}}},
        {"id": "b", "epoch": 1, "scores": {"match": {"value": 0.5}}},
        {"id": "c", "epoch": 1, "error": {"message": "boom"}},
    ]
    log = {
        "version": 2,
        "status": status,
        "eval": {"task": task, "model": model, "run_id": run},
        "samples": samples,
    }
    path.write_text(json.dumps(log), encoding="utf-8")
    return path


def test_inspect_json(tmp_path):
    df = from_inspect(
        [
            _inspect_log(tmp_path / "a.json"),
            _inspect_log(tmp_path / "b.json", model="x/y", run="r2"),
        ]
    )
    assert len(df) == 6  # errored sample skipped
    assert df.attrs["skipped_errored"] == 2
    first = df[(df["arm"] == "openai/m") & (df["item"] == "1")]
    assert first["score"].tolist() == [1.0, 0.0]
    assert first["repeat"].tolist() == [0, 1]
    assert set(df["run"]) == {"run1", "r2"}


def test_inspect_errors(tmp_path):
    with pytest.raises(DataError, match="binary .eval"):
        from_inspect([tmp_path / "x.eval"])
    bad = _inspect_log(tmp_path / "s.json", status="error")
    with pytest.raises(DataError, match="status"):
        from_inspect([bad])
    two = _inspect_log(
        tmp_path / "two.json",
        samples=[{"id": 1, "epoch": 1, "scores": {"a": {"value": 1}, "b": {"value": 0}}}],
    )
    with pytest.raises(DataError, match="several scorers"):
        from_inspect([two])
    assert from_inspect([two], scorer="b")["score"].tolist() == [0.0]
    dict_score = _inspect_log(
        tmp_path / "d.json",
        samples=[{"id": 1, "epoch": 1, "scores": {"s": {"value": {"acc": 1, "f1": 0.5}}}}],
    )
    with pytest.raises(DataError, match="pick a metric"):
        from_inspect([dict_score])
    assert from_inspect([dict_score], metric="f1")["score"].tolist() == [0.5]
    weird = _inspect_log(
        tmp_path / "w.json", samples=[{"id": 1, "epoch": 1, "scores": {"s": {"value": "maybe"}}}]
    )
    with pytest.raises(DataError, match="cannot read"):
        from_inspect([weird])


def _samples(path, docs):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(d) + "\n" for d in docs), encoding="utf-8")
    return path


def test_lm_eval(tmp_path):
    docs = [
        {"doc_id": i, "filter": "none", "metrics": ["acc"], "acc": float(i % 2)} for i in range(4)
    ]
    p = _samples(tmp_path / "model__x" / "samples_arc_easy_2026-10-01T10-00-00.123.jsonl", docs)
    df = from_lm_eval([p])
    assert df["item"].tolist() == ["arc_easy/0", "arc_easy/1", "arc_easy/2", "arc_easy/3"]
    assert set(df["arm"]) == {"model__x"}
    assert set(df["run"]) == {"2026-10-01T10-00-00.123"}
    assert df["score"].tolist() == [0.0, 1.0, 0.0, 1.0]


def test_lm_eval_errors(tmp_path):
    with pytest.raises(DataError, match="samples_<task>_<date>"):
        from_lm_eval([_samples(tmp_path / "results.jsonl", [])])
    two_filters = [
        {"doc_id": 0, "filter": "a", "metrics": ["em"], "em": 1},
        {"doc_id": 0, "filter": "b", "metrics": ["em"], "em": 0},
    ]
    p = _samples(tmp_path / "m" / "samples_gsm_2026-10-01T10-00-00.jsonl", two_filters)
    with pytest.raises(DataError, match="several filters"):
        from_lm_eval([p])
    assert from_lm_eval([p], filter_name="b")["score"].tolist() == [0.0]
    corpus = [{"doc_id": 0, "filter": "none", "metrics": ["bleu"], "bleu": ["ref", "pred"]}]
    p2 = _samples(tmp_path / "m" / "samples_wmt_2026-10-01T10-00-00.jsonl", corpus)
    with pytest.raises(DataError, match="corpus level"):
        from_lm_eval([p2])
    no_id = [{"filter": "none", "metrics": ["em"], "em": 1}]
    p3 = _samples(tmp_path / "m" / "samples_x_2026-10-01T10-00-00.jsonl", no_id)
    with pytest.raises(DataError, match="doc_id"):
        from_lm_eval([p3])


def test_public_evalnoise_api_exports():
    df = trialnoise.simulate(
        trialnoise.Components(item=2.0, item_arm=0.5, run=0.0, item_run=0.0, within=1.0),
        tasks=12,
        arms=2,
        repeats=2,
        seed=0,
    )
    est = trialnoise.estimate(df)
    assert est.components.item > 0
    resolved = trialnoise.resolve(est.components, run=0.0)
    assert trialnoise.mde(resolved, trialnoise.Design(20, 1, 2)) > 0


def test_cli_eval_subcommand_lm_eval_and_json(tmp_path, capsys):
    docs_a = [
        {"doc_id": i, "filter": "none", "metrics": ["acc"], "acc": float(i % 2)} for i in range(6)
    ]
    docs_b = [
        {"doc_id": i, "filter": "none", "metrics": ["acc"], "acc": float((i + 1) % 2)}
        for i in range(6)
    ]
    p1 = _samples(tmp_path / "arm_a" / "samples_arc_2026-10-01T10-00-00.jsonl", docs_a)
    p2 = _samples(tmp_path / "arm_b" / "samples_arc_2026-10-01T10-00-00.jsonl", docs_b)
    assert cli.main(["eval", str(p1), str(p2), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["counts"]["arms"] == 2
    assert payload["counts"]["items"] == 6
    assert set(payload["arm_means"]) == {"arm_a", "arm_b"}


def test_cli_eval_text_output_includes_bootstrap_and_reml(tmp_path, capsys):
    df = trialnoise.simulate(
        trialnoise.Components(item=2.0, item_arm=0.5, run=0.0, item_run=0.0, within=1.0),
        tasks=12,
        arms=2,
        repeats=2,
        seed=0,
    )
    csv_path = tmp_path / "trials.csv"
    df.to_csv(csv_path, index=False)
    assert cli.main(["eval", str(csv_path), "--bootstrap", "20", "--reml"]) == 0
    out = capsys.readouterr().out
    assert "95% CI [" in out
    assert "REML:" in out
    assert cli.main(["eval", str(csv_path), "--bootstrap", "5"]) == 2
    assert "error:" in capsys.readouterr().err


def test_lm_eval_relative_cwd_filename_and_missing_file(tmp_path, monkeypatch):
    from pathlib import Path

    model_dir = tmp_path / "my_model"
    docs = [
        {"doc_id": i, "filter": "none", "metrics": ["acc"], "acc": float(i % 2)} for i in range(4)
    ]
    _samples(model_dir / "samples_arc_2026-10-01T10-00-00.jsonl", docs)
    monkeypatch.chdir(model_dir)
    df = from_lm_eval([Path("samples_arc_2026-10-01T10-00-00.jsonl")])
    assert set(df["arm"]) == {"my_model"}
    with pytest.raises(DataError, match="samples_missing"):
        from_lm_eval([Path("samples_missing_2026-10-01T10-00-00.jsonl")])


def test_adapter_malformed_structure_and_nonfinite_scores(tmp_path):
    bad_eval = tmp_path / "bad_eval.json"
    bad_eval.write_text(json.dumps({"eval": None, "samples": []}), encoding="utf-8")
    with pytest.raises(DataError, match="not an Inspect log"):
        from_inspect([bad_eval])

    bad_epoch = _inspect_log(
        tmp_path / "bad_epoch.json",
        samples=[{"id": 1, "epoch": 0, "scores": {"s": {"value": 1}}}],
    )
    with pytest.raises(DataError, match="epoch"):
        from_inspect([bad_epoch])

    nan_inspect = _inspect_log(
        tmp_path / "nan_inspect.json",
        samples=[{"id": 1, "epoch": 1, "scores": {"s": {"value": "nan"}}}],
    )
    with pytest.raises(DataError, match="non-finite"):
        from_inspect([nan_inspect])

    non_obj = tmp_path / "m" / "samples_arc_2026-10-01T10-00-00.jsonl"
    non_obj.parent.mkdir(parents=True, exist_ok=True)
    non_obj.write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(DataError, match="JSON object"):
        from_lm_eval([non_obj])

    null_doc = _samples(
        tmp_path / "m" / "samples_arc2_2026-10-01T10-00-00.jsonl",
        [{"doc_id": None, "filter": "none", "metrics": ["acc"], "acc": 1.0}],
    )
    with pytest.raises(DataError, match="doc_id"):
        from_lm_eval([null_doc])
