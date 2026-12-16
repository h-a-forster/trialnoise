"""The Inspect log reader, on small logs written by inspect_ai itself with its mock model."""

import json
import math
import os
import random

import pytest

pytest.importorskip("inspect_ai")

from inspect_ai import Task, eval, eval_retry, task  # noqa: E402
from inspect_ai.dataset import Sample  # noqa: E402
from inspect_ai.scorer import Score, mean, scorer  # noqa: E402
from inspect_ai.solver import solver  # noqa: E402

from trialnoise import cli, decompose  # noqa: E402
from trialnoise import inspect_logs as il  # noqa: E402
from trialnoise._evalnoise.data import DataError  # noqa: E402

ITEMS = 6
EPOCHS = 3
BROKEN = {"x": (3, 2)}  # cell x's sample 3 raises on epoch 2
FIXED = "TRIALNOISE_TEST_FIXED"  # an env var: eval_retry reloads this module from its file


def outcome(model: str, item: int, epoch: int, salt: str) -> float:
    """The pass/fail outcome the `coin` scorer gives: a model, item and run effect plus noise."""
    rng = random.Random(f"{model}|{item}|{epoch}|{salt}")
    p = 0.2 + 0.1 * item + (0.15 if model.endswith("x") else 0.0) + (0.1 if salt == "b" else 0.0)
    return float(rng.random() < min(p, 0.95))


def model_name(state) -> str:  # type: ignore[no-untyped-def]
    return str(state.model).split("/")[-1]


@scorer(metrics=[mean()])
def coin(salt: str = "a"):  # type: ignore[no-untyped-def]
    async def score(state, target):  # type: ignore[no-untyped-def]
        value = outcome(model_name(state), int(state.sample_id), state.epoch, salt)
        return Score(value="C" if value else "I")

    return score


@scorer(metrics=[mean()])
def grade():  # type: ignore[no-untyped-def]
    """A 0-10 grade, NaN on item 6's first epoch, and a dict-valued twin."""

    async def score(state, target):  # type: ignore[no-untyped-def]
        item = int(state.sample_id)
        if item == 6 and state.epoch == 1:
            return Score(value=math.nan)
        return Score(value=float(item + state.epoch))

    return score


@scorer(metrics=[mean()])
def parts():  # type: ignore[no-untyped-def]
    async def score(state, target):  # type: ignore[no-untyped-def]
        return Score(value={"exact": int(state.epoch == 1), "fuzzy": 0.5})

    return score


@solver
def flaky():  # type: ignore[no-untyped-def]
    async def solve(state, generate):  # type: ignore[no-untyped-def]
        bad = BROKEN.get(model_name(state))
        if not os.environ.get(FIXED) and bad == (int(state.sample_id), state.epoch):
            raise RuntimeError("tool crashed")
        return await generate(state)

    return solve


def dataset(items: int = ITEMS) -> list[Sample]:
    return [Sample(input=f"q{i}", target="C", id=i) for i in range(1, items + 1)]


@task
def noisy(salt: str = "a", items: int = ITEMS):  # type: ignore[no-untyped-def]
    return Task(
        dataset=dataset(items),
        solver=flaky(),
        scorer=[coin(salt), grade(), parts()],
        epochs=EPOCHS,
    )


@pytest.fixture(scope="module")
def logs(tmp_path_factory):  # type: ignore[no-untyped-def]
    """Folders of logs: two models, a replicate run of each, a retried log, a partial model."""
    root = tmp_path_factory.mktemp("inspect")
    quiet = {"display": "none", "fail_on_error": False}
    eval(noisy("a"), model=["mockllm/x", "mockllm/y"], log_dir=str(root / "main"), **quiet)
    eval(noisy("b"), model=["mockllm/x", "mockllm/y"], log_dir=str(root / "main"),
         log_format="json", **quiet)  # fmt: skip
    eval(noisy("a", items=3), model="mockllm/z", log_dir=str(root / "partial"), **quiet)
    [first] = eval(noisy("a"), model="mockllm/x", log_dir=str(root / "retry"), **quiet)
    os.environ[FIXED] = "1"
    try:
        eval_retry(first, log_dir=str(root / "retry"), display="none")
    finally:
        del os.environ[FIXED]
    return root


def expected(models=("x", "y"), salts=("a", "b")) -> dict[tuple[str, str, int], float]:
    out = {}
    for m in models:
        for salt in salts:
            for i in range(1, ITEMS + 1):
                for e in range(1, EPOCHS + 1):
                    if BROKEN.get(m) != (i, e):
                        out[(f"mockllm/{m}", f"noisy/{i}", e, salt)] = outcome(m, i, e, salt)
    return out


def test_samples_epochs_models_and_runs_become_the_trial_table(logs):
    r = il.read([logs / "main"], scorer="coin")
    assert set(r.scorers) == {"coin", "grade", "parts:exact", "parts:fuzzy"}
    assert r.logs == 4 and r.read == 2 * 2 * ITEMS * EPOCHS
    assert r.excluded == {
        "errored": 2, "incomplete": 0, "unscored": 0, "superseded": 0, "not_crossed": 0,
    }  # fmt: skip
    assert r.trials["run"].nunique() == 4 and r.unit_scale
    # Each run is one log; tell the two runs of a model apart by their outcomes.
    want = expected()
    got = {}
    for (cell, _), g in r.trials.groupby(["cell", "run"]):
        triples = zip(g["task"], g["epoch"], g["reward"], strict=True)
        rows = {(cell, t, e): y for t, e, y in triples}
        salt = next(s for s in "ab" if all(want.get((*k, s)) == y for k, y in rows.items()))
        got.update({(*k, salt): y for k, y in rows.items()})
    assert got == want


def test_errored_samples_are_dropped_or_scored_zero_never_silently(logs):
    zero = il.read([logs / "main"], scorer="coin", errors="zero")
    assert zero.excluded["errored"] == 0 and len(zero.trials) == zero.read
    broken = zero.trials[(zero.trials["task"] == "noisy/3") & (zero.trials["epoch"] == 2)]
    assert (broken[broken["cell"] == "mockllm/x"]["reward"] == 0).all()


def test_a_retried_log_supersedes_the_attempt_it_retries(logs):
    r = il.read([logs / "retry"], scorer="coin")
    # The retry copies 17 finished sample epochs and reruns the errored one: all 18 supersede.
    assert r.excluded["superseded"] == ITEMS * EPOCHS and r.excluded["errored"] == 0
    assert len(r.trials) == ITEMS * EPOCHS and r.trials["run"].nunique() == 1


def test_items_missing_from_a_cell_leave_the_table_and_are_counted(logs):
    r = il.read([logs / "main", logs / "partial"], scorer="coin")
    assert r.excluded["not_crossed"] == (ITEMS - 3) * EPOCHS * 4  # items 4 to 6 of four logs
    assert sorted(r.trials["task"].unique()) == ["noisy/1", "noisy/2", "noisy/3"]


def test_non_binary_dict_and_missing_scores(logs):
    grade = il.read([logs / "main"], scorer="grade")
    assert grade.excluded["unscored"] == 4  # item 6, epoch 1, in four logs
    assert not grade.unit_scale and grade.trials["reward"].max() == ITEMS + EPOCHS
    exact = il.read([logs / "main"], scorer="parts:exact")
    assert set(exact.trials["reward"]) == {0.0, 1.0}
    with pytest.raises(DataError, match="choose a scorer"):
        il.read([logs / "main"])
    with pytest.raises(DataError, match="no scorer 'parts'"):
        il.read([logs / "main"], scorer="parts")


@pytest.mark.parametrize(
    ("value", "number"),
    [("C", 1.0), ("P", 0.5), ("I", 0.0), ("N", 0.0), (True, 1.0), ("yes", 1.0), ("0.25", 0.25),
     (3, 3.0), (None, math.nan), (math.inf, math.nan)],
)  # fmt: skip
def test_score_values_follow_inspects_defaults(value, number):
    got = il.score_value(value, "s")
    assert got == number or (math.isnan(got) and math.isnan(number))


@pytest.mark.parametrize("value", ["maybe", [1, 0]])
def test_values_that_are_not_scores_fail_loudly(value):
    with pytest.raises(DataError, match="not a number"):
        il.score_value(value, "s")


def test_the_plan_uses_the_pooled_terms_of_the_logs(logs):
    r = il.read([logs / "main"], scorer="coin")
    out = il.analyse(r, gap=0.1, bootstrap=200, seed=1)
    m = decompose.moments(decompose.layout(r.trials))
    assert out["components"]["trial"]["value"] == pytest.approx(m["trial"])
    assert out["run"]["identified"] and out["run"]["df"] == 2  # one per model
    fixed = next(
        row for row in out["plan"]["rows"] if row["target"] == "fixed" and row["basis"] == "point"
    )
    k = out["plan"]["k"]
    assert k == 6  # two runs of three epochs
    assert fixed["se"] == pytest.approx(math.sqrt(2 * m["trial"] / k / ITEMS))
    needed = fixed["trials_needed_at_these_tasks"]
    assert needed is None or needed >= 1


def test_one_cell_plans_the_fixed_target_only(logs):
    r = il.read([logs / "partial"], scorer="coin")
    out = il.analyse(r, gap=0.2, bootstrap=100, seed=1)
    assert set(out["components"]) == {"task", "trial"}
    population = [row for row in out["plan"]["rows"] if row["target"] == "population"]
    assert not any(row["identified"] for row in population)
    assert all(row["identified"] for row in out["plan"]["rows"] if row["target"] == "fixed")


def test_cli_prints_the_decomposition_and_plan(logs, tmp_path, capsys):
    table = tmp_path / "trials.csv"
    argv = ["inspect", str(logs / "main"), "--scorer", "coin", "--gap", "10", "--bootstrap", "100"]
    assert cli.main([*argv, "--write-table", str(table)]) == 0
    text = capsys.readouterr().out
    assert "2 errored" in text and "task_cell" in text and "items needed" in text
    assert table.exists()
    assert cli.main([*argv, "--json", "--run", "upper"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["plan"]["run"] == "upper" and out["plan"]["gap"] == pytest.approx(0.1)
    assert cli.main(["components", "--table", str(table), "--bootstrap", "50"]) == 0


def test_cli_refuses_missing_logs_and_unknown_cells(logs, tmp_path, capsys):
    assert cli.main(["inspect", str(tmp_path / "none"), "--gap", "5"]) == 2
    assert "no such file" in capsys.readouterr().err
    argv = ["inspect", str(logs / "main"), "--scorer", "coin", "--gap", "5"]
    assert cli.main([*argv, "--cell", "metadata:arm"]) == 2
    assert "no key 'arm'" in capsys.readouterr().err


def test_log_files_keeps_identical_basenames_in_different_subdirectories(logs, tmp_path):
    import shutil

    src = next((logs / "main").glob("*.json"))
    sub_a, sub_b = tmp_path / "sub_a", tmp_path / "sub_b"
    sub_a.mkdir()
    sub_b.mkdir()
    shutil.copy2(src, sub_a / src.name)
    shutil.copy2(src, sub_b / src.name)
    found = il.log_files([tmp_path])
    assert len(found) == 2
    assert {os.path.dirname(p) for p in found} == {str(sub_a), str(sub_b)}


def test_analyse_rejects_nonpositive_trials_or_bootstrap(logs):
    r = il.read([logs / "main"], scorer="coin")
    with pytest.raises(DataError, match="trials per item"):
        il.analyse(r, gap=0.1, k=0)
    with pytest.raises(DataError, match="bootstrap"):
        il.analyse(r, gap=0.1, bootstrap=0)


def test_passk_from_inspect_logs_api_and_cli(logs, tmp_path, capsys):
    from trialnoise import passk as pk

    reading, rows = il.passk_table([logs / "main"], k=5, scorer="coin")
    expected_rows = pk.cell_rows(reading.trials, 5)
    assert rows.equals(expected_rows)
    # Broken sample leaves min n = 4 for mockllm/x, while mockllm/y has all 6 trials.
    assert sorted(rows[rows["cell"] == "mockllm/x"]["k"]) == [1, 2, 3, 4]
    assert sorted(rows[rows["cell"] == "mockllm/y"]["k"]) == [1, 2, 3, 4, 5]

    assert cli.main(["passk", str(logs / "main"), "--scorer", "coin", "--k", "4"]) == 0
    text = capsys.readouterr().out
    assert "2 errored" in text and "mockllm/x" in text and "mockllm/y" in text

    assert (
        cli.main(["passk", str(logs / "main"), "--scorer", "coin", "--k", "4", "--only", "--json"])
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["reading"]["excluded"]["errored"] == 2
    assert len(payload["rows"]) == 2 and all(r["k"] == 4 for r in payload["rows"])

    # --errors zero restores all 6 epochs per item for mockllm/x.
    assert (
        cli.main(
            [
                "passk",
                str(logs / "main"),
                "--scorer",
                "coin",
                "--errors",
                "zero",
                "--k",
                "6",
                "--only",
                "--json",
            ]
        )
        == 0
    )
    zero_payload = json.loads(capsys.readouterr().out)
    assert zero_payload["reading"]["excluded"]["errored"] == 0
    assert len(zero_payload["rows"]) == 2 and all(r["k"] == 6 for r in zero_payload["rows"])

    # Reject conflicting --table + logs, and Inspect-only flags without logs.
    table = tmp_path / "t.csv"
    reading.trials.to_csv(table, index=False)
    assert cli.main(["passk", str(logs / "main"), "--table", str(table)]) == 2
    assert "not both" in capsys.readouterr().err
    assert cli.main(["passk", "--table", str(table), "--scorer", "coin"]) == 2
    assert "Inspect logs only" in capsys.readouterr().err


def _synthetic_reading(
    seed: int,
    cells: list[str],
    items: list[str],
    epochs: int,
    task_effects: dict[str, float],
) -> il.Reading:
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    rows = []
    for cell in cells:
        inter = rng.normal(0.0, 0.15, len(items))
        for i, item in enumerate(items):
            p = float(np.clip(0.55 + task_effects[item] + inter[i], 0.05, 0.95))
            wins = rng.binomial(1, p, size=epochs)
            for e, w in enumerate(wins, start=1):
                rows.append(
                    {
                        "cell": cell,
                        "task": item,
                        "run": f"run-{cell}",
                        "epoch": e,
                        "reward": float(w),
                        "inspect_task": "synthetic",
                    }
                )
    trials = pd.DataFrame(rows)
    return il.Reading(
        trials=trials,
        scorer="coin",
        scorers=("coin",),
        logs=len(cells),
        statuses={"success": len(cells)},
        read=len(trials),
        excluded={k: 0 for k in il.REASONS},
    )


def test_out_of_sample_check_plan_calibration_on_unseen_cells_and_items():
    import numpy as np

    rng = np.random.default_rng(7)
    pilot_items = [f"t/{i}" for i in range(60)]
    new_items = [f"u/{i}" for i in range(60)]
    task_effects = {t: float(rng.normal(0.0, 0.18)) for t in [*pilot_items, *new_items]}

    pilot = _synthetic_reading(1, [f"p{i}" for i in range(8)], pilot_items, 5, task_effects)
    heldout_cells = _synthetic_reading(2, [f"h{i}" for i in range(6)], pilot_items, 5, task_effects)
    heldout_items = _synthetic_reading(3, [f"h{i}" for i in range(6)], new_items, 10, task_effects)
    solo = _synthetic_reading(4, ["solo"], pilot_items[:10], 3, task_effects)

    # Unseen cells on the same generative process: observed/predicted SE ratio near 1.
    pairs_c, sum_c = il.check_plan(pilot, heldout_cells, target="population", bootstrap=500, seed=1)
    assert sum_c["pairs"] == 15 and sum_c["cells"] == 6
    assert sum_c["median_ratio"] == pytest.approx(1.0, abs=0.15)
    assert (pairs_c["se_predicted_upper"] >= pairs_c["se_predicted"] - 1e-12).all()
    assert sum_c["covered_by_upper"] >= 0.7

    # Unseen items at a different trial count (10 vs 5 epochs): predicts at held-out's 10 trials.
    pairs_i, sum_i = il.check_plan(pilot, heldout_items, target="population", bootstrap=500, seed=1)
    assert pairs_i["trials"].to_numpy() == pytest.approx(10.0)
    assert sum_i["median_ratio"] == pytest.approx(1.0, abs=0.15)

    # Fixed-items target compares within-item trial SE.
    _, sum_f = il.check_plan(pilot, heldout_items, target="fixed", bootstrap=500, seed=1)
    assert sum_f["target"] == "fixed"
    assert sum_f["median_ratio"] == pytest.approx(1.0, abs=0.15)

    # Validation errors.
    with pytest.raises(DataError, match="at least two cells in the pilot"):
        il.check_plan(solo, heldout_cells, target="population", bootstrap=50)
    with pytest.raises(DataError, match="at least two cells"):
        il.check_plan(pilot, solo, target="population", bootstrap=50)
    with pytest.raises(DataError, match="target"):
        il.check_plan(pilot, heldout_cells, target="invalid", bootstrap=50)


def test_out_of_sample_inspect_planner_cli(logs, capsys):
    argv = [
        "inspect",
        str(logs / "main"),
        "--scorer",
        "coin",
        "--gap",
        "10",
        "--bootstrap",
        "100",
        "--check-against",
        str(logs / "main"),
    ]
    assert cli.main(argv) == 0
    text = capsys.readouterr().out
    assert "Out-of-sample check (population, 1 pairs" in text
    assert cli.main([*argv, "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["check"]["pairs"] == 1 and out["check"]["median_ratio"] > 0
