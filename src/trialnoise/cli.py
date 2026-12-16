"""CLI: `trialnoise components|power|pairs|passk|inspect|eval`, and the rebuilding steps."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import shutil
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from trialnoise import (
    __version__,
    adapters,
    data,
    decompose,
    inspect_logs,
    pairs,
    passk,
    planner,
    report,
    study,
    validate,
)
from trialnoise._evalnoise import components as eval_components
from trialnoise._evalnoise import data as eval_data
from trialnoise._evalnoise import reml as eval_reml
from trialnoise._evalnoise.data import DataError

RESULTS = data.SHIPPED / "results" / "v1"  # What the read-only commands answer from.
OUTPUT = data.WORK / "results" / "v1"  # What the rebuilding commands write; never the wheel's copy.
RAW = data.WORK / "data" / "raw"
OFFICIAL = data.WORK / "data" / "official"
UNITS = data.WORK / "data" / "validate"
TABLES = ("trials.parquet", "official.parquet", "MANIFEST.json")
OUTPUTS = (
    "components.csv", "cells.csv", "cost.csv", "heldout.csv", "infra.csv", "integrity.csv",
    "pairs.csv", "passk.csv", "passk.json", "planner.json", "summary.json",
)  # fmt: skip


def _read_table(path: Path) -> pd.DataFrame:
    """A user's trial table: csv or parquet with cell, task and reward columns."""
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    missing = {"cell", "task", "reward"} - set(frame.columns)
    if missing:
        raise DataError(f"{path.name}: missing columns {sorted(missing)}")
    return frame


def cmd_components(args: argparse.Namespace) -> int:
    if args.trials < 1:
        raise DataError("--trials must be at least 1")
    if args.bootstrap < 1:
        raise DataError("--bootstrap must be at least 1")
    trials = _read_table(args.table)
    table = decompose.layout(trials)
    point = decompose.moments(table)
    stats = decompose.statistics(point, args.trials)
    draws = decompose.bootstrap_draws(
        table,
        lambda x: decompose.component_vector(x, args.trials),
        draws=args.bootstrap,
        seed=args.seed,
    )
    values = {**{t: point[t] for t in decompose.TERMS}, **stats}
    print(f"{len(table.cells)} cells x {len(table.tasks)} tasks, {len(trials)} trials")
    for j, name in enumerate(decompose.VECTOR_NAMES):
        lo, hi = decompose.percentile(draws[:, j])
        print(f"{name:18s} {values[name]:9.5f}  [{lo:.5f}, {hi:.5f}]")
    return 0


def cmd_power(args: argparse.Namespace) -> int:
    fit = planner.load(args.planner)
    out = planner.answer(
        fit,
        comparison=args.comparison,
        band=args.band,
        target=args.target,
        tasks=args.tasks,
        trials=args.trials,
        gap=None if args.gap is None else args.gap / 100,
        run=args.run,
    )
    print(json.dumps(out, indent=1))
    return 0


def cmd_pairs(args: argparse.Namespace) -> int:
    if args.a or args.b:
        if not (args.a and args.b):
            raise DataError("give both --a and --b")
        table = decompose.layout(_read_table(args.table))
        for name in (args.a, args.b):
            if name not in table.cells:
                raise DataError(f"unknown cell {name}; see results/v1/cells.csv")
        if args.a == args.b:
            raise DataError("--a and --b name the same cell")
        order = [table.cells.index(args.a), table.cells.index(args.b)]
        row = pairs.adjacent(table, order, "chosen").iloc[0]
        print(
            row.drop(["universe", "rank", "p_task_holm", "p_task_bh", "p_fixed_holm"]).to_string()
        )
        return 0
    if args.top < 1:
        raise DataError("--top must be at least 1")
    frame = pd.read_csv(args.results / "pairs.csv")
    frame = frame[frame["universe"] == args.universe].head(args.top)
    shown = ["rank", "upper", "lower", "gap", "se_task", "p_task_holm", "se_fixed", "p_fixed_holm"]
    print(frame[shown].to_string(index=False))
    return 0


def cmd_passk(args: argparse.Namespace) -> int:
    if args.k < 1:
        raise DataError("--k must be at least 1")
    reading: inspect_logs.Reading | None = None
    if args.logs:
        if args.table is not None:
            raise DataError("give either --table or Inspect log paths, not both")
        reading, rows = inspect_logs.passk_table(
            args.logs, k=args.k, scorer=args.scorer, cell=args.cell, errors=args.errors
        )
    else:
        if args.scorer is not None or args.cell != "model" or args.errors != "drop":
            raise DataError("--scorer, --cell and --errors apply to Inspect logs only")
        table_path = args.table if args.table is not None else RESULTS / "trials.parquet"
        rows = passk.cell_rows(_read_table(table_path), args.k)
    if not rows.empty and args.only:
        rows = rows[rows["k"] == args.k]
    if rows.empty:
        raise DataError(f"no cell has {args.k} trials on every task")
    if args.json:
        payload: dict[str, Any] = {"rows": rows.to_dict(orient="records")}
        if reading is not None:
            payload["reading"] = {
                "logs": reading.logs,
                "scorer": reading.scorer,
                "scorers": list(reading.scorers),
                "statuses": reading.statuses,
                "read": reading.read,
                "kept": len(reading.trials),
                "excluded": reading.excluded,
            }
        print(json.dumps(study.rounded(payload), indent=1))
        return 0
    if reading is not None:
        print("\n".join(inspect_logs.render_reading(reading)))
    shown = ["cell", "k", "tasks", "pow", "pow_lo", "pow_hi", "pow_plugin", "at", "at_lo", "at_hi"]
    print(rows[shown].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    reading = inspect_logs.read(args.logs, scorer=args.scorer, cell=args.cell, errors=args.errors)
    scale = 100.0 if reading.unit_scale else 1.0
    result = inspect_logs.analyse(
        reading,
        gap=args.gap / scale,
        k=args.trials,
        bootstrap=args.bootstrap,
        seed=args.seed,
        run=args.run,
    )
    if args.check_against:
        heldout = inspect_logs.read(
            args.check_against, scorer=args.scorer, cell=args.cell, errors=args.errors
        )
        _, check_summary = inspect_logs.check_plan(
            reading,
            heldout,
            target=args.target,
            run=args.run,
            bootstrap=args.bootstrap,
            seed=args.seed,
        )
        result["check"] = check_summary
    if args.write_table:
        reading.trials.to_csv(args.write_table, index=False)
    if args.json:
        print(json.dumps(study.rounded(result), indent=1))
    else:
        print(inspect_logs.render(reading, result))
        if "check" in result:
            print()
            print(inspect_logs.render_check(result["check"]))
    return 0


def _load_eval_files(args: argparse.Namespace) -> pd.DataFrame:
    fmt = args.input_format
    files: list[Path] = args.files
    if fmt == "auto":
        kinds = set()
        for path in files:
            suffix = path.suffix.lower()
            if path.name.startswith("samples_") and suffix == ".jsonl":
                kinds.add("lm-eval")
            elif suffix in (".json", ".eval"):
                kinds.add("inspect")
            else:
                kinds.add("table")
        if len(kinds) != 1:
            raise DataError("mixed input formats; pass --input-format")
        fmt = kinds.pop()
    if fmt == "inspect":
        df = adapters.from_inspect(
            files, scorer=args.scorer, metric=args.metric, arm=args.arm_label
        )
    elif fmt == "lm-eval":
        df = adapters.from_lm_eval(
            files, metric=args.metric, filter_name=args.filter_name, arm=args.arm_label
        )
    else:
        frames, runless = [], []
        for path in files:
            raw = eval_data.read_table(path)
            frame = eval_data.to_trials(raw, default_arm=args.arm_label)
            frames.append(frame)
            if "run" not in raw.columns:
                runless.append((path, set(frame["arm"])))
        for (f1, a1), (f2, a2) in itertools.combinations(runless, 2):
            if a1 & a2:
                raise DataError(
                    f"{f1.name} and {f2.name} have no run column but share arm(s) "
                    f"{', '.join(sorted(a1 & a2))}; add a run column"
                )
        df = eval_data.validate(pd.concat(frames, ignore_index=True))
    if args.scale != 1.0:
        if not math.isfinite(args.scale) or args.scale == 0:
            raise DataError("--scale must be a finite non-zero number")
        df = df.assign(score=df["score"] * args.scale)
    return df


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item"):
        return _jsonable(value.item())
    return value


def cmd_eval(args: argparse.Namespace) -> int:
    if args.bootstrap < 0 or (0 < args.bootstrap < 10):
        raise DataError("--bootstrap must be 0 or at least 10")
    df = _load_eval_files(args)
    est = eval_components.estimate(df)
    boot = (
        eval_components.bootstrap(df, draws=args.bootstrap, seed=args.seed)
        if args.bootstrap
        else None
    )
    reml_c = eval_reml.reml(df) if args.reml else None
    if args.json:
        out: dict[str, Any] = {
            "counts": eval_data.describe(df),
            "components": est.components.to_dict(),
            "run_interval": list(est.run_term.interval()),
            "arm_means": est.arm_means,
        }
        if boot is not None:
            out["bootstrap"] = {"draws": boot.draws, "components": boot.components}
        if reml_c is not None:
            out["reml"] = reml_c.to_dict()
        print(json.dumps(_jsonable(out), indent=1))
        return 0
    counts = eval_data.describe(df)
    print(
        f"{counts['trials']} trials, {counts['items']} items ({counts['clusters']} clusters), "
        f"{counts['arms']} arm(s)"
    )
    run_lo, run_hi = est.run_term.interval()
    for name in ("item", "item_arm", "run", "item_run", "within"):
        val = getattr(est.components, name)
        if name in est.components.absorbed:
            print(f"{name:10s} folded into {est.components.absorbed[name]}")
        elif not math.isfinite(val):
            print(f"{name:10s} not identified")
        else:
            line = f"{name:10s} {val:10.5g}  (SD {math.sqrt(max(val, 0.0)):.4g})"
            if boot is not None:
                lo, hi = boot.components[name]
                if math.isfinite(lo) and math.isfinite(hi):
                    line += f"  95% CI [{lo:.5g}, {hi:.5g}]"
            elif name == "run" and math.isfinite(run_lo) and math.isfinite(run_hi):
                line += f"  95% CI [{run_lo:.5g}, {run_hi:.5g}] ({est.run_term.df} df)"
            print(line)
    if reml_c is not None:
        print("REML:")
        for name in ("item", "item_arm", "run", "item_run", "within"):
            val = getattr(reml_c, name)
            if name in reml_c.absorbed:
                print(f"  {name:10s} folded into {reml_c.absorbed[name]}")
            elif not math.isfinite(val):
                print(f"  {name:10s} not identified")
            else:
                print(f"  {name:10s} {val:10.5g}  (SD {math.sqrt(max(val, 0.0)):.4g})")
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    data.fetch_parquet(args.raw)
    data.fetch_official(args.official)
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    manifest = data.write_tables(args.raw, args.official, args.results)
    print(json.dumps(manifest["counts"], indent=1))
    return 0


def cmd_study(args: argparse.Namespace) -> int:
    study.run_study(args.results)
    if (args.results / "validation.json").exists():
        report.stamp(args.results)
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    out = validate.run_validation(study.validation_fit(args.results), args.units, args.profile)
    if args.profile == "full":
        study.write_json(args.results / "validation.json", out)
        report.stamp(args.results)
    else:
        print(json.dumps(study.rounded(out), indent=1))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    report.write(args.results, data.WORK / "REPORT.md")
    if data.SHIPPED.name != "_bundled":  # a checkout; a wheel has no README to keep in step
        report.sync_readme(args.results, data.WORK / "README.md")
    return 0


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _differences(a: object, b: object, path: str = ""):
    """Yield ``(path, committed, fresh, relative difference or None)`` for each differing leaf."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(a.keys() | b.keys(), key=str):
            yield from _differences(a.get(k), b.get(k), f"{path}/{k}")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            yield from _differences(x, y, f"{path}/{i}")
    elif a != b:
        if (
            isinstance(a, int | float)
            and not isinstance(a, bool)
            and isinstance(b, int | float)
            and not isinstance(b, bool)
        ):
            rel: float | None = abs(a - b) / max(abs(a), abs(b))
        else:
            rel = None
        yield path, a, b, rel


def cmd_check(args: argparse.Namespace) -> int:
    """Rerun the study from the committed tables; every output must match byte for byte."""
    with tempfile.TemporaryDirectory() as folder:
        fresh = Path(folder)
        for name in TABLES:
            shutil.copy(args.results / name, fresh / name)
        study.run_study(fresh, log=lambda _: None)
        changed = [n for n in OUTPUTS if _digest(fresh / n) != _digest(args.results / n)]
        for name in (n for n in changed if n.endswith(".json")):
            committed = json.loads((args.results / name).read_text(encoding="utf-8"))
            diffs = list(_differences(committed, json.loads((fresh / name).read_text("utf-8"))))
            worst = max((r for *_, r in diffs if r is not None), default=None)
            print(f"{name}: {len(diffs)} fields differ, largest relative difference {worst}")
            for path, a, b, _ in diffs[:10]:
                print(f"  {path}: committed {a!r}, fresh {b!r}")
    rendered = hashlib.sha256(report.render(args.results).encode("utf-8")).hexdigest()
    if rendered != (args.results / report.STAMP).read_text(encoding="utf-8").strip():
        changed.append("the rendered report")
    if changed:
        print(f"differs: {', '.join(changed)}")
        return 1
    print(f"{len(OUTPUTS)} outputs and the rendered report identical")
    return 0


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(prog="trialnoise", description=__doc__)
    top.add_argument("--version", action="version", version=__version__)
    sub = top.add_subparsers(dest="command", required=True)

    def add(name: str, func, helptext: str, results: Path = RESULTS) -> argparse.ArgumentParser:  # type: ignore[no-untyped-def]
        p = sub.add_parser(name, help=helptext)
        p.set_defaults(func=func)
        p.add_argument("--results", type=Path, default=results)
        return p

    p = add("components", cmd_components, "variance components of a trial table")
    p.add_argument("--table", type=Path, default=RESULTS / "trials.parquet")
    p.add_argument("--trials", type=int, default=5, help="k of ICC(1,k)")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=study.SEED)

    p = add("power", cmd_power, "MDE of a design, and what a gap needs")
    p.add_argument("--planner", type=Path, default=RESULTS / "planner.json")
    p.add_argument("--comparison", choices=decompose.COMPARISONS, default="neither")
    p.add_argument("--band", choices=("low", "mid", "high", "all"), default="high")
    p.add_argument("--target", choices=planner.TARGETS, default="population")
    p.add_argument("--tasks", type=int, default=89)
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--gap", type=float, help="gap to detect, in points")
    p.add_argument("--run", choices=("none", "upper"), default="none")

    p = add("pairs", cmd_pairs, "adjacent pairs, or a test of two named cells")
    p.add_argument("--table", type=Path, default=RESULTS / "trials.parquet")
    p.add_argument("--universe", choices=("all-cells", "scaffold-best"), default="all-cells")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--a", help="first cell of a chosen pair")
    p.add_argument("--b", help="second cell of a chosen pair")

    p = add("passk", cmd_passk, "pass^k and pass@k per cell, with 95%% intervals")
    p.add_argument(
        "logs",
        nargs="*",
        type=Path,
        help="Inspect eval log files or folders searched recursively (instead of --table)",
    )
    p.add_argument(
        "--table",
        type=Path,
        default=None,
        help="trial table (csv or parquet; default: committed TB2 table)",
    )
    p.add_argument(
        "--k", type=int, default=5, help="largest k (each cell stops at its fewest trials)"
    )
    p.add_argument("--only", action="store_true", help="show k itself only")
    p.add_argument("--scorer", help="Inspect scorer to read (name, or name:key for a dict value)")
    p.add_argument(
        "--cell",
        default="model",
        help="Inspect cell grouping: model (default), log, or metadata:KEY",
    )
    p.add_argument(
        "--errors",
        choices=inspect_logs.ERRORS,
        default="drop",
        help="errored Inspect samples: drop them (default), or score them 0",
    )
    p.add_argument("--json", action="store_true", help="print JSON instead of text")

    p = add("inspect", cmd_inspect, "noise and a replicate plan from Inspect eval logs")
    p.add_argument("logs", nargs="+", type=Path, help="log files, or folders searched recursively")
    p.add_argument(
        "--gap",
        type=float,
        required=True,
        help="difference to detect: points for scores in [0, 1], else score units",
    )
    p.add_argument("--scorer", help="scorer to read (name, or name:key for a dict value)")
    p.add_argument(
        "--cell",
        default="model",
        help="what is compared: model (default), log, or metadata:KEY of the eval metadata",
    )
    p.add_argument("--errors", choices=inspect_logs.ERRORS, default="drop",
                   help="errored samples: drop them (default), or score them 0")  # fmt: skip
    p.add_argument("--trials", type=int, help="trials per item to plan at (default: the logs')")
    p.add_argument("--run", choices=("none", "upper"), default="none")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=study.SEED)
    p.add_argument("--write-table", type=Path, help="also write the trial table as csv")
    p.add_argument(
        "--check-against",
        nargs="+",
        type=Path,
        help="held-out Inspect logs to check the planner's predicted paired SEs against",
    )
    p.add_argument(
        "--target",
        choices=planner.TARGETS,
        default="population",
        help="target for --check-against (default: population)",
    )
    p.add_argument("--json", action="store_true", help="print JSON instead of text")

    p = add("eval", cmd_eval, "variance components from CSV/JSONL, Inspect JSON, or lm-eval files")
    p.add_argument("files", nargs="+", type=Path, help="result file(s)")
    p.add_argument(
        "--input-format",
        choices=("auto", "table", "inspect", "lm-eval"),
        default="auto",
        help="auto: .csv/.jsonl = table, .json = Inspect log, samples_*.jsonl = lm-eval",
    )
    p.add_argument("--arm-label", help="arm label override")
    p.add_argument("--scorer", help="Inspect scorer name")
    p.add_argument("--metric", help="metric name (Inspect dict scores, lm-eval)")
    p.add_argument("--filter", dest="filter_name", help="lm-eval filter name")
    p.add_argument("--scale", type=float, default=1.0, help="multiply scores (e.g. 100 for pp)")
    p.add_argument("--bootstrap", type=int, default=0, help="cluster bootstrap draws (0 = none)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reml", action="store_true", help="also fit REML")
    p.add_argument("--json", action="store_true", help="print JSON instead of text")

    p = add("fetch", cmd_fetch, "download the pinned sources")
    p.add_argument("--raw", type=Path, default=RAW)
    p.add_argument("--official", type=Path, default=OFFICIAL)

    p = add("extract", cmd_extract, "build the committed trial tables", OUTPUT)
    p.add_argument("--raw", type=Path, default=RAW)
    p.add_argument("--official", type=Path, default=OFFICIAL)

    add("study", cmd_study, "write every output under results/v1", OUTPUT)

    p = add("validate", cmd_validate, "Monte Carlo checks; resumes from data/validate", OUTPUT)
    p.add_argument("--units", type=Path, default=UNITS)
    p.add_argument("--profile", choices=tuple(validate.PROFILES), default="full")

    add("report", cmd_report, "write REPORT.md from results/v1", OUTPUT)
    add("check", cmd_check, "rerun the study and compare every output byte for byte")
    return top


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return args.func(args)
    except (DataError, FileNotFoundError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
