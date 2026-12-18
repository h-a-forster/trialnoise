# trialnoise

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

**In plain English:** AI coding leaderboards regularly celebrate a 2- or 3-percentage-point lead as a breakthrough. Because coding benchmarks only have a few dozen tasks and each run is noisy, small score gaps are often pure luck—repeating the same small benchmark more times reduces random trial noise, but it can never tell you whether one system will beat another on *new* tasks.

`trialnoise` analyzes 46,830 public multi-vendor Terminal-Bench 2 trials (and ships as a Python package + CLI for your own evaluation logs) to separate task, model, scaffold, and trial noise, compute exact `pass^k` / `pass@k` intervals, and calculate how many tasks and trials a benchmark actually needs:
- **A 3-point gap on 89 tasks is noise:** Proving a 3-point lead *on these 89 tasks alone* requires **17 trials per task**; proving it generalizes to *tasks like these* requires **717 tasks** (same model) or **1,008 tasks** (different model and scaffold) at 5 trials—and **0 of 107** adjacent leaderboard entries separate at Holm 0.05.
- **More tasks beat more trials:** Doubling trials on 89 tasks (`89 × 10 = 890` trials) only lowers the minimum detectable effect from **8.6–10.2 pp** to **7.7–9.4 pp**, whereas **150 tasks × 5 trials** reaches **6.6–7.8 pp** using *fewer* total trials (750).
- **Calibrated out of sample:** Evaluated on 252 near pairs across 39 unseen submissions, the planner's predicted standard errors match observed noise closely (median observed/predicted SE **0.94**, **83%** within ±20%), and `pass^5` from 5 trials on 89 tasks carries **±9.5 pp** uncertainty (with naive plug-in estimates biased by **+3.9 pp**).

<details>
<summary>Key terms (plain English)</summary>

- **Minimum Detectable Effect (MDE):** The smallest true score difference between two systems that a benchmark design can reliably detect (at 80% power and 5% two-sided significance).
- **Variance decomposition:** Splitting total benchmark noise into separate pieces—which task was chosen, which model/scaffold was used, how they interact, and random trial-to-trial luck.
- **Fixed-task vs. population target:** Asking "did A beat B on *this exact set* of 89 tasks?" versus "will A beat B on *new tasks like these*?"—only adding more tasks shrinks task-sampling noise.
- **Scaffold vs. model:** Separating the effect of the underlying LLM (model) from the surrounding tool harness, loop, and instructions (scaffold).
- **`pass@k` and `pass^k`:** Summary metrics across $k$ repeated attempts per task—`pass@k` is the chance of passing *at least once* in $k$ tries, while `pass^k` is the stricter chance of passing *all $k$ times* in a row.
- **Holm 0.05 correction:** A multiple-testing adjustment ensuring that when comparing dozens of leaderboard pairs at once, the chance of *any* false claim of separation stays below 5%.

</details>

---

## Technical Overview

**How many trials and tasks does it take to believe a 3-point gap between two coding agents?**

On [Terminal-Bench 2](https://www.tbench.ai) (89 tasks × 5 trials), a 3-point gap is indistinguishable from noise: to claim agent A beats agent B *on these 89 tasks* takes **17 trials per task**; to claim it will beat B *on tasks like these* takes **717 tasks** at 5 trials when comparing two scaffolds on one model, or **1,008 tasks** when scaffold and model both differ. No number of repeated trials on 89 tasks gets there.

`trialnoise` is both a reproducible empirical study of 46,830 public multi-vendor Terminal-Bench 2 trials and a Python package + CLI for planning and auditing agent evaluations. It decomposes outcome variance into **task**, **cell** (scaffold × model), **task × cell**, **trial**, and **run**; separates **scaffold** from **model**; provides exact sampling laws and intervals for **`pass^k` and `pass@k`**; and turns the calibrated fit into a power calculator validated out of sample on 39 unseen submissions.

It supersedes and absorbs [evalnoise](https://github.com/h-a-forster/evalnoise), bringing its multi-arm variance-components estimators, dense REML fit, cluster bootstrap, power planner, and Inspect/lm-eval adapters into one package.

![Variance decomposition of Terminal-Bench 2 trials and MDE curves showing that more tasks beat more trials](docs/figures/variance_and_mde.png)

## Key numbers at a glance

All figures trace to committed tables in [results/v1](results/v1) (`summary.json`, `planner.json`, `passk.json`). MDEs are 5% two-sided at 80% power for near pairs (≤10 pp apart) at ≥60% pass rate.

| Question | Answer on Terminal-Bench 2 | Source |
|---|---|---|
| **3-point gap** (these 89 tasks, fixed) | **17 trials/task** | `planner.json` |
| **3-point gap** (tasks like these, population) | **717 tasks** (same model) / **1,008 tasks** (neither shared) at 5 trials | `planner.json` |
| **89 × 5 MDE** (population) | **8.6 pp** (same model) to **10.2 pp** (neither shared) | `summary.json` |
| **89 × 10 vs. 150 × 5 MDE** | **7.7–9.4 pp** (890 trials) vs. **6.6–7.8 pp** (750 trials — *fewer* trials) | `summary.json` |
| **Single-trial variance** (108 cells × 89 tasks) | Trial **33.9%**, Task **31.2%**, Task × cell **20.3%**, Cell **14.6%** | `summary.json` |
| **Scaffold SD within model** | **4.3–5.1 pp** at every score cut (portable); share moves with cut (**5.9% → 47.6%**) | `summary.json` |
| **Run-to-run SD** (20 submissions, 72 df) | Point estimate `< 0`, 95% upper bound **0.9 pp** (vs. `evalnoise` 2.9 pp on 7 df) | `summary.json` |
| **Out-of-sample calibration** (252 unseen pairs) | Median obs/pred paired SE **0.94** (**83%** within ±20%) | `heldout.csv` |
| **Adjacent leaderboard ranks** | **0 / 107** cells and **0 / 25** best-per-scaffold separate at Holm 0.05 | `pairs.csv` |
| **`pass^5` precision** (5 trials, 89 tasks) | **±9.5 pp** (tasks like these), **±14.4 pp** (fixed, guaranteed); plug-in bias **+3.9 pp** | `passk.json` |

## Findings

All figures are in [results/v1](results/v1), mostly `summary.json` and `planner.json`. Intervals
are 95%. MDEs are at 5% two-sided and 80% power, for near pairs with a pass rate of at least 60%.

<!-- findings: generated by `trialnoise report` from results/v1; do not edit by hand -->
- **A 3-point gap:** 17 trials per task to say A beat B on these 89 tasks. To say A beats B on tasks
  like these, no number of trials on 89 tasks is enough: 717 tasks at 5 trials for two scaffolds on
  one model, 1,008 when scaffold and model both differ.
- **More tasks beat more trials.** At today's 89 x 5 the MDE is 8.6 to 10.2 points. Twice the trials
  gives 7.7 to 9.4; 150 tasks at 5 trials gives 6.6 to 7.8, with fewer trials in all.
- **Variance of one trial, 108 cells x 89 tasks, 46,830 trials:** task 31.2%, cell 14.6%, task x
  cell 20.3%, trial 33.9%. With the cell held fixed, ICC(1) is 0.60 (0.55 to 0.65) and ICC(1,5) is
  0.88 (0.86 to 0.90).
- **Scaffold or model depends on where you look.** Across 18 models under at least three scaffolds,
  scaffold-within-model is 5.9% of the variance of cell scores (3.4 to 15.3). Among the 6 models
  whose cells average at least 50% it is 37.2% (23.2 to 100.0), but the cut sets that figure: 18.2%
  at 40% and 47.6% at 60%, because selecting models on score removes model variance. The scaffold SD
  holds at 4.3 to 5.1 points at every cut, while the model SD falls from 10.3 to 4.5.
- **Runs barely shift scores here.** 20 submissions with replicate jobs give a run variance on 72 df
  that estimates below zero, with an upper limit of 0.9 points of run SD. evalnoise had 2.9 points
  (1.6 to 6.4) on 7 df, on a different score and from mm-arena runs that changed the Claude Code
  version; most of it was one setup. Published jobs may be curated, so an unselected rerun could
  vary more.
- **The calculator holds out of sample.** On 252 near pairs among 39 submissions the study never
  saw, observed paired SEs were a median 0.94 of the prediction, and 83% were within 20%.
  Separately, simulation from the fit checks the planner's test, not new data: size 0.046 to 0.051,
  and power at the planned MDE 0.81 to 0.83 for a gain and 0.77 to 0.78 for a loss.
- **Adjacent ranks do not separate, and more trials will not change that.** 0 of 25 adjacent
  best-per-scaffold pairs separate at Holm 0.05 (a set that keeps the copied cell below, to match
  the LessWrong table), and 0 of 107 adjacent cells, whose median gap is 0.45 points. Across all
  5,778 pairs, 56% separate at Holm, none closer than 10.6 points.
- **Lost verdicts are rare but uneven.** 1.4% of trials in 60 complete official submissions ended
  with no verdict, costing a median 0.42 points and up to 9.9.
- **Replicate noise is an integrity signal (exploratory).** One submission's five jobs agree on all
  89 tasks, trial for trial, so it is left out. Four of the six submissions from the three agents
  the organisers named rank in the lowest 9 of 148 for how often trials of one task disagree.
- **pass^k needs an interval, not a new formula (added 2026-11-21, after v1).** The public reducers
  read here already use the unbiased C(c,k)/C(n,k), and none reports an interval. A cell's pass^5
  from 5 trials on 89 tasks is +-9.5 points over tasks like these (median over 60 cells); the
  plug-in (c/n)^5 would overstate it by a median 3.9 points.
<!-- end of generated findings -->

This gap is narrow: prior work already showed that adjacent ranks are noise. The decomposition, the
run term, the scaffold-within-model term, the checked calculator, and the exact `pass^k` sampling
laws are the new parts. See [REPORT.md](REPORT.md) for the full generated write-up and
[docs/DESIGN.md](docs/DESIGN.md) for prior art, estimands, and methodological decisions.

### Scaffold vs. model

Filtering to "frontier" models removes model variance while leaving scaffold variance unchanged —
which is why the scaffold *share* climbs from 5.9% to 47.6% while the portable scaffold SD stays at
**4.3–5.1 pp** across every cut.

![Model SD vs scaffold-within-model SD across score cuts and largest single-model scaffold spans](docs/figures/scaffold_vs_model.png)

### Out-of-sample calibration and leaderboard noise

The stratified planner generalizes cleanly to 39 later official submissions it never saw (median
observed/predicted paired SE = 0.94; 83% within ±20%). Meanwhile, adjacent leaderboard entries sit
far below the noise floor (median gap 0.45 pp across all 107 adjacent cells vs. median paired SE
3.28 pp and 10.6 pp smallest Holm-separated gap).

![Out-of-sample paired SE calibration and observed adjacent leaderboard gaps vs noise floor](docs/figures/heldout_calibration.png)

## Quick start (CLI)

An installed wheel bundles `results/v1`, so the read-only calculator and leaderboard commands work
anywhere without a checkout.

```sh
uv sync
uv run trialnoise power --comparison same-model --band high --tasks 89 --trials 5 --gap 3
uv run trialnoise power --target fixed --gap 3
uv run trialnoise pairs --top 10
uv run trialnoise pairs --a terminus-2/gpt-5.3-codex --b codex/gpt-5.2
uv run trialnoise components --table your_trials.csv   # CSV or Parquet: cell, task, reward
uv run trialnoise passk --table your_trials.csv --k 5  # pass^k and pass@k with 95% intervals
```

Key `power` flags:
- `--comparison`: `same-model`, `same-scaffold`, or `neither`
- `--band`: pair pass-rate band — `low` (<35%), `mid` (35–60%), `high` (≥60%), or `all`
- `--target`: `population` (generalize to tasks like these) or `fixed` (these tasks only)
- `--run upper`: include the 95% upper bound on run-to-run variance (`0.9 pp` SD on 72 df)

| Near-pair stratum | 89 × 5 MDE | 89 × 10 MDE | 150 × 5 MDE | Tasks for 3 pp (k=5) | Trials on 89 fixed tasks (3 pp) |
|---|---:|---:|---:|---:|---:|
| `same-model/high` | 8.6 pp (7.2–9.8) | 7.7 pp (6.2–9.0) | 6.6 pp (5.5–7.5) | 717 | 17 |
| `same-scaffold/high` | 9.4 pp (7.7–11.0) | 8.6 pp (6.8–10.3) | 7.2 pp (5.9–8.4) | 857 | 17 |
| `neither/high` | 10.2 pp (9.0–11.3) | 9.4 pp (8.2–10.6) | 7.8 pp (6.9–8.6) | 1,008 | 17 |
| `neither/mid` | 10.5 pp (9.5–11.4) | 9.7 pp (8.7–10.6) | 8.1 pp (7.3–8.7) | 1,076 | 19 |

## `pass^k` and `pass@k`

`trialnoise.passk` computes the exact sampling law (in exact `Fraction` arithmetic), mean, and
Hoeffding U-statistic variance of the unbiased `pass^k` and `pass@k` estimators from `n` trials per
task, the convolved benchmark law across tasks, exact/guaranteed/normal confidence intervals, and
the trials per task required for a target interval width. Full tables and an audit of six public
implementations (`tau-bench`, `tau2-bench`, `HAL`, `inspect_ai`, `inspect_evals`, `human-eval`):
[REPORT.md](REPORT.md#addendum-2026-11-21-passk-and-passk) and
[docs/DESIGN.md](docs/DESIGN.md#passk-and-passk).

![Terminal-Bench 2 pass^k plug-in bias vs 95% interval half-widths and trials needed for +-5 pp](docs/figures/passk_precision.png)

```python
from fractions import Fraction
from trialnoise import passk

passk.variance(5, 3, Fraction(4, 5))  # one task, n=5, k=3, p=0.8: exact Fraction
passk.benchmark([(5, 5), (3, 5), (0, 5)], k=3)  # (passes, trials) per task with 95% intervals
passk.trials_needed(k=5, width=0.10, tasks=89, kind="guaranteed")  # -> 73 trials/task
```

```sh
uv run trialnoise passk --table your_trials.csv --k 5
```

## Your own eval logs (Inspect, `lm-eval`, CSV/JSONL)

Two commands analyze your own evaluation logs directly:

| Command | Input formats | Extra needed | Best for |
|---|---|---|---|
| `trialnoise inspect` | Native Inspect `.eval` and `.json` logs (files or folders) | `--extra inspect` (`inspect-ai`) | Inspect users: automatic retry deduplication, exclusion accounting, variance decomposition, and paired replicate plan |
| `trialnoise eval` | CSV/JSONL trial tables, Inspect `.json` logs, `lm-eval` `samples_*.jsonl` | None (core dependencies only) | Multi-arm variance decomposition (`item`, `item_arm`, `run`, `item_run`, `within`) with optional `--bootstrap` and `--reml` |

### `trialnoise inspect` (native Inspect `.eval` / `.json`)

```sh
uv sync --extra inspect      # or: pip install "trialnoise[inspect] @ git+https://github.com/h-a-forster/trialnoise"
uv run trialnoise inspect logs/ --scorer match --gap 5
uv run trialnoise inspect logs/a.eval logs/b.eval --gap 5 --json --write-table trials.csv
```

Each sample is an item (`task/sample id`), each epoch a trial, each model a cell (`--cell log` or
`--cell metadata:KEY` compare something else), and each log a run. Two logs of one model identify a
run term; `--run upper` plans at its 95% upper limit. Scores `C`, `P`, `I`, `N` map to `1`, `0.5`,
`0`, `0` as in Inspect; numbers and booleans are kept; dict-valued scorers use `--scorer name:key`.
Scores in `[0, 1]` are shown in points and `--gap` is in points; other scores stay in their own
units. Every excluded trial is counted (`errored`, `incomplete`, `unscored`, `superseded` retries,
`not_crossed`). See [docs/DESIGN.md](docs/DESIGN.md#inspect-logs).

### `trialnoise eval` and the Python API (absorbed from `evalnoise`)

`trialnoise eval` reads `lm-eval` `samples_*.jsonl` files, Inspect `.json` logs (convert binary
`.eval` first with `inspect log convert --to json`, or use `trialnoise inspect`), or `.csv`/`.jsonl`
trial tables (`item`, `arm`, `score`, plus optional `run`, `repeat`, `cluster`):

```sh
uv run trialnoise eval samples_gsm8k_*.jsonl --metric exact_match --bootstrap 500 --reml
uv run trialnoise eval trials.csv --bootstrap 500 --reml
uv run trialnoise eval trials.csv --json
```

All absorbed `evalnoise` estimators, adapters, and planning functions are re-exported directly from
`trialnoise`:

```python
import trialnoise

df = trialnoise.from_lm_eval(
    [
        "model_a/samples_gsm8k_2026-10-01T10-00-00.jsonl",
        "model_b/samples_gsm8k_2026-10-01T10-00-00.jsonl",
    ],
    metric="exact_match",
)
est = trialnoise.estimate(df)
boot = trialnoise.bootstrap(df, draws=500, seed=0)
reml_est = trialnoise.reml(df)

resolved = trialnoise.resolve(est.components, run=0.0)
mde_val = trialnoise.mde(resolved, trialnoise.Design(tasks=150, runs=1, repeats=5))
n_tasks = trialnoise.tasks_needed(resolved, target=0.03, repeats=5)
```

Exported API: `estimate`, `reml`, `bootstrap`, `resolve`, `se_difference`, `mde`, `power_at`,
`tasks_needed`, `optimal_repeats`, `naive_false_positive_rate`, `plan`, `simulate`,
`from_inspect`, `from_lm_eval`, `load_trials`, `read_table`, `to_trials`, `describe`,
`Components`, `Design`, `Estimate`, `Bootstrap`, `Resolved`, `RunTerm`, `DataError`.

## Reproduce

The committed tables in `results/v1` are enough to rerun the full study offline and verify
byte-identical outputs. Rebuilding commands always write under the working directory, never into an
installed wheel.

```sh
uv sync --group dev --extra inspect
uv run trialnoise fetch       # 224 MB, optional: pinned sources, SHA-256 checked
uv run trialnoise extract     # optional: rebuild trials.parquet and official.parquet
uv run trialnoise study       # ~5 minutes: regenerate all CSV/JSON outputs in results/v1
uv run trialnoise validate    # ~2 minutes: resumable Monte Carlo checks
uv run trialnoise check       # verify every output and REPORT.md are byte-identical
uv run trialnoise report      # regenerate REPORT.md and the README findings block
uv run --with matplotlib python scripts/generate_figures.py  # regenerate docs/figures/*.png
```

## Limitations

Cells are public submissions, not a random sample. Variance components on the probability scale
depend on the pass rate (handled by stratification in the calculator). Task-level MDEs assume new
tasks resemble these 89 and are independent. The held-out calibration sits mostly in the high band
(232 of 252 pairs). Published replicate jobs may be curated, so unselected reruns or long-horizon
provider drift could show larger run variance. See [docs/DESIGN.md](docs/DESIGN.md) and
[REPORT.md](REPORT.md#limitations).

## License

MIT. Sources: `yoonholee/terminalbench-trajectories` and
`harborframework/terminal-bench-2-leaderboard`, both Apache-2.0.
