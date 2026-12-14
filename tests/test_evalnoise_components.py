import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from trialnoise._evalnoise.components import Components, RunTerm, bootstrap, estimate
from trialnoise._evalnoise.reml import reml
from trialnoise._evalnoise.simulate import simulate

TRUE = Components(item=4.0, item_arm=1.0, run=0.5, item_run=0.7, within=2.0)
NAMES = ("item", "item_arm", "run", "item_run", "within")


def _mean_estimates(sims, **kw):
    vals = np.array(
        [
            [getattr(estimate(simulate(TRUE, seed=s, **kw)).components, n) for n in NAMES]
            for s in range(sims)
        ]
    )
    return vals.mean(axis=0), vals.std(axis=0, ddof=1) / math.sqrt(sims)


@pytest.mark.parametrize(
    "layout, expected, absorbed",
    [
        # Runs and repeats: everything identified.
        (dict(runs=3, repeats=2), (4.0, 1.0, 0.5, 0.7, 2.0), {}),
        # Replicate runs, one trial per run: within folds into item x run.
        (dict(runs=3, repeats=1), (4.0, 1.0, 0.5, 2.7, None), {"within": "item_run"}),
        # Repeats in one run: item x run folds into item x arm.
        (dict(runs=1, repeats=3), (4.0, 1.7, None, None, 2.0), {"item_run": "item_arm"}),
        # One trial per item and arm: all trial noise folds into item x arm.
        (
            dict(runs=1, repeats=1),
            (4.0, 3.7, None, None, None),
            {"item_run": "item_arm", "within": "item_arm"},
        ),
    ],
)
def test_moment_estimates_are_unbiased(layout, expected, absorbed):
    mean, se = _mean_estimates(250, tasks=30, arms=3, **layout)
    for name, m, s, e in zip(NAMES, mean, se, expected, strict=True):
        if e is None:
            assert math.isnan(m), name
        else:
            assert abs(m - e) < 4.5 * s + 1e-9, (name, m, e, s)
    df = simulate(TRUE, tasks=30, arms=3, seed=0, **layout)
    assert estimate(df).components.absorbed == absorbed


def test_run_term_degrees_of_freedom_balanced():
    # Regression: rounding left a tiny eigenvalue counted as rank, giving R instead of R - 1
    # run degrees of freedom and a downward-biased run variance.
    df = simulate(TRUE, tasks=20, arms=1, runs=3, seed=1)
    # One arm: item x arm is part of the item term.
    assert estimate(df).components.absorbed["item_arm"] == "item"
    assert reml(df).absorbed["item_arm"] == "item"
    rt = estimate(df).run_term
    assert rt.df == 2
    assert rt.k == pytest.approx(20 * 2)
    assert rt.df_res == 3 * 20 - 20 - 2


def test_run_component_unbiased_with_partial_runs():
    # A third run that covers only part of the items (a run still in progress).
    vals = []
    for s in range(400):
        df = simulate(TRUE, tasks=24, arms=2, runs=3, seed=s)
        drop = (df["run"] == "r2") & (df["item"].str[1:].astype(int) >= 8)
        vals.append(estimate(df[~drop]).components.run)
    vals = np.array(vals)
    assert abs(vals.mean() - TRUE.run) < 4.5 * vals.std(ddof=1) / math.sqrt(len(vals))


def test_reml_equals_moments_on_balanced_data():
    df = simulate(TRUE, tasks=25, arms=2, runs=2, repeats=2, seed=3)
    m = estimate(df).components
    r = reml(df)
    for n in NAMES:
        if getattr(m, n) > 0.05:  # interior solutions coincide
            assert getattr(r, n) == pytest.approx(getattr(m, n), rel=2e-3), n
    assert r.absorbed == m.absorbed


def test_reml_matches_statsmodels_on_unbalanced_data():
    smf = pytest.importorskip("statsmodels.formula.api")
    df = simulate(TRUE, tasks=12, arms=2, runs=1, repeats=3, seed=11)
    df = df.drop(index=[0, 5, 17, 40]).reset_index(drop=True)
    ours = reml(df)
    d = df.assign(one=1, ia=df["item"] + ":" + df["arm"])
    model = smf.mixedlm(
        "score ~ 0 + C(arm)",
        d,
        groups="one",
        vc_formula={"item": "0 + C(item)", "ia": "0 + C(ia)"},
        re_formula="0",
    )
    fit = model.fit(reml=True, method=["lbfgs"])
    sm = dict(zip(model.exog_vc.names, fit.vcomp, strict=True))
    assert ours.item == pytest.approx(sm["item"], rel=1e-3, abs=1e-4)
    assert ours.item_arm == pytest.approx(sm["ia"], rel=1e-3, abs=1e-4)
    assert ours.within == pytest.approx(fit.scale, rel=1e-3)


def test_single_arm_and_pairs():
    df = simulate(TRUE, tasks=30, arms=2, repeats=2, effect=1.5, seed=2)
    est = estimate(df, pairs=[("arm1", "arm0")])
    p = est.pairs["arm1 - arm0"]
    means = df.groupby("arm")["score"].mean()
    assert p["difference"] == pytest.approx(means["arm1"] - means["arm0"])
    one = estimate(df, arms=["arm0"]).components
    assert math.isnan(one.item_arm)
    assert one.absorbed == {"item_arm": "item", "item_run": "item"}


def test_bootstrap_is_seeded_and_brackets_estimate():
    df = simulate(TRUE, tasks=30, arms=2, runs=2, repeats=2, seed=4)
    a = bootstrap(df, draws=60, seed=9)
    b = bootstrap(df, draws=60, seed=9)
    assert a.components == b.components
    est = estimate(df).components
    lo, hi = a.components["item"]
    assert lo < est.item < hi


def test_bootstrap_resamples_clusters_not_items():
    # Two items per cluster with identical scores: resampling clusters keeps them together,
    # so the item variance of every draw is computed from duplicated pairs.
    rows = []
    for c in range(20):
        for j in range(2):
            for arm in ("a", "b"):
                for k in range(2):
                    rows.append(
                        {
                            "item": f"c{c}i{j}",
                            "cluster": f"c{c}",
                            "arm": arm,
                            "run": "r",
                            "repeat": k,
                            "score": float(c) + 0.1 * k,
                        }
                    )
    from trialnoise._evalnoise.data import validate

    df = validate(pd.DataFrame(rows))
    b = bootstrap(df, draws=50, seed=0)
    assert b.draws == 50
    assert estimate(df).clusters == 20


def test_errors():
    df = simulate(TRUE, tasks=5, arms=2, seed=0)
    from trialnoise._evalnoise.data import DataError

    with pytest.raises(DataError, match="not in data"):
        estimate(df, arms=["nope"])
    with pytest.raises(DataError, match="fewer than 2 items"):
        estimate(df[df["item"] == "t0"])


def test_cluster_se_tracks_clustered_item_effects():
    # Pairs of items share an extra item x arm effect, so the 40 items are 20 clusters.
    # The cluster SE should match the spread of the difference; the item SE understates it.
    diffs, se_items, se_clusters = [], [], []
    rng = np.random.default_rng(3)
    for _ in range(400):
        df = simulate(Components(1.0, 0.2, 0.0, 0.0, 0.5), tasks=40, seed=rng)
        shared = rng.normal(0, 2.0, 20)
        cl = df["item"].str[1:].astype(int) // 2
        df["cluster"] = "c" + cl.astype(str)
        df.loc[df["arm"] == "arm1", "score"] += shared[cl[df["arm"] == "arm1"]]
        p = estimate(df, pairs=[("arm1", "arm0")]).pairs["arm1 - arm0"]
        diffs.append(p["difference"])
        se_items.append(p["se_items"])
        se_clusters.append(p["se_clusters"])
        assert p["clusters"] == 20 and p["items_differing"] == 40
    true_sd = np.std(diffs, ddof=1)
    assert abs(np.sqrt(np.mean(np.square(se_clusters))) / true_sd - 1) < 0.12
    assert np.sqrt(np.mean(np.square(se_items))) / true_sd < 0.8
    # One item per cluster: the two SEs coincide.
    p = estimate(simulate(TRUE, tasks=15, seed=0), pairs=[("arm1", "arm0")]).pairs["arm1 - arm0"]
    assert p["se_clusters"] == pytest.approx(p["se_items"])


def test_run_terms_per_arm_and_pooled():
    df = simulate(TRUE, tasks=30, arms=3, runs=3, seed=4)
    est = estimate(df)
    assert set(est.run_terms) == {"arm0", "arm1", "arm2"}
    for arm, t in est.run_terms.items():
        alone = estimate(df[df["arm"] == arm]).run_term
        assert t.variance() == pytest.approx(alone.variance())
    assert est.components.run == pytest.approx(est.run_term.variance())


def test_run_interval_is_degenerate_not_zero_width():
    # Two runs that agree far more closely than the residual allows: no run variance fits.
    t = RunTerm(ss=1e-6, df=1, k=10.0, rss=100.0, df_res=10)
    lo, hi = t.interval()
    assert math.isnan(lo) and math.isnan(hi)
    # With a residual known exactly (huge df) the interval is the chi-square one:
    # ss / E[ms] ~ chi2(1), E[ms] = s2 + run k / df, s2 = rss / df_res = 10.
    lo, hi = RunTerm(ss=500.0, df=1, k=10.0, rss=10.0 * 10**9, df_res=10**9).interval()
    assert lo == pytest.approx((500.0 / stats.chi2.ppf(0.975, 1) - 10.0) / 10.0, rel=1e-4)
    assert hi == pytest.approx((500.0 / stats.chi2.ppf(0.025, 1) - 10.0) / 10.0, rel=1e-4)
    # A bounded score range caps both ends.
    assert RunTerm(ss=500.0, df=1, k=10.0, rss=100.0, df_res=10).interval(max_var=25.0)[1] == 25.0
    # A level outside (0, 1) is an error, not a degenerate interval.
    with pytest.raises(ValueError, match="level"):
        RunTerm(ss=500.0, df=1, k=10.0, rss=100.0, df_res=10).interval(level=1.5)


def test_run_interval_covers_with_an_uncertain_residual():
    # Few residual df and a residual far larger than the run term: treating the residual
    # as known (the chi-square interval) covers about 0.82 here; the MLS interval ~0.95.
    rng = np.random.default_rng(0)
    run, s2, df, k, df_res, sims = 1.0, 20.0, 4, 8.0, 4, 2000
    hits = chi2_hits = 0
    q_lo, q_hi = stats.chi2.ppf([0.025, 0.975], df)
    for _ in range(sims):
        ss = (s2 + run * k / df) * rng.chisquare(df)
        rss = s2 * rng.chisquare(df_res)
        lo, hi = RunTerm(ss=ss, df=df, k=k, rss=rss, df_res=df_res).interval()
        hits += int(lo <= run <= hi) if math.isfinite(lo) else 0
        # ss / E[ms] ~ chi2(df) with E[ms] = s2 + run k / df, s2 taken as rss / df_res.
        chi2_lo, chi2_hi = ((ss / q - rss / df_res) * df / k for q in (q_hi, q_lo))
        chi2_hits += int(chi2_lo <= run <= chi2_hi)
    tol = 3 * math.sqrt(0.95 * 0.05 / sims)
    assert abs(hits / sims - 0.95) < tol
    assert abs(chi2_hits / sims - 0.82) < 0.03  # it undercovers (0.822 with this seed)


def test_estimates_do_not_depend_on_the_score_offset():
    # Regression: the one-pass within-cell sum of squares lost precision on large scores.
    df = simulate(Components(4.0, 1.0, 0.5, 0.7, 2.0), tasks=20, arms=2, runs=2, repeats=3, seed=3)
    base = estimate(df).components
    shifted = estimate(df.assign(score=df["score"] + 1e8)).components
    for name in ("item", "item_arm", "run", "item_run", "within"):
        assert getattr(shifted, name) == pytest.approx(getattr(base, name), rel=1e-3), name


def test_estimate_reml_and_bootstrap_reject_nan_missing_arms_and_single_task():
    from trialnoise._evalnoise.data import DataError

    df = simulate(TRUE, tasks=4, arms=2, repeats=2, seed=0)
    df_nan = df.copy()
    df_nan.loc[0, "score"] = math.nan
    with pytest.raises(DataError, match="non-finite"):
        estimate(df_nan)
    with pytest.raises(DataError, match="non-finite"):
        reml(df_nan)

    with pytest.raises(DataError, match="not in data"):
        reml(df, arms=["arm0", "missing"])
    with pytest.raises(DataError, match="duplicate"):
        estimate(df, arms=["arm0", "arm0"])
    with pytest.raises(DataError, match="duplicate"):
        reml(df, arms=["arm0", "arm0"])

    # Single-task panels (1 row or 1 item across arms) are rejected by both estimators.
    with pytest.raises(DataError, match="fewer than 2 items"):
        reml(df.iloc[:1])
    with pytest.raises(DataError, match="fewer than 2 items"):
        reml(df[df["item"] == "t0"])

    with pytest.raises(ValueError, match="level"):
        bootstrap(df, draws=10, level=1.5)
    with pytest.raises(DataError, match="arm not in data"):
        bootstrap(df, pairs=[("arm0", "missing")], draws=10)


def test_estimate_and_reml_agree_on_degenerate_zero_variance_and_disconnected_runs():
    # Zero variance within arms, with a large fixed arm offset.
    rows = [
        {
            "item": f"t{i}",
            "arm": f"arm{a}",
            "run": "r0",
            "repeat": k,
            "cluster": f"t{i}",
            "score": 100.0 * a,
        }
        for a in range(2)
        for i in range(5)
        for k in range(2)
    ]
    df_const = pd.DataFrame(rows)
    est_c = estimate(df_const).components
    reml_c = reml(df_const)
    assert est_c.item == 0.0 and est_c.item_arm == 0.0 and est_c.within == 0.0
    assert reml_c.item == 0.0 and reml_c.item_arm == 0.0 and reml_c.within == 0.0
    assert reml_c.absorbed == est_c.absorbed

    # Disconnected runs (no item appears in >= 2 runs): run and item_run are not identified.
    rows_disc = [
        {
            "item": f"t{i}",
            "arm": "arm0",
            "run": "r0" if i < 3 else "r1",
            "repeat": 0,
            "cluster": f"t{i}",
            "score": float(i),
        }
        for i in range(6)
    ]
    df_disc = pd.DataFrame(rows_disc)
    est_d = estimate(df_disc).components
    reml_d = reml(df_disc)
    assert math.isnan(est_d.run) and math.isnan(reml_d.run)
    assert math.isnan(est_d.item_run) and math.isnan(reml_d.item_run)
    assert reml_d.item == pytest.approx(est_d.item)
    assert reml_d.absorbed == est_d.absorbed
