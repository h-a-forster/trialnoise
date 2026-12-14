"""REML cross-check of the moment estimates.

All random effects are crossed, so the marginal covariance is dense:
``V = s2 I + sum_k s_k Z_k Z_k'``. The restricted log-likelihood is maximised over the
variances with L-BFGS-B and analytic gradients. This is O(n^3) per evaluation and meant for
the few thousand trials of an agent eval, not for large benchmarks. The test suite checks
it against statsmodels' MixedLM on small tables.

Only components the layout identifies are fitted, and the result follows the same
absorbed-component convention as :func:`trialnoise._evalnoise.components.estimate`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import linalg, optimize

from trialnoise._evalnoise.components import NAN, Components, RunTerm, _cells, _run_fit
from trialnoise._evalnoise.data import DataError

MAX_TRIALS = 6000


def _joined(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pair two label columns (object strings on pandas 2, where np.char.add refuses them)."""
    return (pd.Series(a) + "\x1f" + pd.Series(b)).to_numpy()


def reml(df: pd.DataFrame, arms: Sequence[str] | None = None) -> Components:
    """REML point estimates (not bootstrapped)."""
    required = ("item", "arm", "run", "score")
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise DataError(f"missing column(s): {', '.join(missing_cols)}")
    if arms is not None:
        if len(set(arms)) != len(arms):
            raise DataError("duplicate arm(s) in arms")
        missing = sorted(set(arms) - set(df["arm"]))
        if missing:
            raise DataError(f"arm(s) not in data: {', '.join(missing)}")
        df = df[df["arm"].isin(list(arms))]
    n = len(df)
    if n == 0:
        raise DataError("no trials")
    if n > MAX_TRIALS:
        raise DataError(f"{n} trials: the dense REML cross-check is limited to {MAX_TRIALS}")
    for col in ("item", "arm", "run"):
        if df[col].isna().any():
            raise DataError(f"{col}: missing value(s)")
    y = df["score"].to_numpy(float)
    if not np.all(np.isfinite(y)):
        raise DataError("score: non-finite value(s)")
    arm = df["arm"].astype(str).to_numpy()
    item = df["item"].astype(str).to_numpy()
    if len(np.unique(item)) < 2:
        raise DataError("fewer than 2 items")
    run = _joined(arm, df["run"].astype(str).to_numpy())
    n_arms = len(np.unique(arm))
    arm_codes = pd.factorize(arm, sort=True)[0]
    item_codes = pd.factorize(item, sort=True)[0]
    run_codes = pd.factorize(run, sort=True)[0]
    ca, ci, cr, _, cm, _ = _cells(arm_codes, item_codes, run_codes, y)
    run_terms = []
    for a in range(n_arms):
        sel = ca == a
        if len(np.unique(cr[sel])) >= 2:
            ss, dfr, k, rss, dfe, _, _ = _run_fit(ci[sel], cr[sel], cm[sel])
            run_terms.append(RunTerm(ss, dfr, k, rss, dfe))
    has_runs = RunTerm.pool(run_terms).identified()
    cell = _joined(run, item)
    has_reps = len(np.unique(cell)) < n

    if n_arms == 1 and not (has_runs or has_reps):
        # One trial per item: item variance and trial noise are one number.
        return Components(
            item=float(np.var(y, ddof=1)),
            absorbed={"item_arm": "item", "item_run": "item", "within": "item"},
        )
    factors = {"item": item}
    if n_arms > 1 and (has_runs or has_reps):
        factors["item_arm"] = _joined(item, arm)
    if has_runs:
        factors["run"] = run
    if has_runs and has_reps:
        factors["item_run"] = _joined(item, run)
    names = list(factors)
    y_res = y - pd.Series(y).groupby(arm).transform("mean").to_numpy()
    if float(np.var(y_res)) == 0.0:
        est = dict.fromkeys(names, 0.0)
        resid = 0.0
    else:
        codes = [pd.factorize(factors[k])[0] for k in names]
        zz = [c[:, None] == c[None, :] for c in codes]
        x = pd.get_dummies(arm).to_numpy(float) if n_arms > 1 else np.ones((n, 1))
        fit = _maximise(y, x, codes, zz, scale=float(np.var(y_res)))
        est = dict(zip(names, fit[:-1], strict=True))
        resid = float(fit[-1])

    item_v = est.get("item", NAN)
    item_arm = est.get("item_arm", NAN)
    run_v = est.get("run", NAN)
    absorbed: dict[str, str] = {} if n_arms > 1 else {"item_arm": "item"}
    target = "item_arm" if n_arms > 1 else "item"
    if has_runs and has_reps:
        item_run, within = est["item_run"], resid
    elif has_runs:
        item_run, within = resid, NAN
        absorbed["within"] = "item_run"
    elif has_reps:
        item_run, within = NAN, resid
        absorbed["item_run"] = target
    else:
        item_run, within = NAN, NAN
        absorbed["item_run"] = target
        absorbed["within"] = target
        item_arm = resid
    return Components(
        item=item_v,
        item_arm=item_arm,
        run=run_v,
        item_run=item_run,
        within=within,
        absorbed=absorbed,
    )


def _maximise(
    y: np.ndarray,
    x: np.ndarray,
    codes: list[np.ndarray],
    zz: list[np.ndarray],
    *,
    scale: float | None = None,
) -> np.ndarray:
    n = len(y)
    scale = (float(np.var(y)) if scale is None else scale) or 1.0
    yz = y / np.sqrt(scale)
    eye = np.eye(n)

    def parts(theta: np.ndarray) -> tuple[float, np.ndarray]:
        v = theta[-1] * eye
        for t, z in zip(theta[:-1], zz, strict=True):
            v += t * z
        c = linalg.cho_factor(v, lower=True)
        vi = linalg.cho_solve(c, eye)
        vix = vi @ x
        xvx = x.T @ vix
        cx = linalg.cho_factor(xvx, lower=True)
        p = vi - vix @ linalg.cho_solve(cx, vix.T)
        py = p @ yz
        logdet = 2.0 * np.sum(np.log(np.diag(c[0]))) + 2.0 * np.sum(np.log(np.diag(cx[0])))
        nll = 0.5 * (logdet + float(yz @ py))
        grad = np.empty(len(theta))
        for k, (code, z) in enumerate(zip(codes, zz, strict=True)):
            s = np.bincount(code, weights=py)
            grad[k] = 0.5 * (float(np.sum(p[z])) - float(s @ s))
        grad[-1] = 0.5 * (float(np.trace(p)) - float(py @ py))
        return nll, grad

    k = len(zz)
    start = np.full(k + 1, 1.0 / (k + 1))
    bounds = [(0.0, None)] * k + [(1e-8, None)]
    res = optimize.minimize(
        parts, start, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500}
    )
    if not res.success:
        raise DataError(f"REML did not converge: {res.message}")
    return res.x * scale
