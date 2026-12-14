"""Generate publication-grade figures for README.md from committed results/v1 outputs.

Run via:
    uv run --with matplotlib python scripts/generate_figures.py

Every plotted number is read directly from ``results/v1`` (or computed via
``trialnoise.planner`` from ``results/v1/planner.json``) so figures stay 100% consistent
with the study tables and README.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from trialnoise import planner as pl
from trialnoise._evalnoise.power import Design, mde

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "v1"
OUT_DIR = ROOT / "docs" / "figures"

# Okabe-Ito colorblind-safe palette
BLUE = "#0072B2"
VERMILION = "#D55E00"
TEAL = "#009E73"
AMBER = "#E69F00"
SKY = "#56B4E9"
PURPLE = "#CC79A7"
SLATE = "#334155"
MUTED = "#64748B"
GRID = "#E2E8F0"
BAND_FILL = "#E0F2FE"


def _configure_style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.dpi": 300,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.labelcolor": SLATE,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "xtick.color": SLATE,
            "ytick.color": SLATE,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CBD5E1",
            "legend.fontsize": 8.4,
        }
    )


def _clean_ax(ax: plt.Axes, *, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="--", linewidth=0.7, color=GRID, zorder=0)
    ax.set_axisbelow(True)


def make_variance_and_mde(summary: dict, planner_data: dict) -> Path:
    """Figure 1: Trial variance decomposition and MDE curves (more tasks beat more trials)."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.4, 4.8), gridspec_kw={"width_ratios": [1.02, 1.18]}
    )

    # --- Panel A: Variance shares with 95% tasks+cells CIs ---
    comp = summary["components"]
    vals = comp["values"]
    cis = comp["tasks_and_cells"]

    order = [
        ("cell", "Cell\n(scaffold × model)", SKY),
        ("task_cell", "Task × cell\n(interaction)", AMBER),
        ("task", "Task\n(difficulty)", BLUE),
        ("trial", "Trial\n(within-task)", VERMILION),
    ]
    y_pos = np.arange(len(order))
    shares = [100.0 * vals[f"share_{k}"] for k, _, _ in order]
    err_lo = [100.0 * (vals[f"share_{k}"] - cis[f"share_{k}"][0]) for k, _, _ in order]
    err_hi = [100.0 * (cis[f"share_{k}"][1] - vals[f"share_{k}"]) for k, _, _ in order]
    sds = [100.0 * math.sqrt(vals[k]) for k, _, _ in order]
    colors = [c for _, _, c in order]
    labels = [lbl for _, lbl, _ in order]

    _clean_ax(ax1, grid_axis="x")
    ax1.barh(y_pos, shares, height=0.56, color=colors, alpha=0.92, edgecolor="none", zorder=3)
    ax1.errorbar(
        shares,
        y_pos,
        xerr=[err_lo, err_hi],
        fmt="none",
        ecolor=SLATE,
        elinewidth=1.4,
        capsize=3.5,
        capthick=1.2,
        zorder=4,
    )
    for y, s, hi, sd in zip(y_pos, shares, err_hi, sds, strict=True):
        ax1.text(
            s + hi + 1.2,
            y,
            f"{s:.1f}%  (SD {sd:.1f} pp)",
            va="center",
            ha="left",
            fontsize=8.6,
            color=SLATE,
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.set_xlim(0, 66)
    ax1.set_xlabel("Share of single-trial variance (%)")
    ax1.set_title(
        "A. Variance of one trial (108 cells × 89 tasks, 46,830 trials)", pad=10, loc="left"
    )

    icc1 = vals["icc1"]
    icc1_lo, icc1_hi = cis["icc1"]
    icc5 = vals["icc1_k"]
    icc5_lo, icc5_hi = cis["icc1_k"]
    ax1.text(
        0.98,
        0.06,
        f"ICC(1) = {icc1:.2f} [{icc1_lo:.2f}, {icc1_hi:.2f}]\n"
        f"ICC(1,5) = {icc5:.2f} [{icc5_lo:.2f}, {icc5_hi:.2f}]",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.3,
        color=SLATE,
        bbox={"boxstyle": "round,pad=0.42", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )

    # --- Panel B: MDE vs tasks (high band, population target) ---
    _clean_ax(ax2, grid_axis="both")
    task_grid = np.array([50, 65, 89, 115, 150, 200, 300, 450, 717, 1008])

    r_same = pl.resolved(planner_data["strata"]["same-model/high"], "population", 0.0, math.inf)
    r_neith = pl.resolved(planner_data["strata"]["neither/high"], "population", 0.0, math.inf)

    mde_neith_k5 = [100.0 * mde(r_neith, Design(int(t), 1, 5)) for t in task_grid]
    mde_same_k5 = [100.0 * mde(r_same, Design(int(t), 1, 5)) for t in task_grid]
    mde_same_k10 = [100.0 * mde(r_same, Design(int(t), 1, 10)) for t in task_grid]

    ax2.plot(
        task_grid,
        mde_neith_k5,
        color=VERMILION,
        linewidth=2.2,
        marker="s",
        markersize=4.5,
        label="Different scaffold & model (5 trials/task)",
        zorder=4,
    )
    ax2.plot(
        task_grid,
        mde_same_k5,
        color=BLUE,
        linewidth=2.2,
        marker="o",
        markersize=4.8,
        label="Same model, two scaffolds (5 trials/task)",
        zorder=5,
    )
    ax2.plot(
        task_grid,
        mde_same_k10,
        color=TEAL,
        linewidth=2.0,
        linestyle="--",
        marker="^",
        markersize=4.5,
        label="Same model, two scaffolds (10 trials/task)",
        zorder=4,
    )

    ax2.axhline(3.0, color=MUTED, linestyle=":", linewidth=1.3, zorder=2)
    ax2.text(51, 3.25, "3-point gap target", fontsize=8.3, color=MUTED, style="italic")

    mde_89_5 = 100.0 * mde(r_same, Design(89, 1, 5))
    mde_89_10 = 100.0 * mde(r_same, Design(89, 1, 10))
    mde_150_5 = 100.0 * mde(r_same, Design(150, 1, 5))
    mde_89_5_n = 100.0 * mde(r_neith, Design(89, 1, 5))

    ax2.annotate(
        f"TB2 baseline (89×5):\n{mde_89_5:.1f}–{mde_89_5_n:.1f} pp",
        xy=(89, mde_89_5_n),
        xytext=(120, 11.1),
        fontsize=8.3,
        color=SLATE,
        arrowprops={
            "arrowstyle": "->",
            "color": SLATE,
            "lw": 1.0,
            "connectionstyle": "arc3,rad=0.12",
        },
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#FFF7ED", "edgecolor": "#FDBA74"},
    )
    ax2.annotate(
        f"89×10 = {mde_89_10:.1f} pp\n(890 trials/arm)",
        xy=(89, mde_89_10),
        xytext=(52, 5.15),
        fontsize=8.1,
        color=TEAL,
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.0},
    )
    ax2.annotate(
        f"150×5 = {mde_150_5:.1f} pp\n(750 trials/arm — cheaper\nand lower MDE than 89×10)",
        xy=(150, mde_150_5),
        xytext=(235, 7.45),
        fontsize=8.1,
        color=BLUE,
        arrowprops={
            "arrowstyle": "->",
            "color": BLUE,
            "lw": 1.0,
            "connectionstyle": "arc3,rad=0.10",
        },
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#F0F9FF", "edgecolor": "#7DD3FC"},
    )
    ax2.annotate(
        "717 tasks",
        xy=(717, 3.0),
        xytext=(485, 1.45),
        fontsize=8.2,
        color=BLUE,
        arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 0.9},
    )

    ax2.set_xscale("log")
    ax2.set_xticks([50, 89, 150, 300, 717, 1008])
    ax2.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax2.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax2.set_xlim(46, 1150)
    ax2.set_ylim(0.8, 16.4)
    ax2.set_xlabel("Number of tasks (log scale)")
    ax2.set_ylabel("Minimum detectable effect (pp)")
    ax2.set_title("B. More tasks beat more trials (≥60% pass rate, 80% power)", pad=10, loc="left")
    ax2.legend(loc="upper right", framealpha=0.96)

    fig.tight_layout(w_pad=2.4)
    out = OUT_DIR / "variance_and_mde.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_scaffold_vs_model(summary: dict) -> Path:
    """Figure 2: Frontier cut sweep (selection removes model SD) & largest model spans."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.4, 4.9), gridspec_kw={"width_ratios": [1.02, 1.16]}
    )

    # --- Panel A: Model SD vs Scaffold SD across score cuts ---
    sc = summary["scaffold"]
    sweep = sc["frontier_sweep"]
    all_m = sc["all-models"]

    cuts = [
        ("All\n(18)", all_m),
        ("≥40%\n(10)", sweep["0.40"]),
        ("≥45%\n(7)", sweep["0.45"]),
        ("≥50%*\n(6)", sweep["0.50"]),
        ("≥60%\n(4)", sweep["0.60"]),
    ]
    x = np.arange(len(cuts))
    model_sd = [100.0 * math.sqrt(row["model"]) for _, row in cuts]
    scaff_sd = [100.0 * math.sqrt(row["scaffold_within_model"]) for _, row in cuts]
    shares = [100.0 * row["share_scaffold"] for _, row in cuts]

    _clean_ax(ax1, grid_axis="y")
    ax1.plot(
        x,
        model_sd,
        color=BLUE,
        linewidth=2.4,
        marker="o",
        markersize=7,
        label="Model SD (pp)",
        zorder=4,
    )
    ax1.plot(
        x,
        scaff_sd,
        color=VERMILION,
        linewidth=2.4,
        marker="s",
        markersize=6.5,
        label="Scaffold-within-model SD (pp)",
        zorder=4,
    )

    for xi, m_val, s_val, sh in zip(x, model_sd, scaff_sd, shares, strict=True):
        ax1.text(
            xi,
            m_val + 0.85,
            f"{m_val:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.6,
            color=BLUE,
            fontweight="bold",
        )
        ax1.text(
            xi,
            s_val - 0.75,
            f"{s_val:.1f}",
            ha="center",
            va="top",
            fontsize=8.6,
            color=VERMILION,
            fontweight="bold",
        )
        ax1.text(
            xi,
            0.45,
            f"{sh:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.1,
            color=SLATE,
            bbox={"boxstyle": "round,pad=0.24", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
        )

    ax1.text(
        -0.42,
        1.78,
        "Scaffold share:",
        ha="left",
        va="bottom",
        fontsize=8.0,
        color=MUTED,
        style="italic",
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for lbl, _ in cuts], fontsize=8.7)
    ax1.set_ylim(-0.2, 22.0)
    ax1.set_xlim(-0.48, 4.48)
    ax1.set_ylabel("Standard deviation across cells (pp)")
    ax1.set_xlabel("Model pass-rate cut (count; *50% and 55% select same 6)")
    ax1.set_title(
        "A. Filtering to frontier models shrinks model SD, not scaffold SD", pad=10, loc="left"
    )
    ax1.legend(loc="upper right")

    # --- Panel B: Largest spans of one model across scaffolds ---
    spans = sorted(all_m["spans"].items(), key=lambda kv: -kv[1]["span"])[:8]
    spans = list(reversed(spans))  # Largest at top
    y_pos = np.arange(len(spans))

    _clean_ax(ax2, grid_axis="x")
    for y, (_model, row) in enumerate(spans):
        lo = 100.0 * row["low"]
        hi = 100.0 * row["high"]
        span = 100.0 * row["span"]
        n_sc = int(row["scaffolds"])
        ax2.hlines(y, lo, hi, color=BLUE, linewidth=2.6, alpha=0.85, zorder=3)
        ax2.scatter([lo], [y], color="#FFFFFF", edgecolor=BLUE, s=52, linewidth=1.8, zorder=4)
        ax2.scatter([hi], [y], color=BLUE, edgecolor=BLUE, s=52, zorder=4)
        ax2.text(
            hi + 1.7,
            y,
            f"+{span:.1f} pp ({n_sc} scaffolds)",
            va="center",
            ha="left",
            fontsize=8.4,
            color=SLATE,
        )

    ax2.scatter(
        [], [], color="#FFFFFF", edgecolor=BLUE, s=46, linewidth=1.8, label="Lowest scaffold"
    )
    ax2.scatter([], [], color=BLUE, edgecolor=BLUE, s=46, label="Highest scaffold")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([m for m, _ in spans], fontsize=8.9)
    ax2.set_xlim(5, 111)
    ax2.set_ylim(-0.65, 8.15)
    ax2.set_xlabel("Cell pass rate (%)")
    ax2.set_title("B. Largest pass-rate spans of one model across scaffolds", pad=10, loc="left")
    ax2.legend(loc="upper right", ncol=2, framealpha=0.96, columnspacing=1.0, handletextpad=0.4)

    fig.tight_layout(w_pad=2.4)
    out = OUT_DIR / "scaffold_vs_model.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_heldout_and_pairs(summary: dict, heldout: pd.DataFrame, pairs_df: pd.DataFrame) -> Path:
    """Figure 3: Out-of-sample calculator check and adjacent leaderboard rank gaps."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.4, 4.8), gridspec_kw={"width_ratios": [1.05, 1.1]}
    )

    # --- Panel A: Out-of-sample SE calibration ---
    _clean_ax(ax1, grid_axis="both")
    h_sum = summary["heldout"]

    x_lo, x_hi = 2.75, 4.05
    y_lo, y_hi = 1.65, 5.05
    diag = np.linspace(x_lo, x_hi, 100)
    ax1.fill_between(
        diag,
        0.8 * diag,
        1.2 * diag,
        color=BAND_FILL,
        alpha=0.65,
        label="±20% accuracy band",
        zorder=1,
    )
    ax1.plot(
        diag,
        diag,
        color=SLATE,
        linestyle="--",
        linewidth=1.3,
        label="Perfect calibration (1:1)",
        zorder=2,
    )

    styles = [
        (
            "neither",
            f"Different scaffold & model (n={h_sum['by_comparison']['neither']['pairs']})",
            BLUE,
            "o",
            0.55,
        ),
        (
            "same-model",
            f"Same model (n={h_sum['by_comparison']['same-model']['pairs']})",
            VERMILION,
            "^",
            0.85,
        ),
        (
            "same-scaffold",
            f"Same scaffold (n={h_sum['by_comparison']['same-scaffold']['pairs']})",
            TEAL,
            "D",
            0.95,
        ),
    ]
    for comp, lbl, color, marker, alpha in styles:
        sub = heldout[heldout["comparison"] == comp]
        ax1.scatter(
            100.0 * sub["se_predicted"],
            100.0 * sub["se_observed"],
            c=color,
            marker=marker,
            s=30 if comp != "same-scaffold" else 50,
            alpha=alpha,
            edgecolors="#FFFFFF",
            linewidths=0.4,
            label=lbl,
            zorder=4 if comp != "neither" else 3,
        )

    ax1.set_xlim(x_lo, x_hi)
    ax1.set_ylim(y_lo, y_hi)
    ax1.set_xlabel("Predicted paired SE (pp)")
    ax1.set_ylabel("Observed paired SE (pp)")
    ax1.set_title(
        "A. Out-of-sample check: 252 near pairs (39 unseen submissions)", pad=10, loc="left"
    )
    ax1.legend(loc="upper left", fontsize=7.9, framealpha=0.96)
    ax1.text(
        0.97,
        0.04,
        f"Median obs/pred = {h_sum['median_ratio']:.2f}\n"
        f"5th–95th pct = {h_sum['ratio_q05']:.2f}–{h_sum['ratio_q95']:.2f}\n"
        f"{100 * h_sum['within_20pct']:.0f}% within ±20%",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.2,
        color=SLATE,
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )

    # --- Panel B: Adjacent gaps vs separation thresholds ---
    _clean_ax(ax2, grid_axis="x")
    rng = np.random.default_rng(42)

    all_adj = 100.0 * pairs_df[pairs_df["universe"] == "all-cells"]["gap"].to_numpy()
    best_adj = 100.0 * pairs_df[pairs_df["universe"] == "scaffold-best"]["gap"].to_numpy()
    p_all = summary["pairs"]["all_cells"]
    p_best = summary["pairs"]["scaffold_best"]

    y_all = np.zeros_like(all_adj) + rng.uniform(-0.17, 0.17, size=len(all_adj))
    y_best = np.ones_like(best_adj) + rng.uniform(-0.15, 0.15, size=len(best_adj))

    ax2.scatter(all_adj, y_all, color=BLUE, alpha=0.55, s=26, edgecolors="none", zorder=3)
    ax2.scatter(
        best_adj,
        y_best,
        color=TEAL,
        alpha=0.78,
        s=36,
        edgecolors="#FFFFFF",
        linewidths=0.4,
        zorder=3,
    )

    med_all = 100.0 * p_all["median_gap"]
    med_best = 100.0 * p_best["median_gap"]
    ax2.vlines(med_all, -0.26, 0.26, color=SLATE, linewidth=2.3, zorder=5)
    ax2.vlines(med_best, 0.74, 1.26, color=SLATE, linewidth=2.3, zorder=5)
    ax2.text(
        med_all + 0.22,
        -0.31,
        f"median {med_all:.2f} pp (0 / {p_all['pairs']} Holm)",
        fontsize=8.2,
        color=SLATE,
        va="top",
        bbox={
            "boxstyle": "round,pad=0.18",
            "facecolor": "#FFFFFF",
            "edgecolor": "none",
            "alpha": 0.9,
        },
        zorder=6,
    )
    ax2.text(
        med_best + 0.22,
        0.66,
        f"median {med_best:.2f} pp (0 / {p_best['pairs']} Holm)",
        fontsize=8.2,
        color=SLATE,
        va="top",
        bbox={
            "boxstyle": "round,pad=0.18",
            "facecolor": "#FFFFFF",
            "edgecolor": "none",
            "alpha": 0.9,
        },
        zorder=6,
    )

    med_se = 100.0 * p_all["median_se_task"]
    mde_lo = 100.0 * summary["reference_mde"]["same-model/high|t89|k5"]["mde"]
    mde_hi = 100.0 * summary["reference_mde"]["neither/high|t89|k5"]["mde"]
    min_holm = 100.0 * p_all["all_pairs"]["smallest_gap_holm"]

    ax2.axvline(med_se, color=AMBER, linestyle="--", linewidth=1.6, zorder=2)
    ax2.axvspan(mde_lo, mde_hi, color="#FEE2E2", alpha=0.65, zorder=1)
    ax2.axvline(min_holm, color=VERMILION, linestyle="-", linewidth=1.8, zorder=2)

    ax2.text(
        med_se + 0.18,
        1.52,
        f"Median paired SE\n({med_se:.2f} pp)",
        fontsize=8.1,
        color="#B45309",
        va="top",
        ha="left",
    )
    ax2.text(
        (mde_lo + mde_hi) / 2,
        1.52,
        f"89×5 MDE\n({mde_lo:.1f}–{mde_hi:.1f} pp)",
        fontsize=8.0,
        color=VERMILION,
        va="top",
        ha="center",
    )
    ax2.text(
        min_holm + 0.20,
        0.05,
        f"Smallest Holm-\nseparated pair\n({min_holm:.1f} pp)",
        fontsize=8.1,
        color=VERMILION,
        va="center",
        ha="left",
    )

    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(
        [f"All adjacent cells\n(n={p_all['pairs']})", f"Best per scaffold\n(n={p_best['pairs']})"],
        fontsize=9,
    )
    ax2.set_xlim(-0.3, 14.3)
    ax2.set_ylim(-0.62, 1.65)
    ax2.set_xlabel("Observed gap between adjacent ranked agents (pp)")
    ax2.set_title("B. Adjacent ranks sit far below the noise floor", pad=10, loc="left")

    fig.tight_layout(w_pad=2.4)
    out = OUT_DIR / "heldout_calibration.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_passk_precision(passk_data: dict) -> Path:
    """Figure 4: pass^k plug-in bias vs interval half-width, and trials needed for +-5 pp."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.4, 4.7), gridspec_kw={"width_ratios": [1.08, 1.05]}
    )

    # --- Panel A: Bias vs 95% half-widths on TB2 ---
    _clean_ax(ax1, grid_axis="y")
    by_k = passk_data["by_k"]
    ks = [1, 2, 3, 4, 5]
    x = np.arange(len(ks))

    bias_med = [100.0 * by_k[str(k)]["pow_bias_median"] for k in ks]
    bias_max = [100.0 * by_k[str(k)]["pow_bias_max"] for k in ks]
    half_pop = [100.0 * by_k[str(k)]["pow_half_median"] for k in ks]
    half_sure = [100.0 * by_k[str(k)]["pow_sure_median"] for k in ks]
    cells = [by_k[str(k)]["cells"] for k in ks]

    ax1.bar(
        x,
        bias_med,
        width=0.44,
        color=AMBER,
        alpha=0.88,
        label="Plug-in bias, median (pp)",
        zorder=3,
    )
    ax1.scatter(
        x[1:],
        bias_max[1:],
        color=VERMILION,
        marker="D",
        s=40,
        zorder=5,
        label="Plug-in bias, max cell (pp)",
    )
    ax1.plot(
        x,
        half_pop,
        color=BLUE,
        linewidth=2.3,
        marker="o",
        markersize=6.5,
        label="95% half-width, tasks like these (±pp)",
        zorder=4,
    )
    ax1.plot(
        x,
        half_sure,
        color=PURPLE,
        linewidth=2.1,
        linestyle="--",
        marker="^",
        markersize=6.2,
        label="95% half-width, fixed tasks guaranteed (±pp)",
        zorder=4,
    )

    for xi in range(1, len(ks)):
        ax1.text(
            xi,
            bias_med[xi] / 2,
            f"+{bias_med[xi]:.1f}",
            ha="center",
            va="center",
            fontsize=8.0,
            color="#78350F",
            fontweight="bold",
        )
    ax1.text(
        4,
        half_sure[-1] + 0.5,
        f"±{half_sure[-1]:.1f}",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color=PURPLE,
        fontweight="bold",
    )
    ax1.text(
        4,
        half_pop[-1] + 0.5,
        f"±{half_pop[-1]:.1f}",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color=BLUE,
        fontweight="bold",
    )
    ax1.text(
        4 + 0.14,
        bias_max[-1],
        f"+{bias_max[-1]:.1f} max",
        ha="left",
        va="center",
        fontsize=8.1,
        color=VERMILION,
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"k={k}\n(n={c})" for k, c in zip(ks, cells, strict=True)], fontsize=8.7)
    ax1.set_xlim(-0.5, 5.05)
    ax1.set_ylim(0, 17.8)
    ax1.set_ylabel("Magnitude (percentage points)")
    ax1.set_title("A. TB2 pass^k: missing intervals dwarf plug-in bias", pad=10, loc="left")
    ax1.legend(loc="upper left", fontsize=7.9, framealpha=0.96)

    # --- Panel B: Trials per task needed for a 10-point-wide 95% interval (89 fixed tasks) ---
    _clean_ax(ax2, grid_axis="y")
    needs = sorted([r for r in passk_data["needs"] if r["width"] == 0.1], key=lambda r: r["k"])
    nk = [r["k"] for r in needs]
    n_norm = [r["normal"] for r in needs]
    n_sure = [r["guaranteed"] for r in needs]
    xb = np.arange(len(nk))
    w = 0.36

    b1 = ax2.bar(
        xb - w / 2, n_norm, width=w, color=BLUE, alpha=0.9, label="Normal approx.", zorder=3
    )
    b2 = ax2.bar(
        xb + w / 2,
        n_sure,
        width=w,
        color=VERMILION,
        alpha=0.88,
        label="Guaranteed (Hoeffding/Bernstein)",
        zorder=3,
    )
    ax2.axhline(
        5,
        color=SLATE,
        linestyle=":",
        linewidth=1.4,
        label="Typical 5-trial eval (n = 5)",
        zorder=4,
    )

    for bars, col in ((b1, BLUE), (b2, VERMILION)):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 2.2,
                f"{int(h)}",
                ha="center",
                va="bottom",
                fontsize=8.4,
                color=col,
                fontweight="bold",
            )

    ax2.set_xticks(xb)
    ax2.set_xticklabels([f"pass^{k}" for k in nk], fontsize=9)
    ax2.set_ylim(0, 134)
    ax2.set_ylabel("Trials per task required (89 fixed tasks)")
    ax2.set_title("B. Trials/task for a ±5 pp (10-point-wide) 95% interval", pad=10, loc="left")
    ax2.legend(loc="upper left", fontsize=8.2, framealpha=0.96)

    fig.tight_layout(w_pad=2.4)
    out = OUT_DIR / "passk_precision.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    _configure_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    planner_data = json.loads((RESULTS / "planner.json").read_text(encoding="utf-8"))
    passk_data = json.loads((RESULTS / "passk.json").read_text(encoding="utf-8"))
    heldout = pd.read_csv(RESULTS / "heldout.csv")
    pairs_df = pd.read_csv(RESULTS / "pairs.csv")

    written = [
        make_variance_and_mde(summary, planner_data),
        make_scaffold_vs_model(summary),
        make_heldout_and_pairs(summary, heldout, pairs_df),
        make_passk_precision(passk_data),
    ]
    for path in written:
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
