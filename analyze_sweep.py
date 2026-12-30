"""Analyze correlations, power-law scaling, and universal invariants across the 16-run sweep."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


def fit_power_law(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Fit y = a * x^b via log-log OLS and return a, b, R^2, Pearson r (log-log), p-value."""
    mask = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    xm, ym = x[mask], y[mask]
    if xm.size < 3:
        return {"a": float("nan"), "b": float("nan"), "r2": float("nan"), "p_val": float("nan"), "n": int(xm.size)}
    lx, ly = np.log(xm), np.log(ym)
    res = stats.linregress(lx, ly)
    return {
        "a": float(np.exp(res.intercept)),
        "b": float(res.slope),
        "r2": float(res.rvalue ** 2),
        "r_loglog": float(res.rvalue),
        "p_val": float(res.pvalue),
        "n": int(xm.size),
    }


def main() -> None:
    exp_dir = Path(__file__).resolve().parent
    sweep_path = exp_dir / "sweep_exp/sweep_results.json"
    plots_dir = exp_dir / "plots"
    plots_dir.mkdir(exist_ok=True)

    raw_recs = json.load(open(sweep_path))
    recs = [r for r in raw_recs if r["converged"]]
    non_conv = [r for r in raw_recs if not r["converged"]]
    print(f"Loaded {len(raw_recs)} sweep runs ({len(recs)} converged to >=99.9%, {len(non_conv)} capped):")
    for r in non_conv:
        print(f"  [NOT CONVERGED] {r['name']}: te={r['final_te_acc']*100:.2f}% at s={r['final_step']} (R*={r['R_star']:.2f})")

    # Build clean single-factor slices (include shared anchor p73_d128_wd1_f04_s0 in every axis)
    by_name = {r["name"]: r for r in recs}
    anchor = by_name.get("p73_d128_wd1_f04_s0")

    def get_axis(axis_name: str, sort_key: str) -> list[dict[str, Any]]:
        sub = [r for r in recs if r["axis"] == axis_name]
        if anchor and all(r["name"] != anchor["name"] for r in sub):
            sub.append(anchor)
        return sorted(sub, key=lambda r: r[sort_key])

    axis_p = get_axis("p", "p")
    axis_w = get_axis("width", "d_model")
    axis_wd = get_axis("wd", "wd")
    axis_f = get_axis("frac", "train_frac")

    # Fit power laws along each axis
    targets = ["R_star", "L_star", "Q_star", "Q_over_L", "n_primary_freqs", "wl_rank_95", "we_gini_norm", "active_neuron_frac", "mean_neuron_1freq_purity", "harmonic_2k_mean_ratio", "grok_step"]
    scaling_fits: dict[str, dict[str, Any]] = {}
    print("\n=== POWER-LAW SCALING FITS (y = a * x^b) ===")
    for label, subset, xkey in [
        ("vs_p", axis_p, "p"),
        ("vs_d_model", axis_w, "d_model"),
        ("vs_wd", axis_wd, "wd"),
        ("vs_train_frac", axis_f, "train_frac"),
    ]:
        xs = np.array([r[xkey] for r in subset], dtype=np.float64)
        print(f"\n--- Axis: {label} (n={len(subset)}, x={[r[xkey] for r in subset]}) ---")
        scaling_fits[label] = {}
        for t in targets:
            ys = np.array([r[t] for r in subset], dtype=np.float64)
            fit = fit_power_law(xs, ys)
            scaling_fits[label][t] = fit
            if not math.isnan(fit["r2"]):
                sig = "***" if fit["p_val"] < 0.01 else ("**" if fit["p_val"] < 0.05 else ("*" if fit["p_val"] < 0.10 else ""))
                print(f"  {t:<26}: y = {fit['a']:7.3f} * x^({fit['b']:+.3f})  |  R²={fit['r2']:.3f}  p={fit['p_val']:.4f} {sig}")

    # Full Pearson correlation matrix across ALL converged runs
    in_cols = ["p", "d_model", "n_params", "wd", "train_frac"]
    out_cols = ["R_star", "L_star", "Q_star", "Q_over_L", "n_primary_freqs", "wl_rank_95", "we_gini_norm", "active_neuron_frac", "mean_neuron_1freq_purity", "harmonic_2k_mean_ratio", "grok_step"]
    corr_mat = np.zeros((len(in_cols), len(out_cols)))
    spearman_mat = np.zeros((len(in_cols), len(out_cols)))
    for i, ic in enumerate(in_cols):
        xv = np.array([r[ic] for r in recs], dtype=np.float64)
        for j, oc in enumerate(out_cols):
            yv = np.array([r[oc] for r in recs], dtype=np.float64)
            r_p, _ = stats.pearsonr(xv, yv)
            r_s, _ = stats.spearmanr(xv, yv)
            corr_mat[i, j] = float(r_p)
            spearman_mat[i, j] = float(r_s)

    # Check candidate universal invariants across ALL converged runs
    inv_metrics = {
        "L_balance_cv (AM-GM tightness, 0=exact)": [r["L_balance_cv"] for r in recs],
        "wl_rank_95 / (2 * n_primary_freqs)": [r["wl_rank95_over_2k"] for r in recs],
        "mean_neuron_1freq_purity": [r["mean_neuron_1freq_purity"] for r in recs],
        "harmonic_2k_mean_ratio": [r["harmonic_2k_mean_ratio"] for r in recs],
        "Q_over_L": [r["Q_over_L"] for r in recs],
        "R_star": [r["R_star"] for r in recs],
        "we_gini_norm": [r["we_gini_norm"] for r in recs],
    }
    print("\n=== UNIVERSAL INVARIANCE CHECK (CV = std/mean; lower = more constant!) ===")
    inv_summary = {}
    for label, vals in inv_metrics.items():
        arr = np.array(vals, dtype=np.float64)
        cv = float(arr.std() / abs(arr.mean())) if arr.mean() != 0 else 0.0
        inv_summary[label] = {"mean": float(arr.mean()), "std": float(arr.std()), "min": float(arr.min()), "max": float(arr.max()), "cv": cv}
        print(f"  {label:<40}: mean={arr.mean():.3f} ± {arr.std():.3f} (range {arr.min():.3f}..{arr.max():.3f}) | CV={cv:.3f}")

    # Save structured analysis
    out_analysis = {
        "n_total": len(raw_recs),
        "n_converged": len(recs),
        "scaling_fits": scaling_fits,
        "corr_pearson": {"rows": in_cols, "cols": out_cols, "matrix": corr_mat.tolist()},
        "corr_spearman": {"rows": in_cols, "cols": out_cols, "matrix": spearman_mat.tolist()},
        "invariants": inv_summary,
    }
    with open(exp_dir / "sweep_exp/sweep_analysis.json", "w", encoding="utf-8") as f:
        json.dump(out_analysis, f, indent=2)

    # --- Plotting ---
    plt.rcParams.update({
        "font.size": 9.8,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 160,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # Plot 1: sweep_scaling_laws.png (2 x 3)
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.4))
    panels = [
        (axes[0, 0], axis_p, "p", "L_star", "vs_p", "Prime Modulus p", "Chain Equilibrium Norm L*", "#0f766e"),
        (axes[0, 1], axis_p, "p", "R_star", "vs_p", "Prime Modulus p", "Total Equilibrium Norm R* = ||θ||₂", "#2563eb"),
        (axes[0, 2], axis_wd, "wd", "grok_step", "vs_wd", "Weight Decay (wd)", "Grok Step (to 99.9% test acc)", "#16a34a"),
        (axes[1, 0], axis_p, "p", "grok_step", "vs_p", "Prime Modulus p", "Grok Step (to 99.9% test acc)", "#dc2626"),
        (axes[1, 1], axis_w, "d_model", "L_star", "vs_d_model", "Model Width d_model", "Chain Norm L* (width-invariant!)", "#d97706"),
        (axes[1, 2], axis_w, "d_model", "active_neuron_frac", "vs_d_model", "Model Width d_model", "Active MLP Neuron Fraction", "#7c3aed"),
    ]
    for ax, subset, xk, yk, fkey, xl, yl, col in panels:
        xs = np.array([r[xk] for r in subset], dtype=np.float64)
        ys = np.array([r[yk] for r in subset], dtype=np.float64)
        ax.scatter(xs, ys, color=col, s=85, zorder=5, edgecolors="white", linewidths=1.2)
        for x0, y0 in zip(xs, ys):
            ax.annotate(f"{y0:.2f}" if y0 < 20 else f"{y0:.0f}", (x0, y0), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.6, color="#0f172a")
        fit = scaling_fits[fkey][yk]
        if not math.isnan(fit["b"]):
            xg = np.linspace(xs.min() * 0.92, xs.max() * 1.08, 100)
            yg = fit["a"] * (xg ** fit["b"])
            ax.plot(xg, yg, color=col, ls="--", lw=1.8, alpha=0.8, label=f"y = {fit['a']:.2f}·x^({fit['b']:+.2f})\nR² = {fit['r2']:.3f}")
            ax.legend(fontsize=8.2, loc="best")
        if xk in ("wd",):
            ax.set_xscale("log")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(f"{yl}\nvs. {xl}")

    fig.suptitle(f"Scaling Laws of Emergent Macroscopic Constants ({len(recs)} Converged Grokked Models)", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plots_dir / "sweep_scaling_laws.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 2: sweep_correlation_heatmap.png
    fig, ax = plt.subplots(figsize=(13.8, 5.2))
    short_out = ["R*", "L*", "Q*", "Q*/L*", "# prim k", "W_L r95", "Gini", "Active %", "Neuron Purity", "2k Ratio", "Grok Step"]
    im = ax.imshow(corr_mat, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(range(len(out_cols)))
    ax.set_xticklabels(short_out, rotation=28, ha="right", fontsize=9.2)
    ax.set_yticks(range(len(in_cols)))
    ax.set_yticklabels(["p (modulus)", "d_model (width)", "n_params", "wd (decay)", "train_frac"], fontsize=9.5)
    ax.grid(False)
    for i in range(len(in_cols)):
        for j in range(len(out_cols)):
            v = corr_mat[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8.8, fontweight="bold", color="white" if abs(v) > 0.55 else "#0f172a")
    plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="Pearson r")
    ax.set_title(f"Correlation Matrix: Hyperparameters vs. Emergent Macroscopic Constants (n = {len(recs)} Converged Runs)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plots_dir / "sweep_correlation_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 3: sweep_universal_invariants.png
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    run_labels = [r["name"].replace("p73_d128_wd1_f04_", "anc_").replace("_wd1_f04", "").replace("p73_", "").replace("_f04", "") for r in recs]
    rx = np.arange(len(recs))

    # 1. AM-GM balance CV
    cvs = [r["L_balance_cv"] * 100 for r in recs]
    axes[0].bar(rx, cvs, color="#0f766e", alpha=0.9)
    axes[0].axhline(np.mean(cvs), color="#dc2626", ls="--", lw=1.4, label=f"Mean = {np.mean(cvs):.2f}% spread")
    axes[0].set_title("AM–GM Balance Tightness\n(% spread across 6 chain layers)")
    axes[0].set_ylabel("CV = std(L_i) / mean(L_i) (%)")
    axes[0].set_xticks(rx); axes[0].set_xticklabels(run_labels, rotation=60, ha="right", fontsize=7.0)
    axes[0].legend(fontsize=8.0)

    # 2. W_L rank95 / (2 * n_primary_freqs)
    rr = [r["wl_rank95_over_2k"] for r in recs]
    axes[1].bar(rx, rr, color="#2563eb", alpha=0.9)
    axes[1].axhline(1.0, color="#dc2626", ls="--", lw=1.6, label="Exact theory: r = 2·k (1.00)")
    axes[1].set_title("Exact Rank Ratio: W_L r@95% / (2·k)\n(1 cos + 1 sin per frequency)")
    axes[1].set_ylabel("Ratio")
    axes[1].set_xticks(rx); axes[1].set_xticklabels(run_labels, rotation=60, ha="right", fontsize=7.0)
    axes[1].set_ylim(0, max(1.6, max(rr) * 1.15))
    axes[1].legend(fontsize=8.0)

    # 3. 2k mod p harmonic enrichment
    hr = [r["harmonic_2k_mean_ratio"] for r in recs]
    axes[2].bar(rx, hr, color="#7c3aed", alpha=0.9)
    axes[2].axhline(1.0, color="#dc2626", ls="--", lw=1.4, label="No harmonic (1.0× median)")
    axes[2].set_yscale("log")
    axes[2].set_title("2k mod p Harmonic Enrichment\n(holds across ALL p, d, wd!)")
    axes[2].set_ylabel("Mean 2k Power / Median (log)")
    axes[2].set_xticks(rx); axes[2].set_xticklabels(run_labels, rotation=60, ha="right", fontsize=7.0)
    axes[2].legend(fontsize=8.0)

    fig.suptitle("Universal Structural Invariants Across ALL Converged Sweep Models (Varying p, d_model, wd, and split)", fontsize=12.6, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plots_dir / "sweep_universal_invariants.png", bbox_inches="tight")
    plt.close(fig)

    print("\nSaved sweep_analysis.json + 3 plots: sweep_scaling_laws.png, sweep_correlation_heatmap.png, sweep_universal_invariants.png")


if __name__ == "__main__":
    main()
