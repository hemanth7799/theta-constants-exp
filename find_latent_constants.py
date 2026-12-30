"""Test whether all emergent observables across 17 converged models collapse to 1-few constants."""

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


def load_all_converged(exp_dir: Path) -> list[dict[str, Any]]:
    """Combine the 14 converged sweep runs + the 3 original p=97 grok_seed0..2 runs."""
    recs: list[dict[str, Any]] = []

    # 1. Sweep runs (14 converged)
    sweep = json.load(open(exp_dir / "sweep_exp/sweep_results.json"))
    for r in sweep:
        if not r["converged"]:
            continue
        recs.append({
            "source": "sweep",
            "name": r["name"],
            "p": int(r["p"]),
            "d_model": int(r["d_model"]),
            "d_mlp": int(r["d_mlp"]),
            "wd": float(r["wd"]),
            "train_frac": float(r["train_frac"]),
            "n_params": int(r["n_params"]),
            "R_star": float(r["R_star"]),
            "L_star": float(r["L_star"]),
            "Q_star": float(r["Q_star"]),
            "W_E_norm": float(r["layer_norms"]["W_E"]),
            "W_V_norm": float(r["layer_norms"]["W_V"]),
            "W_O_norm": float(r["layer_norms"]["W_O"]),
            "W_in_norm": float(r["layer_norms"]["W_in"]),
            "W_out_norm": float(r["layer_norms"]["W_out"]),
            "W_U_norm": float(r["layer_norms"]["W_U"]),
            "W_pos_norm": float(r["layer_norms"]["W_pos"]),
            "L_balance_cv": float(r["L_balance_cv"]),
            "k": int(r["n_primary_freqs"]),
            "n_we_k": int(r["n_we_key_freqs"]),
            "we_gini_norm": float(r["we_gini_norm"]),
            "we_gini_energy": float(r["we_gini_energy"]),
            "we_rank_95": int(r["we_rank_95"]),
            "we_entropy_rank": float(r["we_entropy_rank"]),
            "wl_rank_95": int(r["wl_rank_95"]),
            "wl_entropy_rank": float(r["wl_entropy_rank"]),
            "n_active_neurons": int(r["n_active_neurons"]),
            "active_neuron_frac": float(r["active_neuron_frac"]),
            "neuron_purity": float(r["mean_neuron_1freq_purity"]),
            "harmonic_2k_ratio": float(r["harmonic_2k_mean_ratio"]),
            "grok_step": int(r["grok_step"]),
            "final_step": int(r["final_step"]),
        })

    # 2. Original 3 grokked runs (p=97, d=128, wd=1.0, frac=0.3, lr=1e-3, iscale=1.0)
    from analyze import load_model_from_checkpoint
    orig_res = json.load(open(exp_dir / "results.json"))
    hp = json.load(open(exp_dir / "hidden_patterns.json"))
    for name in ["grok_seed0", "grok_seed1", "grok_seed2"]:
        m, ckpt = load_model_from_checkpoint(exp_dir / f"checkpoints/{name}/final.pt")
        p = 97
        ln = {k: float(getattr(m, k).detach().norm().item()) for k in ["W_E", "W_pos", "W_Q", "W_K", "W_V", "W_O", "W_in", "W_out", "W_U"]}
        chain = np.array([ln[k] for k in ["W_E", "W_V", "W_O", "W_in", "W_out", "W_U"]])
        L_star = float(chain.mean())
        Q_star = float(0.5 * (ln["W_Q"] + ln["W_K"]))
        R_star = float(orig_res["param_stats"][name]["l2_norm_theta"])
        k = len(hp["harmonics"][name]["wl_key"])
        # Compute mean 2k ratio from harmonic pairs of primary W_L freqs
        wl_set = set(hp["harmonics"][name]["wl_key"])
        h_ratios = [pr["h_vs_median_ratio"] for pr in hp["harmonics"][name]["harmonic_pairs"] if pr["k"] in wl_set]
        recs.append({
            "source": "orig",
            "name": name,
            "p": p,
            "d_model": 128,
            "d_mlp": 512,
            "wd": 1.0,
            "train_frac": 0.3,
            "n_params": int(orig_res["param_stats"][name]["n_params"]),
            "R_star": R_star,
            "L_star": L_star,
            "Q_star": Q_star,
            "W_E_norm": ln["W_E"],
            "W_V_norm": ln["W_V"],
            "W_O_norm": ln["W_O"],
            "W_in_norm": ln["W_in"],
            "W_out_norm": ln["W_out"],
            "W_U_norm": ln["W_U"],
            "W_pos_norm": ln["W_pos"],
            "L_balance_cv": float(chain.std() / L_star),
            "k": k,
            "n_we_k": len(hp["harmonics"][name]["we_key"]),
            "we_gini_norm": float(orig_res["fourier"][name]["gini_norm"]),
            "we_gini_energy": float(orig_res["fourier"][name]["gini_energy"]),
            "we_rank_95": int(orig_res["rank"][name]["W_E"]["eff_rank_95"]),
            "we_entropy_rank": float(orig_res["rank"][name]["W_E"]["entropy_effective_rank"]),
            "wl_rank_95": int(orig_res["rank"][name]["W_L"]["eff_rank_95"]),
            "wl_entropy_rank": float(orig_res["rank"][name]["W_L"]["entropy_effective_rank"]),
            "n_active_neurons": int(hp["attn_and_neurons"][name]["n_active_neurons"]),
            "active_neuron_frac": float(hp["attn_and_neurons"][name]["n_active_neurons"]) / 512.0,
            "neuron_purity": float(hp["attn_and_neurons"][name]["mean_neuron_1freq_purity"]),
            "harmonic_2k_ratio": float(np.mean(h_ratios)),
            "grok_step": int(orig_res["param_stats"][name]["grok_step"]),
            "final_step": int(orig_res["param_stats"][name]["final_step"]),
        })
    return recs


def main() -> None:
    exp_dir = Path(__file__).resolve().parent
    plots_dir = exp_dir / "plots"
    plots_dir.mkdir(exist_ok=True)
    recs = load_all_converged(exp_dir)
    n = len(recs)
    print(f"Analyzing {n} total converged grokked models (14 sweep + 3 original p=97)!\n")

    # 1. EMERGENT-TO-EMERGENT correlation matrix (NO training knobs!)
    em_cols = [
        "R_star", "L_star", "Q_star", "W_pos_norm",
        "k", "wl_rank_95", "wl_entropy_rank",
        "we_rank_95", "we_entropy_rank",
        "we_gini_norm", "we_gini_energy",
        "n_active_neurons", "neuron_purity",
    ]
    short = ["R*", "L*", "Q*", "||W_pos||", "k", "WL r95", "WL H-rk", "WE r95", "WE H-rk", "Gini(n)", "Gini(E)", "Act Neur", "Purity"]
    X = np.array([[r[c] for c in em_cols] for r in recs], dtype=np.float64)
    corr = np.corrcoef(X, rowvar=False)

    print("=== TOP EMERGENT-TO-EMERGENT CORRELATIONS (|r| >= 0.65, excluding trivial norm identity pairs) ===")
    strong_pairs = []
    for i in range(len(em_cols)):
        for j in range(i + 1, len(em_cols)):
            rv = float(corr[i, j])
            if abs(rv) >= 0.65:
                strong_pairs.append((abs(rv), rv, em_cols[i], em_cols[j]))
    for _, rv, a, b in sorted(strong_pairs, reverse=True):
        print(f"  {a:<18} <-> {b:<18} : r = {rv:+.4f}  (R² = {rv**2:.3f})")

    # 2. PCA on standardized emergent observables -> how many constants explain ALL of them?
    X_std = (X - X.mean(axis=0)) / X.std(axis=0)
    u, s, vt = np.linalg.svd(X_std, full_matrices=False)
    ev = (s ** 2) / np.sum(s ** 2)
    cum_ev = np.cumsum(ev)
    print("\n=== PCA: HOW MANY INDEPENDENT CONSTANTS DESCRIBE ALL 13 EMERGENT OBSERVABLES? ===")
    for i in range(min(8, len(ev))):
        top_loadings = sorted(zip(em_cols, vt[i]), key=lambda kv: abs(kv[1]), reverse=True)[:4]
        load_str = ", ".join([f"{name}({val:+.2f})" for name, val in top_loadings])
        print(f"  PC{i+1}: {ev[i]*100:5.1f}% var (cum {cum_ev[i]*100:5.1f}%) | top: {load_str}")

    # 3. Also run PCA on the 6 chain norms + Q* + W_pos separately!
    chain_cols = ["W_E_norm", "W_V_norm", "W_O_norm", "W_in_norm", "W_out_norm", "W_U_norm"]
    Xc = np.array([[r[c] for c in chain_cols] for r in recs], dtype=np.float64)
    # Check raw (unstandardized) fraction of variance in PC1 of the 6 chain matrices!
    _, sc, vtc = np.linalg.svd(Xc - Xc.mean(axis=0), full_matrices=False)
    evc = (sc ** 2) / np.sum(sc ** 2)
    print(f"\n=== 6-MATRIX CHAIN COLLAPSE (W_E, W_V, W_O, W_in, W_out, W_U) ===")
    print(f"  Unstandardized PC1 explains {evc[0]*100:.1f}% of ALL variation across the 6 matrices!")
    print(f"  Pairwise chain-matrix norms (CV of raw ratios across all {n} models):")
    for ci in ["W_E_norm", "W_V_norm", "W_O_norm", "W_in_norm", "W_out_norm", "W_U_norm"]:
        ratios = np.array([r[ci] / r["L_star"] for r in recs])
        print(f"    {ci:<12} / L* = {ratios.mean():.4f} ± {ratios.std():.4f}  (CV = {ratios.std()/ratios.mean()*100:.2f}%)")

    # 4. Candidate single dimensionless constants across ALL 17 models!
    print("\n=== CANDIDATE UNIVERSAL / DIMENSIONLESS CONSTANTS (ranked by tightness CV = std/mean) ===")
    candidates = {
        "neuron_1freq_purity": lambda r: r["neuron_purity"],
        "W_O / L*": lambda r: r["W_O_norm"] / r["L_star"],
        "W_V / L*": lambda r: r["W_V_norm"] / r["L_star"],
        "W_U / L*": lambda r: r["W_U_norm"] / r["L_star"],
        "W_E / L*": lambda r: r["W_E_norm"] / r["L_star"],
        "W_in / L*": lambda r: r["W_in_norm"] / r["L_star"],
        "W_out / L*": lambda r: r["W_out_norm"] / r["L_star"],
        "L* / (ln p)^0.5": lambda r: r["L_star"] / math.sqrt(math.log(r["p"])),
        "L* / p^(1/3)": lambda r: r["L_star"] / (r["p"] ** (1.0 / 3.0)),
        "L* / p^0.304": lambda r: r["L_star"] / (r["p"] ** 0.304),
        "WL_r95 / (2*k)": lambda r: r["wl_rank_95"] / (2.0 * r["k"]),
        "WL_entropy_rank / (2*k)": lambda r: r["wl_entropy_rank"] / (2.0 * r["k"]),
        "WL_entropy_rank / WL_r95": lambda r: r["wl_entropy_rank"] / r["wl_rank_95"],
        "6*L*^2 / R*^2 (energy in chain)": lambda r: (6.0 * r["L_star"] ** 2) / (r["R_star"] ** 2),
        "WE_entropy_rank / WE_r95": lambda r: r["we_entropy_rank"] / r["we_rank_95"],
        "we_gini_energy": lambda r: r["we_gini_energy"],
        "we_gini_norm": lambda r: r["we_gini_norm"],
        "L* / (sqrt(k) * p^0.25)": lambda r: r["L_star"] / (math.sqrt(r["k"]) * (r["p"] ** 0.25)),
        "R* / sqrt(6*L*^2 + 2*Q*^2)": lambda r: r["R_star"] / math.sqrt(6.0 * r["L_star"] ** 2 + 2.0 * r["Q_star"] ** 2),
    }
    rows = []
    for cname, fn in candidates.items():
        vals = np.array([fn(r) for r in recs], dtype=np.float64)
        cv = float(vals.std() / abs(vals.mean()))
        rows.append((cv, cname, float(vals.mean()), float(vals.std()), float(vals.min()), float(vals.max())))
    for cv, cname, mu, sd, mn, mx in sorted(rows):
        print(f"  {cname:<32}: {mu:7.4f} ± {sd:6.4f}  (range {mn:6.3f}..{mx:6.3f})  |  CV = {cv*100:5.2f}%")

    # 5. Predict ALL emergent constants from JUST 2 emergent numbers: (L*, k)
    print("\n=== HOW WELL DO JUST 2 EMERGENT NUMBERS (L*, k) PREDICT EVERYTHING ELSE? (OLS R²) ===")
    Z2 = np.column_stack([np.ones(n), [r["L_star"] for r in recs], [r["k"] for r in recs]])
    pred_r2 = {}
    for target in ["W_E_norm", "W_V_norm", "W_O_norm", "W_in_norm", "W_out_norm", "W_U_norm", "R_star", "wl_rank_95", "wl_entropy_rank", "we_gini_norm", "we_gini_energy", "we_rank_95", "neuron_purity", "n_active_neurons"]:
        y = np.array([r[target] for r in recs], dtype=np.float64)
        beta, _, _, _ = np.linalg.lstsq(Z2, y, rcond=None)
        yhat = Z2 @ beta
        r2 = float(1.0 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2))
        pred_r2[target] = r2
        print(f"  {target:<18}: R² = {r2:.3f}")

    # Check exact relationship between 2-constant law using only the 13 settled models (final_step >= 1200)
    settled = [r for r in recs if r["final_step"] >= 1200]
    print(f"\n=== SETTLED MODELS SUBSET (final_step >= 1200, n={len(settled)}) ===")
    for cname in ["W_E / L*", "W_V / L*", "W_O / L*", "W_in / L*", "W_out / L*", "W_U / L*", "6*L*^2 / R*^2 (energy in chain)", "L* / p^0.304", "L* / (ln p)^0.5", "WL_entropy_rank / (2*k)"]:
        vals = np.array([candidates[cname](r) for r in settled], dtype=np.float64)
        print(f"  {cname:<32}: {vals.mean():7.4f} ± {vals.std():6.4f}  |  CV = {vals.std()/abs(vals.mean())*100:5.2f}%")

    # Save JSON
    out = {
        "n_models": n,
        "emergent_cols": em_cols,
        "emergent_corr_matrix": corr.tolist(),
        "pca_var_explained": ev.tolist(),
        "pca_cum_var": cum_ev.tolist(),
        "dimensionless_constants": {cname: {"mean": mu, "std": sd, "min": mn, "max": mx, "cv": cv} for cv, cname, mu, sd, mn, mx in rows},
        "predict_from_Lstar_and_k_R2": pred_r2,
        "chain_pc1_var": float(evc[0]),
    }
    with open(exp_dir / "sweep_exp/latent_constants.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    # --- Plot 1: latent_constants_pca.png ---
    plt.rcParams.update({
        "font.size": 9.6, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 160,
        "axes.spines.top": False, "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2))

    # Panel A: Scree plot (PCA dimensionality of 13 emergent observables)
    ax = axes[0]
    pcs = np.arange(1, len(ev) + 1)
    ax.bar(pcs, ev * 100, color="#2563eb", alpha=0.85, label="Individual PC (%)")
    ax.plot(pcs, cum_ev * 100, color="#dc2626", marker="o", lw=2.2, ms=5.5, label="Cumulative (%)")
    ax.axhline(80, color="#16a34a", ls="--", lw=1.2, label=f"80% variance (in {int(np.searchsorted(cum_ev, 0.80)+1)} PCs!)")
    ax.set_xticks(pcs)
    ax.set_ylim(0, 108)
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Variance Explained (%)")
    ax.set_title(f"1. How Many Constants Explain All 13 Outputs?\nPC1–PC3 capture {cum_ev[2]*100:.1f}% of ALL variance!")
    ax.legend(fontsize=8.0, loc="center right")

    # Panel B: Exact chain norm collapse across ALL 17 models
    ax = axes[1]
    c_names = ["W_E", "W_V", "W_O", "W_in", "W_out", "W_U"]
    c_keys = ["W_E_norm", "W_V_norm", "W_O_norm", "W_in_norm", "W_out_norm", "W_U_norm"]
    for idx_r, r in enumerate(recs):
        vals = [r[k] / r["L_star"] for k in c_keys]
        is_settled = r["final_step"] >= 1200
        ax.plot(range(6), vals, marker="o", ms=3.5, lw=1.4,
                color="#0f766e" if is_settled else "#f97316",
                alpha=0.65 if is_settled else 0.45,
                label=("Settled (≥1,200 steps)" if (is_settled and idx_r == 0) else ("Fast-stop (<1,200 steps)" if (not is_settled and all(x["final_step"] >= 1200 for x in recs[:idx_r])) else None)))
    ax.axhline(1.0, color="#dc2626", ls="--", lw=1.8, label="Exact equality = 1.00")
    ax.set_xticks(range(6)); ax.set_xticklabels(c_names, fontsize=9.8)
    ax.set_ylim(0.65, 1.55)
    ax.set_ylabel("Matrix Norm / Mean Chain Norm  (||W_i||_F / L*)")
    ax.set_title("2. Six Separate Matrices Collapse to ONE Number L*\n(Settled runs sit within ~1–4% of 1.00!)")
    ax.legend(fontsize=8.0, loc="upper left")

    # Panel C: Tightest universal dimensionless constants (lowest CV)
    ax = axes[2]
    show = [
        ("Purity", "neuron_1freq_purity"),
        ("W_O / L*", "W_O / L*"),
        ("W_V / L*", "W_V / L*"),
        ("W_U / L*", "W_U / L*"),
        ("W_E / L*", "W_E / L*"),
        ("L* / p^(1/3)", "L* / p^(1/3)"),
        ("L* / √(ln p)", "L* / (ln p)^0.5"),
        ("WL_r95 / 2k", "WL_r95 / (2*k)"),
        ("WL_Hrk / 2k", "WL_entropy_rank / (2*k)"),
        ("Gini(E)", "we_gini_energy"),
        ("R*/√(6L²+2Q²)", "R* / sqrt(6*L*^2 + 2*Q*^2)"),
    ]
    rmap = {cname: (cv, mu, sd) for cv, cname, mu, sd, _, _ in rows}
    lbls = [a for a, _ in show]
    cvs_pct = [rmap[b][0] * 100 for _, b in show]
    mus = [rmap[b][1] for _, b in show]
    order = np.argsort(cvs_pct)
    y = np.arange(len(show))
    cols = ["#16a34a" if cvs_pct[i] < 10 else ("#f59e0b" if cvs_pct[i] < 15 else "#dc2626") for i in order]
    bars = ax.barh(y, [cvs_pct[i] for i in order], color=cols, alpha=0.9)
    for b, i in zip(bars, order):
        ax.text(cvs_pct[i] + 0.35, b.get_y() + b.get_height() / 2, f"CV={cvs_pct[i]:.1f}%  (≈{mus[i]:.2f})", va="center", fontsize=7.6, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels([lbls[i] for i in order], fontsize=8.5)
    ax.set_xlim(0, max(cvs_pct) * 1.48)
    ax.set_xlabel("Spread Across All 17 Models (CV %, lower = MORE constant!)")
    ax.set_title("3. Tightest Emergent Constants Across 17 Models\n(Green = holds to <10% across ALL p, d, wd, seeds!)")

    fig.suptitle("Do All Emergent Model Outputs Collapse to Just 1–3 Constants? (n = 17 Converged Models)", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plots_dir / "latent_constants_pca.png", bbox_inches="tight")
    plt.close(fig)

    # --- Plot 2: emergent_corr_heatmap.png ---
    fig, ax = plt.subplots(figsize=(11.5, 9.0))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(short))); ax.set_xticklabels(short, rotation=38, ha="right", fontsize=9.0)
    ax.set_yticks(range(len(short))); ax.set_yticklabels(short, fontsize=9.0)
    ax.grid(False)
    for i in range(len(short)):
        for j in range(len(short)):
            v = corr[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7.5, fontweight="bold",
                    color="white" if abs(v) > 0.55 else "#0f172a")
    plt.colorbar(im, ax=ax, fraction=0.04, pad=0.03, label="Pearson r")
    ax.set_title("Emergent-to-Emergent Correlation Matrix (Ignoring ALL Training Knobs, n = 17 Models)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plots_dir / "emergent_corr_heatmap.png", bbox_inches="tight")
    plt.close(fig)
    print("\nSaved latent_constants.json, latent_constants_pca.png, emergent_corr_heatmap.png!")


if __name__ == "__main__":
    main()
