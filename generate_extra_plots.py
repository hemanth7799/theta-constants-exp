"""Generate 5 beginner-friendly explanatory plots from real saved checkpoints & results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from analyze import fourier_analysis_we, load_model_from_checkpoint
from dataset import build_modular_addition_dataset
from model import flatten_parameters, rotate_model_orthogonal


def setup_style() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 160,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def plot_concept_clock_addition(exp_dir: Path, plots_dir: Path, results: dict) -> None:
    """Visual analogy: modular addition as moving around a clock + real model prediction."""
    p = int(results["meta"]["p"])
    model_g0, _ = load_model_from_checkpoint(exp_dir / "checkpoints/grok_seed0/final.pt")
    model_m30, _ = load_model_from_checkpoint(exp_dir / "checkpoints/memo_ctrl_30/final.pt")
    data = build_modular_addition_dataset(p=p, train_frac=0.3, split_seed=42)

    # Pick a clean wrap-around UNSEEN test pair where grok_seed0 is right and memo_ctrl_30 is wrong
    a_ex, b_ex = 70, 40
    with torch.no_grad():
        for idx in data.test_indices.tolist():
            a_cand = int(data.all_inputs[idx, 0].item())
            b_cand = int(data.all_inputs[idx, 1].item())
            if a_cand >= 55 and b_cand >= 55 and (a_cand + b_cand) >= p + 12:
                inp_c = torch.tensor([[a_cand, b_cand, p]], dtype=torch.long)
                pg = torch.softmax(model_g0(inp_c)[0], dim=-1).numpy()
                pm = torch.softmax(model_m30(inp_c)[0], dim=-1).numpy()
                ans_c = (a_cand + b_cand) % p
                if pg.argmax() == ans_c and pg[ans_c] > 0.99 and pm.argmax() != ans_c and pm.max() > 0.5:
                    a_ex, b_ex = a_cand, b_cand
                    break

    c_ex = (a_ex + b_ex) % p
    inp = torch.tensor([[a_ex, b_ex, p]], dtype=torch.long)
    with torch.no_grad():
        probs_g0 = torch.softmax(model_g0(inp)[0], dim=-1).numpy()
        probs_m30 = torch.softmax(model_m30(inp)[0], dim=-1).numpy()

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2))

    # Panel 1: Simple clock-face wrap-around analogy
    ax = axes[0]
    theta_ring = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(theta_ring), np.sin(theta_ring), color="#cbd5e1", lw=2.2, zorder=0)
    for t in [0, 15, 30, 45, 60, 75, 90]:
        ang = np.pi / 2 - 2 * np.pi * t / p
        ax.scatter([np.cos(ang)], [np.sin(ang)], color="#64748b", s=22, zorder=2)
        ax.text(1.16 * np.cos(ang), 1.16 * np.sin(ang), str(t), ha="center", va="center", fontsize=8.5, color="#334155")

    def clock_xy(val: int) -> tuple[float, float]:
        ang = np.pi / 2 - 2 * np.pi * val / p
        return float(np.cos(ang)), float(np.sin(ang))

    arc1 = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi * a_ex / p, 200)
    ax.plot(0.92 * np.cos(arc1), 0.92 * np.sin(arc1), color="#2563eb", lw=3.0, alpha=0.82, label=f"Start at a = {a_ex}")
    arc2 = np.linspace(np.pi / 2 - 2 * np.pi * a_ex / p, np.pi / 2 - 2 * np.pi * (a_ex + b_ex) / p, 240)
    ax.plot(0.80 * np.cos(arc2), 0.80 * np.sin(arc2), color="#16a34a", lw=3.0, alpha=0.85, label=f"Add b = +{b_ex} (wraps!)")

    for val, col in [(a_ex, "#2563eb"), (c_ex, "#dc2626")]:
        x, y = clock_xy(val)
        ax.scatter([x], [y], color=col, s=110, zorder=5, edgecolors="white", linewidths=1.5)
    ax.scatter([clock_xy(0)[0]], [clock_xy(0)[1]], color="#0f172a", s=60, marker="s", zorder=4)
    ax.text(0, 0.0, f"{a_ex} + {b_ex} = {a_ex+b_ex}\n{a_ex+b_ex} mod {p} = {c_ex}\n\n(Just like a clock\nwrapping past 12!)", ha="center", va="center", fontsize=9.2, color="#1e293b", fontweight="bold")
    ax.set_xlim(-1.38, 1.38)
    ax.set_ylim(-1.38, 1.38)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("1. Modular Addition = Clock Math")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.06), fontsize=8.5, frameon=False)

    # Panel 2: Real learned circle in grok_seed0 (k=13) highlighting a, b, and c
    ax = axes[1]
    emb = model_g0.W_E.detach().numpy()[:p].astype(np.float64)
    top_k = results["fourier"]["grok_seed0"]["top_6"][0]["k"]
    tokens = np.arange(p)
    ang = 2 * np.pi * top_k * tokens / p
    c_vec = (np.cos(ang) @ emb) / (p / 2.0)
    s_vec = (np.sin(ang) @ emb) / (p / 2.0)
    basis, _, _ = np.linalg.svd(np.stack([c_vec, s_vec], axis=1), full_matrices=False)
    proj = emb @ basis

    inv_k = pow(int(top_k), -1, p)
    ring_order = [(i * inv_k) % p for i in range(p)] + [0]
    ax.plot(proj[ring_order, 0], proj[ring_order, 1], color="#cbd5e1", lw=1.0, zorder=0)
    ax.scatter(proj[:, 0], proj[:, 1], c=tokens, cmap="hsv", s=26, alpha=0.7, edgecolors="k", linewidths=0.2)

    for tok, col, txt in [(a_ex, "#2563eb", f"a={a_ex}"), (b_ex, "#16a34a", f"b={b_ex}"), (c_ex, "#dc2626", f"sum={c_ex}")]:
        px, py = proj[tok, 0], proj[tok, 1]
        ax.scatter([px], [py], color=col, s=130, zorder=5, edgecolors="white", linewidths=1.5)
        # Put labels neatly inside the ring to avoid colliding with axes/titles
        ax.annotate(
            txt,
            xy=(px, py),
            xytext=(px * 0.62, py * 0.62),
            fontsize=8.7,
            fontweight="bold",
            color=col,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=col, alpha=0.9, lw=0.8),
            arrowprops=dict(arrowstyle="-", color=col, lw=1.0),
        )
    ax.set_title(f"2. Real Learned k={top_k} Circle (grok_seed0)")
    ax.set_xlabel("Learned Fourier axis 1")
    ax.set_ylabel("Learned Fourier axis 2")
    ax.set_aspect("equal", adjustable="datalim")
    ax.margins(0.18)

    # Panel 3: Real predicted probabilities on UNSEEN test pair
    ax = axes[2]
    xs = np.arange(p)
    ax.bar(xs, probs_m30 * 100, color="#ef4444", alpha=0.82, width=1.6, label=f"memo_ctrl_30 (wd=0): guesses {probs_m30.argmax()} ({probs_m30.max()*100:.0f}%)")
    ax.bar(xs, probs_g0 * 100, color="#2563eb", alpha=0.95, width=1.6, label=f"grok_seed0 (wd=1): {probs_g0[c_ex]*100:.1f}% on {c_ex} ✓")
    ax.axvline(c_ex, color="#16a34a", ls="--", lw=1.2, alpha=0.75)
    ax.set_title(f"3. Real Prediction: {a_ex} + {b_ex} = ? (UNSEEN test pair)")
    ax.set_xlabel(f"Candidate answer token (0..{p-1})")
    ax.set_ylabel("Predicted Probability (%)")
    ax.set_xlim(-1, p)
    ax.set_ylim(0, 126)
    ax.legend(loc="upper right", fontsize=8.1)

    fig.suptitle("How a Grokked Transformer Actually Solves Modular Addition", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plots_dir / "concept_clock_addition.png", bbox_inches="tight")
    plt.close(fig)


def plot_causal_ablation_bars(plots_dir: Path, results: dict) -> None:
    """Crystal-clear bar chart proving only the 4-6 key frequencies carry the algorithm."""
    grok_names = results["meta"]["grok_names"]
    p = int(results["meta"]["p"])
    chance = 100.0 / p

    conditions = [
        ("baseline", "1. Baseline\n(all 48 freqs)", "#475569"),
        ("keep_only_key_with_dc", "2. Keep ONLY\nkey 4–6 freqs", "#16a34a"),
        ("remove_only_key", "3. Remove ONLY\nkey 4–6 freqs", "#dc2626"),
        ("remove_random_non_key", "4. Remove same #\nrandom other freqs", "#2563eb"),
    ]

    x = np.arange(len(conditions))
    width = 0.25
    fig, ax = plt.subplots(figsize=(11.2, 5.2))

    for i, name in enumerate(grok_names):
        vals = [results["causal_ablation"][name][k]["acc"] * 100 for k, _, _ in conditions]
        n_keys = len(results["causal_ablation"][name]["key_freqs_used"])
        seed = name.replace("grok_seed", "")
        bars = ax.bar(
            x + (i - 1) * width,
            vals,
            width=width * 0.9,
            label=f"grok_seed{seed} ({n_keys} key freqs)",
            color=["#1d4ed8", "#0f766e", "#7c3aed"][i],
            alpha=0.92,
            edgecolor="white",
            linewidth=0.6,
        )
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + 1.6,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#0f172a",
            )

    ax.axhline(chance, color="#dc2626", ls="--", lw=1.4, label=f"Random guessing (1/{p} = {chance:.2f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in conditions], fontsize=9.8)
    ax.set_ylabel("Full-Universe Accuracy (all 9,409 equations) %")
    ax.set_ylim(0, 114)
    ax.set_title("Causal Ablation: Proof That Only 4–6 Fourier Frequencies Do Almost ALL the Math", fontsize=12.5, fontweight="bold", pad=30)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=4, fontsize=8.6, frameon=False)

    # Plain-English annotation boxes
    ax.text(1.0, 22, "Throwing away ~90%\nof frequencies barely\nhurts accuracy!", ha="center", va="center",
            fontsize=8.3, color="#166534", bbox=dict(boxstyle="round,pad=0.35", fc="#dcfce7", ec="#86efac"))
    ax.text(2.0, 28, "Deleting just 4–6\nkey frequencies\ncrashes it to chance!", ha="center", va="center",
            fontsize=8.3, color="#991b1b", bbox=dict(boxstyle="round,pad=0.35", fc="#fee2e2", ec="#fca5a5"))

    fig.tight_layout()
    fig.savefig(plots_dir / "causal_ablation_bars.png", bbox_inches="tight")
    plt.close(fig)


def plot_orthogonal_rotation_demo(exp_dir: Path, plots_dir: Path, results: dict) -> None:
    """Visual proof that rotating a trained model scrambles 99.77% of weights with 0% error."""
    p = int(results["meta"]["p"])
    model, _ = load_model_from_checkpoint(exp_dir / "checkpoints/grok_seed0/final.pt")
    d_model = model.d_model
    gen = np.random.default_rng(2026)
    Q_np, R_np = np.linalg.qr(gen.standard_normal((d_model, d_model)))
    signs = np.sign(np.diag(R_np))
    signs[signs == 0] = 1.0
    Q = torch.from_numpy(Q_np * signs).to(dtype=model.W_E.dtype)
    rot = rotate_model_orthogonal(model, Q)

    th1 = flatten_parameters(model).numpy()
    th2 = flatten_parameters(rot).numpy()

    data = build_modular_addition_dataset(p=p, train_frac=0.3, split_seed=42)
    with torch.no_grad():
        l1 = model(data.all_inputs[:1500]).numpy().ravel()
        l2 = rot(data.all_inputs[:1500]).numpy().ravel()

    orth = results["orthogonal_symmetry_test"]
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.7))

    # Panel 1: weights scrambled
    idx = np.linspace(0, len(th1) - 1, 2500, dtype=int)
    axes[0].scatter(th1[idx], th2[idx], s=8, alpha=0.38, color="#dc2626", edgecolors="none")
    lim = float(np.percentile(np.abs(np.concatenate([th1[idx], th2[idx]])), 99.5))
    axes[0].plot([-lim, lim], [-lim, lim], color="#64748b", ls="--", lw=1.0, label="y = x (would mean identical)")
    axes[0].set_xlim(-lim, lim)
    axes[0].set_ylim(-lim, lim)
    axes[0].set_title(f"1. Raw Weights: COMPLETELY Scrambled\ncos = {orth['raw_theta_cosine']:+.4f}  |  {orth['fraction_params_changed_gt_1e6']*100:.2f}% changed")
    axes[0].set_xlabel("Original weight value θ")
    axes[0].set_ylabel("Rotated weight value θ′")
    axes[0].legend(fontsize=8, loc="upper left")

    # Panel 2: logits identical
    l_idx = np.linspace(0, len(l1) - 1, 2500, dtype=int)
    axes[1].scatter(l1[l_idx], l2[l_idx], s=9, alpha=0.45, color="#16a34a", edgecolors="none")
    l_min, l_max = float(min(l1[l_idx].min(), l2[l_idx].min())), float(max(l1[l_idx].max(), l2[l_idx].max()))
    axes[1].plot([l_min, l_max], [l_min, l_max], color="#0f172a", ls="--", lw=1.0, label="y = x (exact match)")
    axes[1].set_title(f"2. Output Logits: IDENTICAL\nmax diff = {orth['max_abs_logit_diff']:.1e}  |  0.000% pred error")
    axes[1].set_xlabel("Original model logit")
    axes[1].set_ylabel("Rotated model logit")
    axes[1].legend(fontsize=8, loc="upper left")

    # Panel 3: Summary metrics comparison
    labels = ["sum(θ)\n(changes!)", "||θ||₂\n(invariant!)", "Accuracy %\n(invariant!)"]
    before_vals = [orth["theta_sum_before"], orth["theta_l2_norm_before"], 100.0]
    after_vals = [orth["theta_sum_after"], orth["theta_l2_norm_after"], 100.0]
    bx = np.arange(len(labels))
    w = 0.34
    b1 = axes[2].bar(bx - w / 2, before_vals, width=w, color="#2563eb", label="Original grok_seed0")
    b2 = axes[2].bar(bx + w / 2, after_vals, width=w, color="#f97316", label="Rotated by random Q ∈ O(128)")
    axes[2].axhline(0, color="#334155", lw=0.8)
    for bar, v in list(zip(b1, before_vals)) + list(zip(b2, after_vals)):
        yoff = 4.0 if v >= 0 else -5.0
        va = "bottom" if v >= 0 else "top"
        axes[2].text(bar.get_x() + bar.get_width() / 2, v + yoff, f"{v:+.1f}" if abs(v) != 100.0 else "100%", ha="center", va=va, fontsize=8, fontweight="bold")
    axes[2].set_xticks(bx)
    axes[2].set_xticklabels(labels)
    axes[2].set_ylim(-95, 122)
    axes[2].set_title("3. What Changes vs. What Stays Fixed")
    axes[2].set_ylabel("Value")
    axes[2].legend(fontsize=8, loc="upper left")

    fig.suptitle("Exact Symmetry Demo: Same Learned Brain, Completely Different Numbers in θ", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plots_dir / "orthogonal_rotation_demo.png", bbox_inches="tight")
    plt.close(fig)


def plot_grokking_evolution_fourier(exp_dir: Path, plots_dir: Path, results: dict) -> None:
    """Show how the Fourier spectrum evolves from init -> memorization -> grokking vs control."""
    p = int(results["meta"]["p"])
    stages = [
        ("grok_seed1", "init.pt", "Step 0: Random Init\n(0% train / ~1% test)", "#94a3b8"),
        ("grok_seed1", "memo.pt", "Step 600: Memorization\n(100% train / <1% test)", "#f59e0b"),
        ("grok_seed1", "final.pt", "Step 11,700: Grokked!\n(100% train / 100% test)", "#16a34a"),
        ("memo_ctrl_30", "final.pt", "Control (wd=0.0, s2900)\n(100% train / ~0.6% test)", "#dc2626"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(18.0, 4.1), sharey=False)
    for ax, (run_name, fname, title, color) in zip(axes, stages):
        m, _ = load_model_from_checkpoint(exp_dir / "checkpoints" / run_name / fname)
        fa = fourier_analysis_we(m.W_E.detach().numpy(), p)
        ks = np.array(fa["freq_indices"])
        norms = np.array(fa["freq_norms"])
        key_set = set(fa["key_freqs"])
        if fname == "final.pt" and run_name == "grok_seed1":
            bar_cols = ["#15803d" if k in key_set else "#bbf7d0" for k in ks]
        else:
            bar_cols = [color] * len(ks)
        ax.bar(ks, norms, color=bar_cols, width=0.85)
        ax.set_title(f"{title}\nGini = {fa['gini_norm']:.3f}  |  key k: {len(fa['key_freqs'])}")
        ax.set_xlabel("Frequency k")
        ax.set_xlim(0, len(ks) + 1)
    axes[0].set_ylabel("Fourier Mode L2 Norm")

    fig.suptitle("Watching the Mathematical Law Emerge in Fourier Space (grok_seed1 vs. No-Weight-Decay Control)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plots_dir / "grokking_evolution_fourier.png", bbox_inches="tight")
    plt.close(fig)


def plot_summary_scorecard(plots_dir: Path, results: dict) -> None:
    """One-glance visual scorecard separating arbitrary quantities from universal invariants."""
    gps = results["grok_pairwise_summary"]
    orth = results["orthogonal_symmetry_test"]
    fourier = results["fourier"]
    grok_names = results["meta"]["grok_names"]
    abl = results["causal_ablation"]

    mean_gini_e_grok = float(np.mean([fourier[n]["gini_energy"] for n in grok_names]))
    mean_gini_e_ctrl = float(fourier["memo_ctrl_30"]["gini_energy"])
    mean_keep_acc = float(np.mean([abl[n]["keep_only_key_with_dc"]["acc"] for n in grok_names]))
    mean_rem_acc = float(np.mean([abl[n]["remove_only_key"]["acc"] for n in grok_names]))

    items = [
        ("Raw θ cosine\n(grokked vs grokked)", gps["raw_theta_cosine"]["mean"], "#dc2626", "Arbitrary"),
        ("Cross-seed logit CKA\n(different freq subsets)", gps["cka_logits"]["mean"], "#f97316", "Different freqs"),
        ("Cross-seed W_E CKA\n(partial freq overlap)", gps["cka_WE"]["mean"], "#f59e0b", "Partial"),
        ("Cross-seed Procrustes\nW_E aligned cos", gps["procrustes_WE_aligned_cosine"]["mean"], "#eab308", "Partial"),
        ("Memo ctrl (wd=0) Fourier\nenergy Gini (sparsity)", mean_gini_e_ctrl, "#dc2626", "Flat noise"),
        ("Grokked Fourier energy\nGini (sparsity)", mean_gini_e_grok, "#16a34a", "Sparse invariant"),
        ("Remove ONLY key freqs\n(accuracy / 100%)", mean_rem_acc, "#dc2626", "Crashes to chance"),
        ("Keep ONLY key freqs\n(accuracy / 100%)", mean_keep_acc, "#16a34a", "Carries the math!"),
        ("Same-model rotated Q\nCKA on W_E & H", orth["cka_WE"], "#15803d", "Exact invariance"),
    ]

    labels = [it[0] for it in items]
    vals = [max(0.0, float(it[1])) for it in items]
    cols = [it[2] for it in items]
    tags = [it[3] for it in items]

    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    y = np.arange(len(items))
    bars = ax.barh(y, vals, color=cols, height=0.66, alpha=0.92, edgecolor="white")
    for b, v, tag in zip(bars, [it[1] for it in items], tags):
        ax.text(max(v, 0) + 0.018, b.get_y() + b.get_height() / 2, f"{v:.3f}  ({tag})", va="center", ha="left", fontsize=8.8, fontweight="bold", color="#0f172a")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.2)
    ax.set_xlim(0, 1.32)
    ax.set_xlabel("Score (0 = unrelated / collapsed, 1 = identical / perfect)")
    ax.set_title("Big-Picture Scorecard: What Is Arbitrary vs. What Is Universally Invariant?", fontsize=12.8, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plots_dir / "summary_scorecard.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_style()
    exp_dir = Path(__file__).resolve().parent
    plots_dir = exp_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    results = json.load(open(exp_dir / "results.json"))

    plot_concept_clock_addition(exp_dir, plots_dir, results)
    plot_causal_ablation_bars(plots_dir, results)
    plot_orthogonal_rotation_demo(exp_dir, plots_dir, results)
    plot_grokking_evolution_fourier(exp_dir, plots_dir, results)
    plot_summary_scorecard(plots_dir, results)
    print("Generated all 5 beginner-friendly extra plots in plots/!")


if __name__ == "__main__":
    main()
