"""Constants, symmetry, Fourier, rank, and causal ablation analysis + plotting."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from dataset import ModularAdditionData, build_modular_addition_dataset
from model import OneLayerTransformer, flatten_parameters, rotate_model_orthogonal


def load_model_from_checkpoint(ckpt_path: Path, device: str = "cpu") -> tuple[OneLayerTransformer, dict[str, Any]]:
    """Load a OneLayerTransformer and its metadata from a checkpoint file."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = OneLayerTransformer(
        p=cfg["p"],
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        d_mlp=cfg["d_mlp"],
        seq_len=3,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def cosine_sim_vec(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Exact de-biased/standard Linear Centered Kernel Alignment in feature space.

    Uses the Frobenius identity ||X_c Y_c^T||_F = ||X_c^T Y_c||_F, which is exact
    and O(n * d^2) instead of O(n^2 * d).
    """
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    Yc = Y.astype(np.float64) - Y.mean(axis=0, keepdims=True)
    hsic_xy = float(np.linalg.norm(Xc.T @ Yc, ord="fro") ** 2)
    hsic_xx = float(np.linalg.norm(Xc.T @ Xc, ord="fro") ** 2)
    hsic_yy = float(np.linalg.norm(Yc.T @ Yc, ord="fro") ** 2)
    denom = math.sqrt(hsic_xx * hsic_yy)
    if denom == 0.0:
        return 0.0
    return float(hsic_xy / denom)


def orthogonal_procrustes_metrics(A: np.ndarray, B: np.ndarray) -> dict[str, float]:
    """Center both matrices and solve min_{R in O(d)} ||A_norm R - B_norm||_F.

    Also computes the unscaled relative residual min_R ||A_c R - B_c||_F / ||B_c||_F.
    """
    Ac = A.astype(np.float64) - A.mean(axis=0, keepdims=True)
    Bc = B.astype(np.float64) - B.mean(axis=0, keepdims=True)

    norm_a = float(np.linalg.norm(Ac, ord="fro"))
    norm_b = float(np.linalg.norm(Bc, ord="fro"))
    if norm_a == 0.0 or norm_b == 0.0:
        return {"normalized_error": 1.0, "relative_error": 1.0, "aligned_cosine": 0.0}

    # Optimal orthogonal alignment via SVD of A^T B
    M = Ac.T @ Bc
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    R = U @ Vt
    trace_s = float(np.sum(s))

    # Normalized Frobenius distance on unit-norm centered matrices
    An = Ac / norm_a
    Bn = Bc / norm_b
    norm_err = float(np.linalg.norm(An @ R - Bn, ord="fro"))
    rel_err = float(np.linalg.norm(Ac @ R - Bc, ord="fro") / norm_b)
    aligned_cos = float(trace_s / (norm_a * norm_b))
    return {
        "normalized_error": norm_err,
        "relative_error": rel_err,
        "aligned_cosine": aligned_cos,
    }


def gini_coefficient(values: np.ndarray) -> float:
    """Compute Gini sparsity coefficient in [0, 1] for non-negative values."""
    v = np.asarray(values, dtype=np.float64)
    v = np.maximum(v, 0.0)
    total = float(np.sum(v))
    if v.size == 0 or total == 0.0:
        return 0.0
    v_sorted = np.sort(v)
    n = v_sorted.size
    index = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(index * v_sorted) / (n * total)) - (n + 1.0) / n)


def fourier_analysis_we(W_E: np.ndarray, p: int, energy_thresh: float = 0.03) -> dict[str, Any]:
    """1D real FFT along the vocabulary axis (0..p-1) of token embedding matrix W_E."""
    # Shape: (p, d_model)
    emb = W_E[:p, :].astype(np.float64)
    fft_coeffs = np.fft.rfft(emb, axis=0, norm="ortho")  # (p//2 + 1, d_model)
    norms_all = np.linalg.norm(fft_coeffs, axis=1)        # k = 0 .. (p-1)//2
    dc_norm = float(norms_all[0])
    freq_norms = norms_all[1:]                            # k = 1 .. (p-1)//2
    freq_energy = freq_norms ** 2
    total_energy = float(np.sum(freq_energy))
    energy_share = freq_energy / total_energy if total_energy > 0 else np.zeros_like(freq_energy)

    # Identify key frequencies: energy share >= threshold (or >= 3% of non-DC energy)
    ks = np.arange(1, len(freq_norms) + 1)
    order = np.argsort(freq_energy)[::-1]
    key_mask = energy_share >= energy_thresh
    key_freqs = sorted([int(k) for k in ks[key_mask]])

    # Also compute minimal set covering >= 90% of non-DC energy
    cum_share = np.cumsum(energy_share[order])
    n_90 = int(np.searchsorted(cum_share, 0.90) + 1) if total_energy > 0 else 0
    top_90_freqs = sorted([int(ks[i]) for i in order[:n_90]])
    top_6 = [
        {"k": int(ks[i]), "norm": float(freq_norms[i]), "energy_share": float(energy_share[i])}
        for i in order[:6]
    ]

    return {
        "dc_norm": dc_norm,
        "freq_indices": [int(k) for k in ks],
        "freq_norms": [float(x) for x in freq_norms],
        "energy_share": [float(x) for x in energy_share],
        "gini_norm": gini_coefficient(freq_norms),
        "gini_energy": gini_coefficient(freq_energy),
        "key_freqs_thresh": energy_thresh,
        "key_freqs": key_freqs,
        "n_freqs_90pct_energy": n_90,
        "top_90_freqs": top_90_freqs,
        "top_6": top_6,
        "fft_coeffs_real": None,  # omitted for JSON serialization
    }


def svd_rank_analysis(mat: np.ndarray) -> dict[str, Any]:
    """Compute SVD spectrum, effective rank (90/95/99% energy), and stable rank."""
    M = mat.astype(np.float64)
    s = np.linalg.svd(M, compute_uv=False)
    e = s ** 2
    total_e = float(np.sum(e))
    cum_e = np.cumsum(e) / total_e if total_e > 0 else np.zeros_like(e)

    def eff_rank(thresh: float) -> int:
        if total_e == 0:
            return 0
        return int(np.searchsorted(cum_e, thresh) + 1)

    stable_rank = float((total_e ** 2) / np.sum(e ** 2)) if total_e > 0 else 0.0
    p_dist = e / total_e if total_e > 0 else np.zeros_like(e)
    p_pos = p_dist[p_dist > 1e-15]
    entropy_rank = float(np.exp(-np.sum(p_pos * np.log(p_pos)))) if p_pos.size > 0 else 0.0

    norm_s = (s / s[0]).tolist() if (s.size > 0 and s[0] > 0) else []
    return {
        "shape": list(mat.shape),
        "singular_values_norm": [float(x) for x in norm_s],
        "cum_energy": [float(x) for x in cum_e],
        "eff_rank_90": eff_rank(0.90),
        "eff_rank_95": eff_rank(0.95),
        "eff_rank_99": eff_rank(0.99),
        "participation_ratio": stable_rank,
        "entropy_effective_rank": entropy_rank,
        "top1_energy_share": float(p_dist[0]) if p_dist.size > 0 else 0.0,
        "top10_energy_share": float(cum_e[min(9, len(cum_e) - 1)]) if cum_e.size > 0 else 0.0,
    }


def eval_full_universe(model: OneLayerTransformer, data: ModularAdditionData) -> tuple[float, float, torch.Tensor, torch.Tensor]:
    """Evaluate accuracy, loss, logits, and final hidden states over all p^2 examples."""
    model.eval()
    with torch.no_grad():
        logits, h_final = model(data.all_inputs, return_hidden=True)
        loss = float(F.cross_entropy(logits.to(torch.float64), data.all_targets).item())
        preds = logits.argmax(dim=-1)
        acc = float((preds == data.all_targets).float().mean().item())
    return acc, loss, logits, h_final


def fourier_ablation(
    model: OneLayerTransformer,
    data: ModularAdditionData,
    key_freqs: list[int],
    rng_seed: int = 123,
) -> dict[str, Any]:
    """Causally ablate W_E[:p] in Fourier space and measure full-universe accuracy/loss."""
    p = data.p
    orig_WE = model.W_E.detach().clone()
    orig_emb = orig_WE[:p, :].to(torch.float64).cpu().numpy()
    fft_emb = np.fft.rfft(orig_emb, axis=0)
    n_freqs = fft_emb.shape[0] - 1  # (p-1)//2

    def eval_with_mask(keep_mask: np.ndarray) -> tuple[float, float]:
        filtered_fft = fft_emb * keep_mask[:, None]
        recon = np.fft.irfft(filtered_fft, n=p, axis=0)
        with torch.no_grad():
            model.W_E[:p, :].copy_(torch.from_numpy(recon).to(dtype=orig_WE.dtype, device=orig_WE.device))
            acc, loss, _, _ = eval_full_universe(model, data)
            model.W_E.copy_(orig_WE)
        return acc, loss

    # (a) Baseline
    base_acc, base_loss, _, _ = eval_full_universe(model, data)

    # (b) Keep ONLY top key frequencies (plus DC k=0, and also test without DC)
    keep_only_dc = np.zeros(n_freqs + 1, dtype=np.float64)
    keep_only_dc[0] = 1.0
    for k in key_freqs:
        keep_only_dc[k] = 1.0
    keep_acc, keep_loss = eval_with_mask(keep_only_dc)

    keep_only_no_dc = keep_only_dc.copy()
    keep_only_no_dc[0] = 0.0
    keep_nodc_acc, keep_nodc_loss = eval_with_mask(keep_only_no_dc)

    # (c) Remove ONLY top key frequencies (keep DC and all other frequencies)
    remove_key = np.ones(n_freqs + 1, dtype=np.float64)
    for k in key_freqs:
        remove_key[k] = 0.0
    rem_acc, rem_loss = eval_with_mask(remove_key)

    # (d) Control: remove same number of random non-key frequencies
    non_key = [k for k in range(1, n_freqs + 1) if k not in key_freqs]
    rng = np.random.default_rng(rng_seed)
    rand_freqs = sorted([int(x) for x in rng.choice(non_key, size=min(len(key_freqs), len(non_key)), replace=False)])
    remove_rand = np.ones(n_freqs + 1, dtype=np.float64)
    for k in rand_freqs:
        remove_rand[k] = 0.0
    rand_acc, rand_loss = eval_with_mask(remove_rand)

    return {
        "key_freqs_used": key_freqs,
        "random_control_freqs": rand_freqs,
        "chance_acc": 1.0 / p,
        "baseline": {"acc": base_acc, "loss": base_loss},
        "keep_only_key_with_dc": {"acc": keep_acc, "loss": keep_loss},
        "keep_only_key_no_dc": {"acc": keep_nodc_acc, "loss": keep_nodc_loss},
        "remove_only_key": {"acc": rem_acc, "loss": rem_loss},
        "remove_random_non_key": {"acc": rand_acc, "loss": rand_loss},
    }


def _short_label(name: str) -> str:
    if name.startswith("grok_seed"):
        return f"G{name.replace('grok_seed', '')}"
    if name == "memo_ctrl_30":
        return "Mem30"
    if name == "memo_ctrl_100":
        return "Mem100"
    return name


def generate_plots(
    exp_dir: Path,
    run_names: list[str],
    grok_names: list[str],
    ctrl_names: list[str],
    histories: dict[str, dict[str, Any]],
    models_data: dict[str, dict[str, Any]],
    results: dict[str, Any],
) -> list[str]:
    """Generate the 5 required publication-quality figures into plots/."""
    plots_dir = exp_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 150,
    })

    grok_colors = plt.cm.tab10(np.linspace(0, 0.45, max(len(grok_names), 1)))
    ctrl_colors = {"memo_ctrl_30": "#d62728", "memo_ctrl_100": "#7f7f7f"}
    saved_plots: list[str] = []

    # 1. grokking_curves.png
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for i, name in enumerate(grok_names):
        h = histories[name]["history"]
        steps = np.array(h["step"])
        c = grok_colors[i]
        lbl = f"Grok seed {histories[name]['config']['seed']}"
        axes[0].plot(steps, np.array(h["test_acc"]) * 100, color=c, lw=1.8, label=f"{lbl} (test)")
        axes[0].plot(steps, np.array(h["train_acc"]) * 100, color=c, lw=1.0, ls="--", alpha=0.45)
        axes[1].semilogy(steps, np.maximum(h["test_loss"], 1e-7), color=c, lw=1.8, label=f"{lbl} (test)")
        axes[1].semilogy(steps, np.maximum(h["train_loss"], 1e-7), color=c, lw=1.0, ls="--", alpha=0.45)
        axes[2].plot(steps, h["weight_norm"], color=c, lw=1.8, label=lbl)

    for name in ctrl_names:
        h = histories[name]["history"]
        steps = np.array(h["step"])
        c = ctrl_colors.get(name, "#d62728")
        seed = histories[name]["config"]["seed"]
        frac = int(round(histories[name]["config"]["train_frac"] * 100))
        lbl = f"Memo ctrl wd=0 ({frac}%, s{seed})"
        if not np.all(np.isnan(h["test_acc"])):
            axes[0].plot(steps, np.array(h["test_acc"]) * 100, color=c, lw=2.0, ls="-.", label=f"{lbl} (test)")
            axes[1].semilogy(steps, np.maximum(h["test_loss"], 1e-7), color=c, lw=2.0, ls="-.", label=f"{lbl} (test)")
        else:
            axes[0].plot(steps, np.array(h["train_acc"]) * 100, color=c, lw=1.6, ls=":", label=f"{lbl} (train only)")
            axes[1].semilogy(steps, np.maximum(h["train_loss"], 1e-7), color=c, lw=1.6, ls=":", label=f"{lbl} (train only)")
        axes[2].plot(steps, h["weight_norm"], color=c, lw=2.0, ls="-.", label=lbl)

    axes[0].set_title("Accuracy vs. Optimization Step\n(solid = test, dashed = train)")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(-2, 104)
    axes[0].legend(fontsize=7.5, loc="lower right")

    axes[1].set_title("Cross-Entropy Loss (Log Scale)\n(solid = test, dashed = train)")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Loss")
    axes[1].legend(fontsize=7.5, loc="upper right")

    axes[2].set_title(r"Total Parameter Norm $\|\theta\|_2$ vs. Step")
    axes[2].set_xlabel("Step")
    axes[2].set_ylabel(r"$\|\theta\|_2$")
    axes[2].legend(fontsize=7.5, loc="best")

    fig.suptitle("Grokking Under Weight Decay (wd=1.0) vs. Memorization Control (wd=0.0), p=97", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out1 = plots_dir / "grokking_curves.png"
    fig.savefig(out1, bbox_inches="tight")
    plt.close(fig)
    saved_plots.append(out1.name)

    # 2. raw_vs_aligned_similarity.png
    labels = [_short_label(n) for n in run_names]
    n = len(run_names)
    raw_we = np.array(results["matrices"]["raw_WE_cosine"])
    cka_we = np.array(results["matrices"]["cka_WE"])
    cka_h = np.array(results["matrices"]["cka_hidden"])
    proc_we = np.array(results["matrices"]["procrustes_WE_cos"])

    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.4))
    mats = [
        (raw_we, "Raw $W_E$ Cosine Sim\n(coordinate-dependent)", -1.0, 1.0, "RdBu_r"),
        (proc_we, "Procrustes-Aligned $W_E$ Cos\n(optimal orthogonal $R$)", 0.0, 1.0, "viridis"),
        (cka_we, "Linear CKA on $W_E$\n(rotation-invariant)", 0.0, 1.0, "viridis"),
        (cka_h, "Linear CKA on Hidden $H$\n(final state at '=')", 0.0, 1.0, "viridis"),
    ]
    for ax, (mat, title, vmin, vmax, cmap) in zip(axes, mats):
        im = ax.imshow(mat, vmin=vmin, vmax=vmax, cmap=cmap)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.set_yticklabels(labels)
        ax.set_title(title)
        ax.grid(False)
        for r in range(n):
            for c in range(n):
                val = mat[r, c]
                txt_color = "white" if (cmap == "viridis" and val < 0.55) or (cmap == "RdBu_r" and abs(val) > 0.55) else "black"
                ax.text(c, r, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=7.5)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Direct Coordinate Comparison vs. Coordinate-Free Geometric Alignment Across Models", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out2 = plots_dir / "raw_vs_aligned_similarity.png"
    fig.savefig(out2, bbox_inches="tight")
    plt.close(fig)
    saved_plots.append(out2.name)

    # 3. fourier_spectra.png
    n_models = len(run_names)
    ncols = min(3, n_models)
    nrows = math.ceil(n_models / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.2 * nrows), squeeze=False)
    for idx, name in enumerate(run_names):
        r, c = divmod(idx, ncols)
        ax = axes[r][c]
        fa = results["fourier"][name]
        ks = np.array(fa["freq_indices"])
        norms = np.array(fa["freq_norms"])
        key_set = set(fa["key_freqs"])
        bar_colors = ["#1f77b4" if (k in key_set and name in grok_names) else ("#d62728" if name in ctrl_names else "#aec7e8") for k in ks]
        ax.bar(ks, norms, color=bar_colors, width=0.85)
        title_prefix = "Grok" if name in grok_names else "Memo Ctrl"
        seed = histories[name]["config"]["seed"]
        frac = int(round(histories[name]["config"]["train_frac"] * 100))
        ax.set_title(f"{title_prefix} ({frac}%, seed={seed}) | Gini={fa['gini_norm']:.2f}\nKey k: {fa['key_freqs'][:8]}{'...' if len(fa['key_freqs']) > 8 else ''}", fontsize=9.5)
        ax.set_xlabel("Frequency k")
        ax.set_ylabel("L2 Norm")
        ax.set_xlim(0, len(ks) + 1)
    for idx in range(n_models, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r][c].axis("off")

    fig.suptitle(r"1D Fourier Spectrum of Token Embeddings $W_E[0..p-1]$ Along Vocabulary Axis", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out3 = plots_dir / "fourier_spectra.png"
    fig.savefig(out3, bbox_inches="tight")
    plt.close(fig)
    saved_plots.append(out3.name)

    # 4. embedding_circles.png
    p = models_data[grok_names[0]]["W_E"].shape[0] - 1
    show_names = grok_names[:3] + ([ctrl_names[0]] if ctrl_names else [])
    fig, axes = plt.subplots(1, len(show_names), figsize=(4.3 * len(show_names), 4.2))
    if len(show_names) == 1:
        axes = [axes]
    tokens = np.arange(p)
    for ax, name in zip(axes, show_names):
        emb = models_data[name]["W_E"][:p, :].astype(np.float64)
        top_k = results["fourier"][name]["top_6"][0]["k"]
        angles = 2.0 * np.pi * top_k * tokens / p
        # Project embeddings onto the (cos, sin) Fourier basis plane at frequency top_k
        cos_b = np.cos(angles)
        sin_b = np.sin(angles)
        c_vec = (cos_b @ emb) / (p / 2.0)  # (d_model,)
        s_vec = (sin_b @ emb) / (p / 2.0)  # (d_model,)
        # Normalize pair to form an orthonormal 2D plane via SVD of [c_vec, s_vec]
        basis, _, _ = np.linalg.svd(np.stack([c_vec, s_vec], axis=1), full_matrices=False)
        proj = emb @ basis  # (p, 2)
        sc = ax.scatter(proj[:, 0], proj[:, 1], c=tokens, cmap="hsv", s=26, edgecolors="k", linewidths=0.25)
        # Connect tokens stepping by +1 mod p if grokked to highlight clock traversal
        if name in grok_names:
            # Find step size around the circle: stepping by inverse of top_k gives adjacent points
            inv_k = pow(int(top_k), -1, int(p))
            ring_order = [(i * inv_k) % p for i in range(p)] + [0]
            ax.plot(proj[ring_order, 0], proj[ring_order, 1], color="gray", alpha=0.35, lw=0.8, zorder=0)
        lbl = f"Grok seed {histories[name]['config']['seed']}" if name in grok_names else f"Memo ctrl (s{histories[name]['config']['seed']})"
        ax.set_title(f"{lbl}\nTop freq k={top_k} (energy {results['fourier'][name]['top_6'][0]['energy_share']*100:.1f}%)")
        ax.set_xlabel("Fourier axis 1")
        ax.set_ylabel("Fourier axis 2")
        ax.set_aspect("equal", adjustable="datalim")
    cbar = fig.colorbar(sc, ax=axes[-1], fraction=0.046, pad=0.04)
    cbar.set_label("Token value (0..p-1)")
    fig.suptitle("Emergent Clock Geometry: Token Embeddings Projected onto Top Fourier (cos, sin) Plane", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out4 = plots_dir / "embedding_circles.png"
    fig.savefig(out4, bbox_inches="tight")
    plt.close(fig)
    saved_plots.append(out4.name)

    # 5. singular_values.png
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for i, name in enumerate(grok_names):
        c = grok_colors[i]
        lbl = f"Grok seed {histories[name]['config']['seed']}"
        sv_we = results["rank"][name]["W_E"]["singular_values_norm"]
        sv_wl = results["rank"][name]["W_L"]["singular_values_norm"]
        axes[0].plot(range(1, len(sv_we) + 1), sv_we, color=c, lw=1.8, label=f"{lbl} (r95={results['rank'][name]['W_E']['eff_rank_95']})")
        axes[1].plot(range(1, len(sv_wl) + 1), sv_wl, color=c, lw=1.8, label=f"{lbl} (r95={results['rank'][name]['W_L']['eff_rank_95']})")

    for name in ctrl_names:
        c = ctrl_colors.get(name, "#d62728")
        frac = int(round(histories[name]["config"]["train_frac"] * 100))
        lbl = f"Memo ctrl ({frac}%)"
        sv_we = results["rank"][name]["W_E"]["singular_values_norm"]
        sv_wl = results["rank"][name]["W_L"]["singular_values_norm"]
        axes[0].plot(range(1, len(sv_we) + 1), sv_we, color=c, lw=2.2, ls="--", label=f"{lbl} (r95={results['rank'][name]['W_E']['eff_rank_95']})")
        axes[1].plot(range(1, len(sv_wl) + 1), sv_wl, color=c, lw=2.2, ls="--", label=f"{lbl} (r95={results['rank'][name]['W_L']['eff_rank_95']})")

    axes[0].set_title(r"Normalized Singular Values of $W_E[0..p-1]$" + "\n(sharp cliff = low-rank compression)")
    axes[0].set_xlabel("Singular Value Index")
    axes[0].set_ylabel(r"$\sigma_i / \sigma_1$")
    axes[0].set_xlim(1, p)
    axes[0].legend(fontsize=8)

    axes[1].set_title(r"Normalized Singular Values of $W_L = W_{\mathrm{out}} W_U$" + "\n(effective neuron-logit map)")
    axes[1].set_xlabel("Singular Value Index")
    axes[1].set_ylabel(r"$\sigma_i / \sigma_1$")
    axes[1].set_xlim(1, p)
    axes[1].legend(fontsize=8)

    fig.suptitle("SVD Compression & Effective Rank: Grokked Law-Discovery vs. Memorization Control", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out5 = plots_dir / "singular_values.png"
    fig.savefig(out5, bbox_inches="tight")
    plt.close(fig)
    saved_plots.append(out5.name)

    return saved_plots


def run_analysis(exp_dir: Path | str = ".", device: str = "cpu") -> dict[str, Any]:
    """Run all 5 invariance tests across trained checkpoints and generate plots."""
    exp_dir = Path(exp_dir)
    ckpt_root = exp_dir / "checkpoints"

    run_dirs = sorted([d for d in ckpt_root.iterdir() if d.is_dir() and (d / "final.pt").exists()])
    grok_names = sorted([d.name for d in run_dirs if d.name.startswith("grok_seed")])
    ctrl_names = sorted([d.name for d in run_dirs if d.name.startswith("memo_ctrl")])
    run_names = grok_names + ctrl_names

    if not grok_names:
        raise RuntimeError(f"No grokked checkpoints found in {ckpt_root}")

    histories: dict[str, dict[str, Any]] = {}
    models_data: dict[str, dict[str, Any]] = {}

    first_ckpt = torch.load(ckpt_root / grok_names[0] / "final.pt", map_location="cpu", weights_only=False)
    p = int(first_ckpt["config"]["p"])
    split_seed = int(first_ckpt["config"]["split_seed"])
    full_data = build_modular_addition_dataset(p=p, train_frac=0.3, split_seed=split_seed, device=device)

    print(f"Analyzing {len(run_names)} converged models ({len(grok_names)} grokked, {len(ctrl_names)} memo controls)...", flush=True)

    for name in run_names:
        rdir = ckpt_root / name
        with open(rdir / "metrics.json", "r", encoding="utf-8") as f:
            histories[name] = json.load(f)

        model, ckpt = load_model_from_checkpoint(rdir / "final.pt", device=device)
        init_model, _ = load_model_from_checkpoint(rdir / "init.pt", device=device)
        acc_all, loss_all, logits_all, h_final = eval_full_universe(model, full_data)
        theta = flatten_parameters(model).numpy()
        theta_init = flatten_parameters(init_model).numpy()
        W_E = model.W_E.detach().cpu().numpy().astype(np.float64)
        W_E_init = init_model.W_E.detach().cpu().numpy().astype(np.float64)
        W_L = model.get_effective_logit_matrix().detach().cpu().numpy().astype(np.float64)

        models_data[name] = {
            "model": model,
            "theta": theta,
            "theta_init": theta_init,
            "W_E": W_E,
            "W_E_init": W_E_init,
            "W_L": W_L,
            "H": h_final.detach().cpu().numpy().astype(np.float64),
            "logits": logits_all.detach().cpu().numpy().astype(np.float64),
            "full_acc": acc_all,
            "full_loss": loss_all,
            "final_step": ckpt["step"],
        }

    # --- Test 1: Raw theta constants & summary stats ---
    param_stats: dict[str, Any] = {}
    for name in run_names:
        th = models_data[name]["theta"]
        we = models_data[name]["W_E"][:p, :]
        param_stats[name] = {
            "n_params": int(th.size),
            "sum_theta": float(np.sum(th)),
            "mean_theta": float(np.mean(th)),
            "std_theta": float(np.std(th)),
            "l2_norm_theta": float(np.linalg.norm(th)),
            "sum_WE": float(np.sum(we)),
            "mean_WE": float(np.mean(we)),
            "std_WE": float(np.std(we)),
            "l2_norm_WE": float(np.linalg.norm(we)),
            "full_universe_acc": models_data[name]["full_acc"],
            "full_universe_loss": models_data[name]["full_loss"],
            "final_step": models_data[name]["final_step"],
            "memo_step": histories[name]["memo_step"],
            "grok_step": histories[name]["grok_step"],
        }

    # Pairwise matrices across all models
    n = len(run_names)
    raw_theta_cos = np.eye(n)
    raw_theta_l2 = np.zeros((n, n))
    raw_we_cos = np.eye(n)
    raw_we_l2 = np.zeros((n, n))
    cka_we = np.eye(n)
    cka_hidden = np.eye(n)
    cka_logits = np.eye(n)
    proc_we_norm_err = np.zeros((n, n))
    proc_we_rel_err = np.zeros((n, n))
    proc_we_cos = np.eye(n)
    proc_h_norm_err = np.zeros((n, n))
    proc_h_cos = np.eye(n)

    for i in range(n):
        for j in range(i + 1, n):
            ni, nj = run_names[i], run_names[j]
            di, dj = models_data[ni], models_data[nj]

            tc = cosine_sim_vec(di["theta"], dj["theta"])
            tl = float(np.linalg.norm(di["theta"] - dj["theta"]))
            wc = cosine_sim_vec(di["W_E"][:p].ravel(), dj["W_E"][:p].ravel())
            wl = float(np.linalg.norm(di["W_E"][:p] - dj["W_E"][:p]))

            cw = linear_cka(di["W_E"][:p], dj["W_E"][:p])
            ch = linear_cka(di["H"], dj["H"])
            cl = linear_cka(di["logits"], dj["logits"])
            pw = orthogonal_procrustes_metrics(di["W_E"][:p], dj["W_E"][:p])
            ph = orthogonal_procrustes_metrics(di["H"], dj["H"])

            raw_theta_cos[i, j] = raw_theta_cos[j, i] = tc
            raw_theta_l2[i, j] = raw_theta_l2[j, i] = tl
            raw_we_cos[i, j] = raw_we_cos[j, i] = wc
            raw_we_l2[i, j] = raw_we_l2[j, i] = wl
            cka_we[i, j] = cka_we[j, i] = cw
            cka_hidden[i, j] = cka_hidden[j, i] = ch
            cka_logits[i, j] = cka_logits[j, i] = cl
            proc_we_norm_err[i, j] = proc_we_norm_err[j, i] = pw["normalized_error"]
            proc_we_rel_err[i, j] = proc_we_rel_err[j, i] = pw["relative_error"]
            proc_we_cos[i, j] = proc_we_cos[j, i] = pw["aligned_cosine"]
            proc_h_norm_err[i, j] = proc_h_norm_err[j, i] = ph["normalized_error"]
            proc_h_cos[i, j] = proc_h_cos[j, i] = ph["aligned_cosine"]

    grok_pairs = [(i, j) for i in range(len(grok_names)) for j in range(i + 1, len(grok_names))]

    def pair_summary(mat: np.ndarray, pairs: list[tuple[int, int]]) -> dict[str, float]:
        vals = [float(mat[i, j]) for i, j in pairs]
        return {
            "mean": float(np.mean(vals)) if vals else 0.0,
            "std": float(np.std(vals)) if vals else 0.0,
            "min": float(np.min(vals)) if vals else 0.0,
            "max": float(np.max(vals)) if vals else 0.0,
        }

    # --- Test 2b: Exact orthogonal gauge symmetry on seed 0 ---
    base_name = grok_names[0]
    base_model = models_data[base_name]["model"]
    d_model = base_model.d_model
    gen = np.random.default_rng(2026)
    A = gen.standard_normal((d_model, d_model))
    Q_np, R_np = np.linalg.qr(A)
    # Haar-uniform sign fix
    signs = np.sign(np.diag(R_np))
    signs[signs == 0] = 1.0
    Q_np = Q_np * signs
    Q = torch.from_numpy(Q_np).to(dtype=base_model.W_E.dtype, device=device)
    rot_model = rotate_model_orthogonal(base_model, Q)

    with torch.no_grad():
        base_logits, base_h = base_model(full_data.all_inputs, return_hidden=True)
        rot_logits, rot_h = rot_model(full_data.all_inputs, return_hidden=True)
        pred_mismatch = float((base_logits.argmax(dim=-1) != rot_logits.argmax(dim=-1)).float().mean().item())
        max_logit_diff = float((base_logits - rot_logits).abs().max().item())
        mean_logit_diff = float((base_logits - rot_logits).abs().mean().item())

    th_base = flatten_parameters(base_model).numpy()
    th_rot = flatten_parameters(rot_model).numpy()
    we_base = base_model.W_E.detach().cpu().numpy()[:p].astype(np.float64)
    we_rot = rot_model.W_E.detach().cpu().numpy()[:p].astype(np.float64)
    rot_proc = orthogonal_procrustes_metrics(we_base, we_rot)

    orthogonal_symmetry_test = {
        "model": base_name,
        "prediction_error_rate": pred_mismatch,
        "max_abs_logit_diff": max_logit_diff,
        "mean_abs_logit_diff": mean_logit_diff,
        "fraction_params_changed_gt_1e6": float(np.mean(np.abs(th_rot - th_base) > 1e-6)),
        "raw_theta_cosine": cosine_sim_vec(th_base, th_rot),
        "raw_theta_l2_distance": float(np.linalg.norm(th_rot - th_base)),
        "theta_sum_before": float(np.sum(th_base)),
        "theta_sum_after": float(np.sum(th_rot)),
        "theta_l2_norm_before": float(np.linalg.norm(th_base)),
        "theta_l2_norm_after": float(np.linalg.norm(th_rot)),
        "raw_WE_cosine": cosine_sim_vec(we_base.ravel(), we_rot.ravel()),
        "cka_WE": linear_cka(we_base, we_rot),
        "cka_hidden": linear_cka(
            base_h.detach().cpu().numpy().astype(np.float64),
            rot_h.detach().cpu().numpy().astype(np.float64),
        ),
        "procrustes_WE_normalized_error": rot_proc["normalized_error"],
        "procrustes_WE_aligned_cosine": rot_proc["aligned_cosine"],
    }

    # --- Test 3: Fourier Basis ---
    fourier_results: dict[str, Any] = {}
    for name in run_names:
        fourier_results[name] = fourier_analysis_we(models_data[name]["W_E"], p, energy_thresh=0.03)
    # Also compute init baseline Fourier Gini for reference
    init_fourier = fourier_analysis_we(models_data[grok_names[0]]["W_E_init"], p, energy_thresh=0.03)

    # Pairwise Jaccard overlap of key frequencies across grokked seeds
    key_sets = {name: set(fourier_results[name]["key_freqs"]) for name in grok_names}
    common_freqs = sorted(set.intersection(*key_sets.values())) if key_sets else []
    union_freqs = sorted(set.union(*key_sets.values())) if key_sets else []
    jaccard_pairs: dict[str, float] = {}
    for i in range(len(grok_names)):
        for j in range(i + 1, len(grok_names)):
            ni, nj = grok_names[i], grok_names[j]
            inter = len(key_sets[ni] & key_sets[nj])
            union = len(key_sets[ni] | key_sets[nj])
            jaccard_pairs[f"{ni}_vs_{nj}"] = float(inter / union) if union > 0 else 0.0

    # --- Test 4: SVD Compression & Effective Rank ---
    rank_results: dict[str, Any] = {}
    for name in run_names:
        rank_results[name] = {
            "W_E": svd_rank_analysis(models_data[name]["W_E"][:p, :]),
            "W_L": svd_rank_analysis(models_data[name]["W_L"]),
        }

    # --- Test 5: Causal Ablation in Fourier Space ---
    ablation_results: dict[str, Any] = {}
    for idx, name in enumerate(grok_names):
        ablation_results[name] = fourier_ablation(
            models_data[name]["model"],
            full_data,
            fourier_results[name]["key_freqs"],
            rng_seed=100 + idx,
        )

    results: dict[str, Any] = {
        "meta": {
            "p": p,
            "vocab_size": p + 1,
            "total_universe_size": p * p,
            "d_model": d_model,
            "n_heads": base_model.n_heads,
            "d_mlp": base_model.d_mlp,
            "split_seed": split_seed,
            "run_names": run_names,
            "grok_names": grok_names,
            "ctrl_names": ctrl_names,
        },
        "param_stats": param_stats,
        "grok_pairwise_summary": {
            "raw_theta_cosine": pair_summary(raw_theta_cos, grok_pairs),
            "raw_theta_l2_distance": pair_summary(raw_theta_l2, grok_pairs),
            "raw_WE_cosine": pair_summary(raw_we_cos, grok_pairs),
            "raw_WE_l2_distance": pair_summary(raw_we_l2, grok_pairs),
            "cka_WE": pair_summary(cka_we, grok_pairs),
            "cka_hidden": pair_summary(cka_hidden, grok_pairs),
            "cka_logits": pair_summary(cka_logits, grok_pairs),
            "procrustes_WE_normalized_error": pair_summary(proc_we_norm_err, grok_pairs),
            "procrustes_WE_relative_error": pair_summary(proc_we_rel_err, grok_pairs),
            "procrustes_WE_aligned_cosine": pair_summary(proc_we_cos, grok_pairs),
            "procrustes_hidden_normalized_error": pair_summary(proc_h_norm_err, grok_pairs),
            "procrustes_hidden_aligned_cosine": pair_summary(proc_h_cos, grok_pairs),
        },
        "matrices": {
            "labels": run_names,
            "raw_theta_cosine": raw_theta_cos.tolist(),
            "raw_theta_l2": raw_theta_l2.tolist(),
            "raw_WE_cosine": raw_we_cos.tolist(),
            "raw_WE_l2": raw_we_l2.tolist(),
            "cka_WE": cka_we.tolist(),
            "cka_hidden": cka_hidden.tolist(),
            "cka_logits": cka_logits.tolist(),
            "procrustes_WE_normalized_error": proc_we_norm_err.tolist(),
            "procrustes_WE_relative_error": proc_we_rel_err.tolist(),
            "procrustes_WE_cos": proc_we_cos.tolist(),
            "procrustes_hidden_cos": proc_h_cos.tolist(),
        },
        "orthogonal_symmetry_test": orthogonal_symmetry_test,
        "fourier": fourier_results,
        "fourier_init_baseline": {
            "gini_norm": init_fourier["gini_norm"],
            "gini_energy": init_fourier["gini_energy"],
        },
        "fourier_overlap_grokked": {
            "common_freqs_all_seeds": common_freqs,
            "union_freqs_all_seeds": union_freqs,
            "jaccard_pairs": jaccard_pairs,
            "jaccard_mean": float(np.mean(list(jaccard_pairs.values()))) if jaccard_pairs else 0.0,
        },
        "rank": rank_results,
        "causal_ablation": ablation_results,
    }

    with open(exp_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    saved_plots = generate_plots(exp_dir, run_names, grok_names, ctrl_names, histories, models_data, results)
    results["plots"] = saved_plots
    with open(exp_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Saved results.json and {len(saved_plots)} plots: {saved_plots}", flush=True)
    return results


if __name__ == "__main__":
    run_analysis(Path(__file__).resolve().parent)
