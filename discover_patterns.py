"""Deep diagnostic script mining hidden patterns across all saved checkpoints."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from analyze import fourier_analysis_we, load_model_from_checkpoint
from dataset import build_modular_addition_dataset


def second_harmonic(k: int, p: int) -> int:
    """Fold 2k mod p into the real-FFT range 1..(p-1)//2."""
    h = (2 * k) % p
    if h > (p - 1) // 2:
        h = p - h
    return h


def fft_mode_norms(mat_p_by_d: np.ndarray, p: int) -> np.ndarray:
    """Return L2 norms for frequencies k=1..(p-1)//2 along axis 0."""
    fft_c = np.fft.rfft(mat_p_by_d[:p, :].astype(np.float64), axis=0, norm="ortho")
    return np.linalg.norm(fft_c, axis=1)[1:]  # length (p-1)//2


def analyze_harmonics(exp_dir: Path, names: list[str], p: int) -> dict[str, Any]:
    out = {}
    print("=== PATTERN 1: HARMONIC PAIRS (k <-> fold(2k mod p)) IN W_E AND W_U ===")
    for n in names:
        m, _ = load_model_from_checkpoint(exp_dir / f"checkpoints/{n}/final.pt")
        we = m.W_E.detach().numpy()[:p]
        wu = m.W_U.detach().numpy().T[:p]  # (p, d_model)
        wl = m.get_effective_logit_matrix().detach().numpy().T[:p]  # (p, d_mlp)

        ne = fft_mode_norms(we, p)
        nu = fft_mode_norms(wu, p)
        nl = fft_mode_norms(wl, p)

        fa_e = fourier_analysis_we(we, p, energy_thresh=0.03)
        fa_u = fourier_analysis_we(wu, p, energy_thresh=0.03)
        fa_l = fourier_analysis_we(wl, p, energy_thresh=0.03)

        # Correlation between W_E, W_U, and W_L frequency spectra
        corr_eu = float(np.corrcoef(ne, nu)[0, 1])
        corr_el = float(np.corrcoef(ne, nl)[0, 1])
        corr_ul = float(np.corrcoef(nu, nl)[0, 1])

        # Check 2k mod p partner rank/energy for every key frequency in W_E
        pairs = []
        top_e_share = ne**2 / np.sum(ne**2)
        bg_mean_share = float(np.median(top_e_share))
        for k in fa_e["key_freqs"]:
            h = second_harmonic(k, p)
            h_share = float(top_e_share[h - 1])
            h_ratio = h_share / bg_mean_share if bg_mean_share > 0 else 0.0
            pairs.append({
                "k": k,
                "k_share": float(top_e_share[k - 1]),
                "h_2k": h,
                "h_share": h_share,
                "h_vs_median_ratio": h_ratio,
                "h_in_key_freqs": h in fa_e["key_freqs"],
            })

        # Compute exact fraction of total 2D-DFT-matched trig energy in logit table
        print(f"\n[{n}]")
        print(f"  W_E key k: {fa_e['key_freqs']}")
        print(f"  W_U key k: {fa_u['key_freqs']}")
        print(f"  W_L key k: {fa_l['key_freqs']}")
        print(f"  Spectrum corr: r(W_E,W_U)={corr_eu:.4f} | r(W_E,W_L)={corr_el:.4f} | r(W_U,W_L)={corr_ul:.4f}")
        print(f"  Jaccard(W_E,W_U)={len(set(fa_e['key_freqs'])&set(fa_u['key_freqs']))/max(1,len(set(fa_e['key_freqs'])|set(fa_u['key_freqs']))):.3f}")
        for pr in pairs:
            print(f"    k={pr['k']:2d} ({pr['k_share']*100:5.1f}%) -> 2k mod {p} = {pr['h_2k']:2d} ({pr['h_share']*100:5.1f}%, {pr['h_vs_median_ratio']:5.1f}x median, in_key={pr['h_in_key_freqs']})")

        out[n] = {
            "we_key": fa_e["key_freqs"],
            "wu_key": fa_u["key_freqs"],
            "wl_key": fa_l["key_freqs"],
            "corr_we_wu": corr_eu,
            "corr_we_wl": corr_el,
            "corr_wu_wl": corr_ul,
            "harmonic_pairs": pairs,
        }
    return out


def analyze_logit_table_trig_match(exp_dir: Path, names: list[str], p: int) -> dict[str, Any]:
    """Check how much of the FULL (p x p x p) logit table is explained by pure cos(2pi*k*(a+b-c)/p)."""
    print("\n=== PATTERN 2: EXACT COS(w_k(a+b-c)) DECOMPOSITION OF FULL LOGIT TABLE ===")
    data = build_modular_addition_dataset(p=p, train_frac=0.3, split_seed=42)
    a = data.all_inputs[:, 0].numpy()
    b = data.all_inputs[:, 1].numpy()
    c = np.arange(p)[None, :]
    diff = (a[:, None] + b[:, None] - c) % p  # (p^2, p)

    out = {}
    for n in names:
        m, _ = load_model_from_checkpoint(exp_dir / f"checkpoints/{n}/final.pt")
        with torch.no_grad():
            logits = m(data.all_inputs).numpy().astype(np.float64)
        # Center logits per example (softmax invariant)
        L = logits - logits.mean(axis=1, keepdims=True)
        total_energy = float(np.sum(L ** 2))

        # Project onto orthonormal basis cos(2pi k (a+b-c)/p) for k = 1..(p-1)//2
        # For fixed k, ||cos||_F^2 = p^3 / 2
        shares = []
        for k in range(1, (p - 1) // 2 + 1):
            wave = np.cos(2.0 * np.pi * k * diff / p)
            coeff = float(np.sum(L * wave)) / float(np.sum(wave ** 2))
            proj_e = float(np.sum((coeff * wave) ** 2))
            shares.append((k, proj_e / total_energy, coeff))
        shares_sorted = sorted(shares, key=lambda x: x[1], reverse=True)
        top_sum = sum(s[1] for s in shares_sorted[:6])
        all_sum = sum(s[1] for s in shares)
        print(f"  [{n}] pure cos(w_k(a+b-c)) explains: top-6={top_sum*100:.2f}% | ALL 48={all_sum*100:.2f}% | top-5={[(k, round(e*100,1)) for k,e,_ in shares_sorted[:5]]}")

        # Test commutativity error: ||L(a,b) - L(b,a)|| / ||L(a,b)||
        L_grid = L.reshape(p, p, p)
        comm_err = float(np.linalg.norm(L_grid - L_grid.transpose(1, 0, 2)) / np.linalg.norm(L_grid))
        print(f"          exact logit commutativity error ||L(a,b)-L(b,a)||/||L|| = {comm_err:.4f}")

        # Diagonal/anti-diagonal symmetry: shift invariance L(a+1, b-1, c) == L(a, b, c)
        a_p1 = (np.arange(p) + 1) % p
        b_m1 = (np.arange(p) - 1) % p
        L_shifted = L_grid[a_p1[:, None], b_m1[None, :], :]
        shift_err = float(np.linalg.norm(L_grid - L_shifted) / np.linalg.norm(L_grid))
        print(f"          exact group shift-invariance error ||L(a+1,b-1)-L(a,b)||/||L|| = {shift_err:.4f}")

        # Output-shift invariance (equivariance): L(a+1, b, c+1) == L(a, b, c)
        c_p1 = (np.arange(p) + 1) % p
        L_equiv = L_grid[a_p1[:, None, None], np.arange(p)[None, :, None], c_p1[None, None, :]]
        equiv_err = float(np.linalg.norm(L_grid - L_equiv) / np.linalg.norm(L_grid))
        print(f"          exact equivariance error ||L(a+1,b,c+1)-L(a,b,c)||/||L|| = {equiv_err:.4f}")

        # Check argmax prediction agreement across models
        out[n] = {
            "top6_pure_cos_energy_pct": top_sum * 100,
            "all48_pure_cos_energy_pct": all_sum * 100,
            "top6": [{"k": k, "pct": e * 100, "coeff": cf} for k, e, cf in shares_sorted[:6]],
            "commutativity_error": comm_err,
            "shift_invariance_error": shift_err,
            "equivariance_error": equiv_err,
        }
    return out


def analyze_attention_and_neurons(exp_dir: Path, names: list[str], p: int) -> dict[str, Any]:
    """Inspect attention head patterns, per-head balancing, and MLP neuron frequency purity."""
    print("\n=== PATTERN 3: ATTENTION HEADS, PER-HEAD BALANCING, AND MONOSEMANTIC NEURONS ===")
    data = build_modular_addition_dataset(p=p, train_frac=0.3, split_seed=42)
    out = {}
    for n in names:
        m, _ = load_model_from_checkpoint(exp_dir / f"checkpoints/{n}/final.pt")
        with torch.no_grad():
            x = m.W_E[data.all_inputs] + m.W_pos.unsqueeze(0)
            bsz, slen, _ = x.shape
            wq = m.W_Q.permute(1, 0, 2).reshape(m.d_model, m.d_model)
            wk = m.W_K.permute(1, 0, 2).reshape(m.d_model, m.d_model)
            x_eq = x[:, -1:, :]
            q_eq = (x_eq @ wq).view(bsz, 1, m.n_heads, m.d_head).transpose(1, 2)
            k = (x @ wk).view(bsz, slen, m.n_heads, m.d_head).transpose(1, 2)
            scores = (q_eq @ k.transpose(-2, -1)) * (m.d_head ** -0.5)
            attn = F.softmax(scores, dim=-1).squeeze(2).numpy()  # (p^2, n_heads, 3)

        mean_attn = attn.mean(axis=0)  # (4, 3)
        std_attn = attn.std(axis=0)
        head_qk_norms = [(float(m.W_Q[h].norm()), float(m.W_K[h].norm())) for h in range(m.n_heads)]
        head_vo_norms = [(float(m.W_V[h].norm()), float(m.W_O[h].norm())) for h in range(m.n_heads)]

        # Monosemanticity of MLP neurons in W_L = W_out @ W_U (shape: 512 x 97)
        wl = m.get_effective_logit_matrix().detach().numpy()  # (512, 97)
        fft_n = np.abs(np.fft.rfft(wl, axis=1, norm="ortho"))[:, 1:] ** 2  # (512, 48)
        row_e = fft_n.sum(axis=1)
        active = row_e > (0.05 * np.max(row_e))
        dom_purity = (fft_n[active].max(axis=1) / row_e[active]) if active.any() else np.array([0.0])
        dom_k = (fft_n[active].argmax(axis=1) + 1) if active.any() else np.array([])
        freq_counts = {int(k): int(c) for k, c in zip(*np.unique(dom_k, return_counts=True))} if dom_k.size else {}
        top_freq_counts = dict(sorted(freq_counts.items(), key=lambda kv: kv[1], reverse=True)[:8])

        print(f"\n[{n}]")
        for h in range(m.n_heads):
            print(f"  Head {h}: attn(a,b,=)=[{mean_attn[h,0]:.3f}, {mean_attn[h,1]:.3f}, {mean_attn[h,2]:.3f}] (std={std_attn[h,0]:.3f}) | ||Q,K||={head_qk_norms[h][0]:.2f},{head_qk_norms[h][1]:.2f} | ||V,O||={head_vo_norms[h][0]:.2f},{head_vo_norms[h][1]:.2f}")
        print(f"  MLP neurons active (>5% max): {int(active.sum())}/512 | mean 1-freq purity={dom_purity.mean()*100:.1f}% | median={np.median(dom_purity)*100:.1f}% | >90% pure={(dom_purity>0.9).sum()}/{int(active.sum())}")
        print(f"  Top neuron dominant freqs (k: count): {top_freq_counts}")

        out[n] = {
            "mean_attn": mean_attn.tolist(),
            "std_attn": std_attn.tolist(),
            "head_qk_norms": head_qk_norms,
            "head_vo_norms": head_vo_norms,
            "n_active_neurons": int(active.sum()),
            "mean_neuron_1freq_purity": float(dom_purity.mean()),
            "median_neuron_1freq_purity": float(np.median(dom_purity)),
            "n_gt90_pure_neurons": int((dom_purity > 0.9).sum()),
            "top_neuron_freq_counts": top_freq_counts,
        }
    return out


def analyze_weight_balancing_and_harmonic_ablation(exp_dir: Path, p: int) -> dict[str, Any]:
    """Test whether removing the 2k mod p harmonics vs primary freqs breaks accuracy."""
    print("\n=== PATTERN 4: CAUSAL ROLE OF 2k mod p HARMONICS & BILINEAR W_E-W_U SYMMETRY ===")
    data = build_modular_addition_dataset(p=p, train_frac=0.3, split_seed=42)
    out = {}

    for n in ["grok_seed0", "grok_seed1", "grok_seed2"]:
        m, _ = load_model_from_checkpoint(exp_dir / f"checkpoints/{n}/final.pt")
        we = m.W_E.detach().numpy()[:p]
        fa = fourier_analysis_we(we, p, energy_thresh=0.03)
        # Partition key freqs into dominant primaries vs weaker/harmonic partners
        ranked = sorted(fa["top_6"], key=lambda d: d["energy_share"], reverse=True)
        # Check rank of W_L and compare to 2 * number of strong freqs
        wl = m.get_effective_logit_matrix().detach().numpy()
        sv_wl = np.linalg.svd(wl, compute_uv=False)
        cum_wl = np.cumsum(sv_wl**2) / np.sum(sv_wl**2)

        # Check exact cosine correlation between W_E(t) and W_U(:, t) for tokens 0..p-1
        wu_t = m.W_U.detach().numpy().T[:p]
        we_wu_diag = np.sum((we / np.linalg.norm(we, axis=1, keepdims=True)) * (wu_t / np.linalg.norm(wu_t, axis=1, keepdims=True)), axis=1)

        # Check exact rank of each frequency's W_E slice (2D circle check!)
        fft_e = np.fft.rfft(we, axis=0, norm="ortho")[1:]  # (48, 128) complex
        freq_ranks = []
        for k in fa["key_freqs"]:
            # Stack real and imag parts: (2, 128)
            ri = np.stack([fft_e[k - 1].real, fft_e[k - 1].imag], axis=0)
            s = np.linalg.svd(ri, compute_uv=False)
            circ_ratio = float(s[1] / s[0]) if s[0] > 0 else 0.0  # 1.0 = PERFECT circle!
            freq_ranks.append({"k": k, "circularity_s2_over_s1": circ_ratio})

        # Also check removing SINGLE key frequencies one by one
        orig_WE = m.W_E.detach().clone()
        orig_emb = orig_WE[:p].to(torch.float64).numpy()
        fft_emb = np.fft.rfft(orig_emb, axis=0)
        single_abl = []
        for k in fa["key_freqs"]:
            mask = np.ones(fft_emb.shape[0])
            mask[k] = 0.0
            recon = np.fft.irfft(fft_emb * mask[:, None], n=p, axis=0)
            with torch.no_grad():
                m.W_E[:p].copy_(torch.from_numpy(recon).float())
                acc = float((m(data.all_inputs).argmax(-1) == data.all_targets).float().mean().item())
                m.W_E.copy_(orig_WE)
            single_abl.append({"k": k, "acc_without_k": acc * 100})

        print(f"\n[{n}]")
        print(f"  W_E <-> W_U per-token cosine (mean): {we_wu_diag.mean():+.4f} (std={we_wu_diag.std():.4f})")
        print(f"  Circle perfection (s2/s1, 1.00=exact circle): {[(d['k'], round(d['circularity_s2_over_s1'], 3)) for d in freq_ranks]}")
        print(f"  W_L cumulative energy at r=2,4,6,8,10: {[round(float(cum_wl[i])*100,1) for i in [1,3,5,7,9]]}")
        print(f"  Single-freq ablation (acc after removing JUST 1 freq k): {[(d['k'], round(d['acc_without_k'], 1)) for d in single_abl]}")

        out[n] = {
            "we_wu_token_cos_mean": float(we_wu_diag.mean()),
            "freq_circularity": freq_ranks,
            "wl_cum_energy_2_4_6_8_10": [float(cum_wl[i]) for i in [1, 3, 5, 7, 9]],
            "single_freq_ablation": single_abl,
        }
    return out


def main() -> None:
    exp_dir = Path(__file__).resolve().parent
    names = ["grok_seed0", "grok_seed1", "grok_seed2", "memo_ctrl_100", "memo_ctrl_30"]
    p = 97

    res = {
        "harmonics": analyze_harmonics(exp_dir, names, p),
        "logit_trig": analyze_logit_table_trig_match(exp_dir, names, p),
        "attn_and_neurons": analyze_attention_and_neurons(exp_dir, names, p),
        "symmetry_and_single_ablation": analyze_weight_balancing_and_harmonic_ablation(exp_dir, p),
    }
    with open(exp_dir / "hidden_patterns.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("\nSaved hidden_patterns.json!")


if __name__ == "__main__":
    main()
