#!/usr/bin/env python3
"""GPU-batched verification suite for Anti-Triad (Sidon-Set) Frequency Exclusion.

Completely self-contained (zero repo imports) so it runs directly on Google Colab:
  - Via Google Colab CLI:  colab run --gpu T4 verify_antitriad_gpu.py
  - Via Colab Notebook:    verify_antitriad_colab.ipynb (Open in Colab -> Run All)
  - Local CPU smoke test:  python3 verify_antitriad_gpu.py --smoke

Experimental Conditions (every run uses a UNIQUE (split_seed, model_seed) pair!):
  1. ce_gelu_p97     : CE loss, GELU,      p=97, wd=1.0, train_frac=0.4 (primary test)
  2. ce_gelu_p73     : CE loss, GELU,      p=73, wd=1.0, train_frac=0.4 (second prime)
  3. mse_gelu_p97    : MSE loss, GELU,     p=97, wd=1.0, train_frac=0.4 (mechanism control!)
     Prediction: CE's exp(...) penalizes 3rd moment S^3 = 6*n_dist + 3*n_dbl (r=+0.91),
     while MSE only feels L2/Parseval (2nd moment), so CE should suppress triads more.
  4. ce_quad_p97     : CE loss, Quadratic, p=97, wd=1.0, train_frac=0.4 (activation control!)
     Tests whether exact bilinear x^2 activation shows equal/stronger triad suppression.
  5. rand_label_p73  : CE loss, GELU,      p=73, wd=1.0, random labels (Benford/kurtosis ctrl!)
     Tests whether Benford MAD drop + excess kurtosis spike tracks law discovery vs wd alone.

Pre-registered Frequency Extraction (matches analyze.py):
  - 1D rFFT (norm="ortho") along vocabulary axis 0..p-1
  - Key frequencies: energy_share >= 0.03 (3% of non-DC energy)
  - Sensitivity checks also computed at energy_thresh=0.05 and fixed top-K (K=3,4,5)

Statistical Tests (10,000 Monte Carlo nulls per condition):
  - W_L primary distinct triads (k_i +/- k_j === +/- k_l mod p) vs uniform random null
  - W_L primary 2k double pairs (2*k_i === +/- k_j mod p) vs uniform random null
  - W_L exact 3rd moment m3 = mean(S^3) and 4th moment m4 = mean(S^4) (additive energy E+)
  - W_E key distinct triads vs BOTH naive uniform null AND conditional (F U 2F) null!
  - Cross-condition permutation tests: CE vs MSE, GELU vs Quadratic, p=97 vs p=73
  - Benford first-digit MAD + excess kurtosis: grokked vs random-label wd=1.0 control
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Batched 1-layer Transformer (no LayerNorm) — mathematically identical to
# running B completely independent OneLayerTransformer models in parallel!
# ---------------------------------------------------------------------------
class BatchedOneLayerTransformer(nn.Module):
    def __init__(
        self,
        batch_models: int,
        p: int,
        d_model: int = 128,
        n_heads: int = 4,
        d_mlp: int = 512,
        seq_len: int = 3,
        activation: str = "gelu",
        model_seeds: list[int] | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        if activation not in {"gelu", "quad"}:
            raise ValueError(f"Unsupported activation: {activation}")

        self.B = batch_models
        self.p = p
        self.vocab_size = p + 1
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_mlp = d_mlp
        self.seq_len = seq_len
        self.activation = activation

        if model_seeds is None:
            model_seeds = list(range(batch_models))
        assert len(model_seeds) == batch_models

        W_E = torch.empty(self.B, self.vocab_size, d_model)
        W_pos = torch.empty(self.B, seq_len, d_model)
        W_Q = torch.empty(self.B, n_heads, d_model, self.d_head)
        W_K = torch.empty(self.B, n_heads, d_model, self.d_head)
        W_V = torch.empty(self.B, n_heads, d_model, self.d_head)
        W_O = torch.empty(self.B, n_heads, self.d_head, d_model)
        W_in = torch.empty(self.B, d_model, d_mlp)
        b_in = torch.zeros(self.B, d_mlp)
        W_out = torch.empty(self.B, d_mlp, d_model)
        b_out = torch.zeros(self.B, d_model)
        W_U = torch.empty(self.B, d_model, p)

        # Deterministic per-model initialization matching model.py exactly
        for b, seed in enumerate(model_seeds):
            g = torch.Generator(device="cpu").manual_seed(int(seed))
            W_E[b] = torch.randn(self.vocab_size, d_model, generator=g) / math.sqrt(d_model)
            W_pos[b] = torch.randn(seq_len, d_model, generator=g) / math.sqrt(d_model)
            W_Q[b] = torch.randn(n_heads, d_model, self.d_head, generator=g) / math.sqrt(d_model)
            W_K[b] = torch.randn(n_heads, d_model, self.d_head, generator=g) / math.sqrt(d_model)
            W_V[b] = torch.randn(n_heads, d_model, self.d_head, generator=g) / math.sqrt(d_model)
            W_O[b] = torch.randn(n_heads, self.d_head, d_model, generator=g) / math.sqrt(self.d_head * n_heads)
            W_in[b] = torch.randn(d_model, d_mlp, generator=g) / math.sqrt(d_model)
            W_out[b] = torch.randn(d_mlp, d_model, generator=g) / math.sqrt(d_mlp)
            W_U[b] = torch.randn(d_model, p, generator=g) / math.sqrt(d_model)

        self.W_E = nn.Parameter(W_E.to(device))
        self.W_pos = nn.Parameter(W_pos.to(device))
        self.W_Q = nn.Parameter(W_Q.to(device))
        self.W_K = nn.Parameter(W_K.to(device))
        self.W_V = nn.Parameter(W_V.to(device))
        self.W_O = nn.Parameter(W_O.to(device))
        self.W_in = nn.Parameter(W_in.to(device))
        self.b_in = nn.Parameter(b_in.to(device))
        self.W_out = nn.Parameter(W_out.to(device))
        self.b_out = nn.Parameter(b_out.to(device))
        self.W_U = nn.Parameter(W_U.to(device))

        self.register_buffer(
            "b_idx",
            torch.arange(self.B, device=device, dtype=torch.long)[:, None, None],
            persistent=False,
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (B, N, 3) -> logits: (B, N, p)."""
        B, N, S = tokens.shape
        x = self.W_E[self.b_idx, tokens] + self.W_pos.unsqueeze(1)  # (B, N, 3, d_model)

        wq = self.W_Q.permute(0, 2, 1, 3).reshape(B, self.d_model, self.d_model)
        wk = self.W_K.permute(0, 2, 1, 3).reshape(B, self.d_model, self.d_model)
        wv = self.W_V.permute(0, 2, 1, 3).reshape(B, self.d_model, self.d_model)
        wo = self.W_O.reshape(B, self.d_model, self.d_model)

        x_eq = x[:, :, -1:, :]  # (B, N, 1, d_model)
        q_eq = torch.matmul(x_eq, wq.unsqueeze(1)).view(B, N, 1, self.n_heads, self.d_head).transpose(2, 3)
        k = torch.matmul(x, wk.unsqueeze(1)).view(B, N, S, self.n_heads, self.d_head).transpose(2, 3)
        v = torch.matmul(x, wv.unsqueeze(1)).view(B, N, S, self.n_heads, self.d_head).transpose(2, 3)

        scores = torch.matmul(q_eq, k.transpose(-2, -1)) * (self.d_head ** -0.5)
        attn = F.softmax(scores, dim=-1)
        z_eq = torch.matmul(attn, v).transpose(2, 3).reshape(B, N, self.d_model)
        h_eq = x[:, :, -1, :] + torch.bmm(z_eq, wo)

        pre = torch.bmm(h_eq, self.W_in) + self.b_in.unsqueeze(1)
        if self.activation == "gelu":
            mlp_h = F.gelu(pre)
        else:
            # Quadratic activation (scaled by 0.5 for comparable variance near initialization)
            mlp_h = 0.5 * pre * pre
        h_final = h_eq + torch.bmm(mlp_h, self.W_out) + self.b_out.unsqueeze(1)
        return torch.bmm(h_final, self.W_U)


def build_universe(p: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    grid = torch.arange(p, dtype=torch.long)
    a = grid.repeat_interleave(p)
    b = grid.repeat(p)
    eq = torch.full_like(a, p)
    inputs = torch.stack([a, b, eq], dim=1).to(device)  # (p^2, 3)
    targets = ((a + b) % p).to(device)                  # (p^2,)
    return inputs, targets


def compute_loss_per_model(logits: torch.Tensor, targets: torch.Tensor, loss_type: str) -> torch.Tensor:
    B, N, P = logits.shape
    if loss_type == "ce":
        return F.cross_entropy(logits.reshape(-1, P), targets.reshape(-1), reduction="none").view(B, N).mean(dim=1)
    if loss_type == "mse":
        oh = F.one_hot(targets, num_classes=P).to(logits.dtype)
        # Sum over class axis so per-example L2 target norm is 1.0 (standard modular-addition MSE)
        return ((logits - oh) ** 2).sum(dim=-1).mean(dim=1)
    raise ValueError(f"Unsupported loss_type: {loss_type}")


# ---------------------------------------------------------------------------
# Fourier, Triad, Additive Energy, and Benford/Kurtosis Metrics
# ---------------------------------------------------------------------------
def fold_mod_p(x: int, p: int) -> int:
    x %= p
    return min(x, p - x)


def fourier_metrics(mat_vocab_by_d: np.ndarray, p: int, energy_thresh: float = 0.03) -> dict[str, Any]:
    """mat_vocab_by_d: shape (p, d). Returns key freqs (3%, 5%), top-K, and Gini."""
    x = mat_vocab_by_d.astype(np.float64)
    fft = np.fft.rfft(x, axis=0, norm="ortho")
    norms_all = np.linalg.norm(fft, axis=1)
    freq_norms = norms_all[1:]
    energy = freq_norms ** 2
    total_e = float(energy.sum())
    share = energy / total_e if total_e > 0 else np.zeros_like(energy)
    ks = np.arange(1, len(freq_norms) + 1)
    order = np.argsort(energy)[::-1]

    def gini(vals: np.ndarray) -> float:
        s = float(vals.sum())
        if s <= 0:
            return 0.0
        sv = np.sort(vals)
        n = len(sv)
        idx = np.arange(1, n + 1)
        return float((2.0 * np.sum(idx * sv) / (n * s)) - (n + 1) / n)

    return {
        "key_freqs_03": sorted(int(k) for k in ks[share >= energy_thresh]),
        "key_freqs_05": sorted(int(k) for k in ks[share >= 0.05]),
        "top3": sorted(int(ks[i]) for i in order[:3]),
        "top4": sorted(int(ks[i]) for i in order[:4]),
        "top5": sorted(int(ks[i]) for i in order[:5]),
        "gini_norm": gini(freq_norms),
        "gini_energy": gini(energy),
        "top_energy_share_sum": float(np.sum(share[share >= energy_thresh])),
    }


def count_triads_and_doubles(freqs: list[int], p: int) -> tuple[int, int]:
    """distinct_triads: unordered {i<j<l} with k_i +/- k_j === +/- k_l (mod p).
    double_pairs: ordered (i != j) with 2*k_i === +/- k_j (mod p).
    """
    fs = sorted(set(freqs))
    k = len(fs)
    n_dist = 0
    for i in range(k):
        for j in range(i + 1, k):
            a, b = fs[i], fs[j]
            s1 = (a + b) % p
            s2 = (a - b) % p
            s3 = (b - a) % p
            s4 = (p - s1) % p
            for l in range(j + 1, k):
                c = fs[l]
                if c == s1 or c == s2 or c == s3 or c == s4:
                    n_dist += 1
    n_dbl = 0
    for i in range(k):
        d1 = (2 * fs[i]) % p
        d2 = (p - d1) % p
        for j in range(k):
            if i != j and (fs[j] == d1 or fs[j] == d2):
                n_dbl += 1
    return n_dist, n_dbl


def cosine_moments(freqs: list[int], p: int) -> tuple[float, float, float]:
    """Return (m3, m4, min_margin) for S(delta) = sum_{k in freqs} cos(2*pi*k*delta/p)."""
    if not freqs:
        return 0.0, 0.0, 0.0
    d = np.arange(p, dtype=np.float64)
    S = np.zeros(p, dtype=np.float64)
    for f in freqs:
        S += np.cos(2.0 * math.pi * f * d / p)
    return float(np.mean(S ** 3)), float(np.mean(S ** 4)), float(S[0] - S[1:].max())


def benford_and_kurtosis(arrays: list[np.ndarray]) -> tuple[float, float]:
    w = np.concatenate([a.astype(np.float64).ravel() for a in arrays])
    abs_w = np.abs(w)
    abs_w = abs_w[abs_w > 1e-12]
    if abs_w.size == 0:
        return 0.0, 0.0
    digits = np.floor(abs_w / (10.0 ** np.floor(np.log10(abs_w)))).astype(np.int64)
    digits = np.clip(digits, 1, 9)
    obs = np.bincount(digits, minlength=10)[1:10] / abs_w.size
    benford = np.log10(1.0 + 1.0 / np.arange(1, 10))
    mad = float(np.mean(np.abs(obs - benford)))

    mu = float(w.mean())
    std = float(w.std())
    kurt = float(np.mean(((w - mu) / std) ** 4) - 3.0) if std > 1e-12 else 0.0
    return mad, kurt


def extract_model_snapshot(
    model: BatchedOneLayerTransformer,
    b: int,
    p: int,
) -> dict[str, Any]:
    W_E = model.W_E[b, :p].detach().float().cpu().numpy()
    W_in = model.W_in[b].detach().float().cpu().numpy()
    W_out = model.W_out[b].detach().float().cpu().numpy()
    W_U = model.W_U[b].detach().float().cpu().numpy()
    W_L = (W_out @ W_U).T  # (p, d_mlp)

    fa_we = fourier_metrics(W_E, p, energy_thresh=0.03)
    fa_wl = fourier_metrics(W_L, p, energy_thresh=0.03)

    # W_E^T W_E and W_L^T W_L effective rank @ 95%
    def eff_rank_95(mat: np.ndarray) -> int:
        s = np.linalg.svd(mat.astype(np.float64), compute_uv=False)
        e = s ** 2
        if e.sum() <= 0:
            return 0
        return int(np.searchsorted(np.cumsum(e) / e.sum(), 0.95) + 1)

    mad, kurt = benford_and_kurtosis([W_E, W_in, W_out, W_U])

    # Compute exact triad/double/moment metrics for pre-registered key sets
    stats: dict[str, Any] = {}
    for label, fs in [
        ("wl_03", fa_wl["key_freqs_03"]),
        ("wl_05", fa_wl["key_freqs_05"]),
        ("wl_top4", fa_wl["top4"]),
        ("we_03", fa_we["key_freqs_03"]),
        ("we_05", fa_we["key_freqs_05"]),
    ]:
        nd, nb = count_triads_and_doubles(fs, p)
        m3, m4, mm = cosine_moments(fs, p)
        stats[label] = {
            "freqs": fs,
            "k": len(fs),
            "dist_triads": nd,
            "doubles": nb,
            "m3": m3,
            "m4": m4,
            "min_margin": mm,
        }

    # Check fraction of extra W_E keys (not in W_L) that are exact 2k mod p harmonics
    wl_set = set(fa_wl["key_freqs_03"])
    dbls = {fold_mod_p(2 * x, p) for x in wl_set}
    extra_we = sorted(set(fa_we["key_freqs_03"]) - wl_set)
    all_extra_are_2k = all(e in dbls for e in extra_we) if extra_we else True

    return {
        "we_gini_norm": fa_we["gini_norm"],
        "we_gini_energy": fa_we["gini_energy"],
        "wl_gini_energy": fa_wl["gini_energy"],
        "we_rank_95": eff_rank_95(W_E),
        "wl_rank_95": eff_rank_95(W_L),
        "benford_mad": mad,
        "excess_kurtosis": kurt,
        "extra_we_freqs": extra_we,
        "all_extra_we_are_2k": all_extra_are_2k,
        "weight_norm": float(np.sqrt(sum(
            float(torch.sum(param[b].detach().double() ** 2).item())
            for param in model.parameters()
        ))),
        "freq_stats": stats,
    }


# ---------------------------------------------------------------------------
# Condition Runner (batched parallel seeds on GPU or CPU)
# ---------------------------------------------------------------------------
def run_condition(
    name: str,
    p: int,
    n_runs: int,
    batch_seeds: int,
    loss_type: str,
    activation: str,
    wd: float,
    train_frac: float,
    max_steps: int,
    settle_steps: int,
    eval_every: int,
    warmup_steps: int,
    lr: float,
    d_model: int,
    n_heads: int,
    d_mlp: int,
    base_split_seed: int,
    base_model_seed: int,
    random_labels: bool,
    device: torch.device,
) -> list[dict[str, Any]]:
    t_cond = time.time()
    all_inputs, all_targets = build_universe(p, device)
    total_pairs = p * p
    n_train = int(round(total_pairs * train_frac))
    n_test = total_pairs - n_train

    records: list[dict[str, Any]] = []
    print(f"\n{'='*76}")
    print(f"CONDITION: {name} | p={p} | n_runs={n_runs} (batch={batch_seeds}) | "
          f"loss={loss_type} | act={activation} | wd={wd} | frac={train_frac} | "
          f"max_steps={max_steps} | rand_labels={random_labels} | device={device}")
    print(f"{'='*76}")

    for start in range(0, n_runs, batch_seeds):
        B = min(batch_seeds, n_runs - start)
        split_seeds = [base_split_seed + start + i for i in range(B)]
        model_seeds = [base_model_seed + start + i for i in range(B)]

        # Unique train/test split (and unique random label permutation if random_labels=True) per model!
        train_inputs = torch.empty(B, n_train, 3, dtype=torch.long, device=device)
        train_targets = torch.empty(B, n_train, dtype=torch.long, device=device)
        test_inputs = torch.empty(B, n_test, 3, dtype=torch.long, device=device)
        test_targets = torch.empty(B, n_test, dtype=torch.long, device=device)
        for i, ss in enumerate(split_seeds):
            rng = np.random.default_rng(ss)
            perm = rng.permutation(total_pairs)
            tr_idx = torch.from_numpy(perm[:n_train]).long().to(device)
            te_idx = torch.from_numpy(perm[n_train:]).long().to(device)
            t_vec = all_targets
            if random_labels:
                l_perm = torch.from_numpy(rng.integers(0, p, size=total_pairs)).long().to(device)
                t_vec = l_perm
            train_inputs[i] = all_inputs[tr_idx]
            train_targets[i] = t_vec[tr_idx]
            test_inputs[i] = all_inputs[te_idx]
            test_targets[i] = t_vec[te_idx]

        model = BatchedOneLayerTransformer(
            batch_models=B,
            p=p,
            d_model=d_model,
            n_heads=n_heads,
            d_mlp=d_mlp,
            seq_len=3,
            activation=activation,
            model_seeds=model_seeds,
            device=device,
        )
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            betas=(0.9, 0.98),
            weight_decay=wd,
        )

        # Record initialization Benford / kurtosis
        init_bk = [
            benford_and_kurtosis([
                model.W_E[i, :p].detach().cpu().numpy(),
                model.W_in[i].detach().cpu().numpy(),
                model.W_out[i].detach().cpu().numpy(),
                model.W_U[i].detach().cpu().numpy(),
            ])
            for i in range(B)
        ]
        memo_step = [None] * B
        memo_bk: list[tuple[float, float] | None] = [None] * B
        grok_step: list[int | None] = [None] * B
        final_step: list[int | None] = [None] * B
        final_tr_acc = [0.0] * B
        final_te_acc = [0.0] * B
        final_te_loss = [0.0] * B
        snapshots: list[dict[str, Any] | None] = [None] * B

        t_batch = time.time()
        for step in range(1, max_steps + 1):
            # Linear warmup
            if warmup_steps > 0 and step <= warmup_steps:
                cur_lr = lr * step / warmup_steps
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

            model.train()
            optimizer.zero_grad(set_to_none=True)
            logits_tr = model(train_inputs)
            loss_vec = compute_loss_per_model(logits_tr, train_targets, loss_type)
            loss_vec.sum().backward()
            optimizer.step()

            if step % eval_every == 0 or step == max_steps:
                model.eval()
                with torch.no_grad():
                    tr_preds = logits_tr.argmax(dim=-1)
                    tr_accs = (tr_preds == train_targets).float().mean(dim=1).cpu().tolist()
                    logits_te = model(test_inputs)
                    te_loss_vec = compute_loss_per_model(logits_te, test_targets, loss_type).cpu().tolist()
                    te_accs = (logits_te.argmax(dim=-1) == test_targets).float().mean(dim=1).cpu().tolist()

                for i in range(B):
                    if memo_step[i] is None and tr_accs[i] >= 0.99:
                        memo_step[i] = step
                        memo_bk[i] = benford_and_kurtosis([
                            model.W_E[i, :p].detach().cpu().numpy(),
                            model.W_in[i].detach().cpu().numpy(),
                            model.W_out[i].detach().cpu().numpy(),
                            model.W_U[i].detach().cpu().numpy(),
                        ])
                    if not random_labels and grok_step[i] is None and te_accs[i] >= 0.999:
                        grok_step[i] = step
                    if snapshots[i] is None:
                        should_snap = (
                            (grok_step[i] is not None and step >= grok_step[i] + settle_steps)
                            or step == max_steps
                        )
                        if should_snap:
                            snapshots[i] = extract_model_snapshot(model, i, p)
                            final_step[i] = step
                            final_tr_acc[i] = tr_accs[i]
                            final_te_acc[i] = te_accs[i]
                            final_te_loss[i] = te_loss_vec[i]

                n_done = sum(s is not None for s in snapshots)
                n_grok = sum(g is not None for g in grok_step)
                if step % (eval_every * 5) == 0 or n_done == B or step == max_steps:
                    elapsed = time.time() - t_batch
                    print(
                        f"  batch [{start}:{start+B}] step {step:5d}/{max_steps} | "
                        f"grok={n_grok}/{B} settled={n_done}/{B} | "
                        f"tr={np.mean(tr_accs)*100:5.1f}% te={np.mean(te_accs)*100:5.1f}% | "
                        f"{elapsed:.1f}s ({step/max(elapsed,1e-6):.1f} steps/s)",
                        flush=True,
                    )
                if n_done == B:
                    break

        for i in range(B):
            snap = snapshots[i] if snapshots[i] is not None else extract_model_snapshot(model, i, p)
            rec = {
                "condition": name,
                "p": p,
                "loss_type": loss_type,
                "activation": activation,
                "wd": wd,
                "train_frac": train_frac,
                "random_labels": random_labels,
                "split_seed": split_seeds[i],
                "model_seed": model_seeds[i],
                "memo_step": memo_step[i],
                "grok_step": grok_step[i],
                "final_step": final_step[i] or max_steps,
                "converged": (not random_labels) and (final_te_acc[i] >= 0.99),
                "final_tr_acc": final_tr_acc[i],
                "final_te_acc": final_te_acc[i],
                "final_te_loss": final_te_loss[i],
                "init_benford_mad": init_bk[i][0],
                "init_excess_kurt": init_bk[i][1],
                "memo_benford_mad": memo_bk[i][0] if memo_bk[i] else None,
                "memo_excess_kurt": memo_bk[i][1] if memo_bk[i] else None,
                **snap,
            }
            records.append(rec)

        del model, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()

    conv = [r for r in records if r["converged"]]
    print(f"  -> {name} finished in {time.time()-t_cond:.1f}s | converged={len(conv)}/{len(records)}")
    return records


# ---------------------------------------------------------------------------
# Monte Carlo Statistical Suite (naive uniform + conditional F U 2F nulls)
# ---------------------------------------------------------------------------
def evaluate_condition_stats(records: list[dict[str, Any]], n_mc: int = 10000, seed: int = 2026) -> dict[str, Any]:
    conv = [r for r in records if r["converged"]]
    if not conv:
        return {
            "n_total": len(records),
            "n_converged": 0,
            "benford_mad_init": float(np.mean([r["init_benford_mad"] for r in records])),
            "benford_mad_final": float(np.mean([r["benford_mad"] for r in records])),
            "kurt_init": float(np.mean([r["init_excess_kurt"] for r in records])),
            "kurt_final": float(np.mean([r["excess_kurtosis"] for r in records])),
        }

    rng = np.random.default_rng(seed)
    p = conv[0]["p"]
    half = (p - 1) // 2
    pool = np.arange(1, half + 1)
    cos_mat = np.cos(2.0 * math.pi * np.outer(pool, np.arange(p)) / p)

    # Vectorized single-k triad/double lookup helpers (exact mod p folding)
    fold_lut = np.array([min(x % p, p - (x % p)) for x in range(2 * p)], dtype=np.int32)

    def sample_single_k_pool(k: int, n_pool: int = 4000) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generate n_pool exact i.i.d. draws of (dist_triads, doubles, m3, m4) for fixed (p, k)."""
        if k < 2:
            z = np.zeros(n_pool, dtype=np.float64)
            return z, z, z, np.zeros(n_pool, dtype=np.float64)
        # Generate n_pool random k-subsets via argsort on uniform noise (fully vectorized)
        idx = np.argpartition(rng.random((n_pool, half)), k, axis=1)[:, :k]  # (n_pool, k)
        rf = idx + 1  # frequencies in 1..half

        # Exact S^3 and S^4 moments vectorized in chunks to bound RAM
        m3 = np.empty(n_pool, dtype=np.float64)
        m4 = np.empty(n_pool, dtype=np.float64)
        for s0 in range(0, n_pool, 500):
            s1 = min(s0 + 500, n_pool)
            S = cos_mat[idx[s0:s1]].sum(axis=1)  # (chunk, p)
            m3[s0:s1] = (S ** 3).mean(axis=1)
            m4[s0:s1] = (S ** 4).mean(axis=1)

        # Exact 2k double pairs vectorized
        dbls_f = fold_lut[2 * rf]  # (n_pool, k)
        dbl = np.zeros(n_pool, dtype=np.int32)
        for i in range(k):
            di = dbls_f[:, i : i + 1]
            # compare against all j != i
            matches = (rf == di).sum(axis=1)
            self_match = (rf[:, i] == di[:, 0]).astype(np.int32)
            dbl += matches - self_match

        # Exact distinct triads: unordered {i < j < l} with fold(f_i +/- f_j) == f_l
        dist = np.zeros(n_pool, dtype=np.int32)
        if k >= 3:
            for i in range(k):
                for j in range(i + 1, k):
                    a = rf[:, i]
                    b = rf[:, j]
                    fsum = fold_lut[a + b][:, None]
                    fdiff = np.abs(a - b)[:, None]
                    rest = rf[:, j + 1 :]
                    hit = ((rest == fsum) | (rest == fdiff)).sum(axis=1)
                    dist += hit.astype(np.int32)
        return dist.astype(np.float64), dbl.astype(np.float64), m3, m4

    k_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def mc_uniform(key_name: str) -> dict[str, Any]:
        ks = [r["freq_stats"][key_name]["k"] for r in conv]
        obs_dist = sum(r["freq_stats"][key_name]["dist_triads"] for r in conv)
        obs_dbl = sum(r["freq_stats"][key_name]["doubles"] for r in conv)
        obs_m3 = sum(r["freq_stats"][key_name]["m3"] for r in conv)
        obs_m4 = sum(r["freq_stats"][key_name]["m4"] for r in conv)
        zero_frac = float(np.mean([r["freq_stats"][key_name]["dist_triads"] == 0 for r in conv]))

        null_dist = np.zeros(n_mc)
        null_dbl = np.zeros(n_mc)
        null_m3 = np.zeros(n_mc)
        null_m4 = np.zeros(n_mc)
        for k in set(ks):
            if k not in k_cache:
                k_cache[k] = sample_single_k_pool(k, n_pool=4000)
            pd_, pb_, pm3, pm4 = k_cache[k]
            cnt = ks.count(k)
            draw_idx = rng.integers(0, len(pd_), size=(cnt, n_mc))
            null_dist += pd_[draw_idx].sum(axis=0)
            null_dbl += pb_[draw_idx].sum(axis=0)
            null_m3 += pm3[draw_idx].sum(axis=0)
            null_m4 += pm4[draw_idx].sum(axis=0)

        return {
            "mean_k": float(np.mean(ks)),
            "zero_dist_triad_frac": zero_frac,
            "dist_triads": {
                "obs": int(obs_dist),
                "null_mean": float(null_dist.mean()),
                "null_std": float(null_dist.std()),
                "ratio": float(obs_dist / max(null_dist.mean(), 1e-9)),
                "p_le": float((null_dist <= obs_dist).mean()),
            },
            "doubles": {
                "obs": int(obs_dbl),
                "null_mean": float(null_dbl.mean()),
                "null_std": float(null_dbl.std()),
                "ratio": float(obs_dbl / max(null_dbl.mean(), 1e-9)),
                "p_le": float((null_dbl <= obs_dbl).mean()),
                "p_ge": float((null_dbl >= obs_dbl).mean()),
            },
            "m3": {
                "obs": float(obs_m3),
                "null_mean": float(null_m3.mean()),
                "null_std": float(null_m3.std()),
                "ratio": float(obs_m3 / max(null_m3.mean(), 1e-9)),
                "p_le": float((null_m3 <= obs_m3).mean()),
            },
            "m4": {
                "obs": float(obs_m4),
                "null_mean": float(null_m4.mean()),
                "null_std": float(null_m4.std()),
                "p_le": float((null_m4 <= obs_m4).mean()),
            },
        }

    # Strict conditional null for W_E: cache per unique (k_prim, k_we) pair
    cond_cache: dict[tuple[int, int], np.ndarray] = {}
    pair_counts: dict[tuple[int, int], int] = {}
    for r in conv:
        pair = (max(1, r["freq_stats"]["wl_03"]["k"]), r["freq_stats"]["we_03"]["k"])
        pair_counts[pair] = pair_counts.get(pair, 0) + 1
    for (k_prim, k_we) in pair_counts:
        n_pool = 2500
        arr = np.zeros(n_pool, dtype=np.float64)
        for s in range(n_pool):
            prim = [int(x) for x in rng.choice(pool, size=k_prim, replace=False)]
            dbls = [fold_mod_p(2 * x, p) for x in prim]
            fset = list(prim)
            for d in dbls:
                if len(fset) >= k_we:
                    break
                if d > 0 and d not in fset:
                    fset.append(d)
            while len(fset) < k_we:
                cand = int(rng.choice(pool))
                if cand not in fset:
                    fset.append(cand)
            arr[s] = count_triads_and_doubles(fset, p)[0]
        cond_cache[(k_prim, k_we)] = arr

    obs_we_dist = sum(r["freq_stats"]["we_03"]["dist_triads"] for r in conv)
    null_cond = np.zeros(n_mc)
    for pair, cnt in pair_counts.items():
        arr = cond_cache[pair]
        draw_idx = rng.integers(0, len(arr), size=(cnt, n_mc))
        null_cond += arr[draw_idx].sum(axis=0)

    grok_steps = [r["grok_step"] for r in conv if r["grok_step"] is not None]
    return {
        "n_total": len(records),
        "n_converged": len(conv),
        "median_grok_step": float(np.median(grok_steps)) if grok_steps else None,
        "all_extra_we_are_2k_frac": float(np.mean([r["all_extra_we_are_2k"] for r in conv])),
        "benford_mad_init": float(np.mean([r["init_benford_mad"] for r in conv])),
        "benford_mad_final": float(np.mean([r["benford_mad"] for r in conv])),
        "kurt_init": float(np.mean([r["init_excess_kurt"] for r in conv])),
        "kurt_final": float(np.mean([r["excess_kurtosis"] for r in conv])),
        "wl_03": mc_uniform("wl_03"),
        "wl_top4": mc_uniform("wl_top4"),
        "we_03": mc_uniform("we_03"),
        "we_03_conditional_2k_null": {
            "obs": int(obs_we_dist),
            "null_mean": float(null_cond.mean()),
            "null_std": float(null_cond.std()),
            "ratio": float(obs_we_dist / max(null_cond.mean(), 1e-9)),
            "p_le": float((null_cond <= obs_we_dist).mean()),
        },
    }


def perm_test_diff(a: list[float], b: list[float], n_perm: int = 10000, seed: int = 7) -> dict[str, Any]:
    if not a or not b:
        return {"mean_a": None, "mean_b": None, "p_two_sided": None}
    rng = np.random.default_rng(seed)
    xa, xb = np.array(a, dtype=np.float64), np.array(b, dtype=np.float64)
    obs = float(xa.mean() - xb.mean())
    pooled = np.concatenate([xa, xb])
    na = len(xa)
    cnt = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        if abs(float(pooled[:na].mean() - pooled[na:].mean())) >= abs(obs) - 1e-12:
            cnt += 1
    return {
        "mean_a": float(xa.mean()),
        "mean_b": float(xb.mean()),
        "diff_a_minus_b": obs,
        "p_two_sided": float(cnt / n_perm),
    }


def make_summary_plot(summary: dict[str, Any], out_path: Path) -> None:
    plt.rcParams.update({
        "font.size": 9.8, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 160,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    conds = [c for c in ["ce_gelu_p97", "ce_gelu_p73", "mse_gelu_p97", "ce_quad_p97"] if c in summary["stats"] and summary["stats"][c]["n_converged"] > 0]
    if not conds:
        return

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    labels = [c.replace("_", "\n") for c in conds]
    x = np.arange(len(conds))
    w = 0.34

    # Panel 1: W_L distinct triads (obs vs null)
    ax = axes[0, 0]
    obs = [summary["stats"][c]["wl_03"]["dist_triads"]["obs"] for c in conds]
    nul = [summary["stats"][c]["wl_03"]["dist_triads"]["null_mean"] for c in conds]
    err = [summary["stats"][c]["wl_03"]["dist_triads"]["null_std"] for c in conds]
    ax.bar(x - w / 2, obs, width=w, color="#16a34a", label="Observed (trained)")
    ax.bar(x + w / 2, nul, width=w, yerr=err, capsize=3, color="#94a3b8", label="Random Null (±1σ)")
    for i, c in enumerate(conds):
        pv = summary["stats"][c]["wl_03"]["dist_triads"]["p_le"]
        ax.text(x[i] - w / 2, obs[i] + 0.3, f"{obs[i]}\np={pv:.3g}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Total Distinct Triads (W_L primary)")
    ax.set_title("1. W_L Distinct Triads: Observed vs. Uniform Null")
    ax.legend(fontsize=8.5)

    # Panel 2: W_E distinct triads (obs vs conditional F U 2F null)
    ax = axes[0, 1]
    obs = [summary["stats"][c]["we_03_conditional_2k_null"]["obs"] for c in conds]
    nul = [summary["stats"][c]["we_03_conditional_2k_null"]["null_mean"] for c in conds]
    err = [summary["stats"][c]["we_03_conditional_2k_null"]["null_std"] for c in conds]
    ax.bar(x - w / 2, obs, width=w, color="#2563eb", label="Observed (W_E keys)")
    ax.bar(x + w / 2, nul, width=w, yerr=err, capsize=3, color="#94a3b8", label="Conditional F∪2F Null (±1σ)")
    for i, c in enumerate(conds):
        pv = summary["stats"][c]["we_03_conditional_2k_null"]["p_le"]
        ax.text(x[i] - w / 2, obs[i] + 0.3, f"{obs[i]}\np={pv:.3g}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Total Distinct Triads (W_E keys)")
    ax.set_title("2. W_E Distinct Triads vs. Strict Conditional (F∪2F) Null")
    ax.legend(fontsize=8.5)

    # Panel 3: W_L exact 3rd moment m3 = mean(S^3) ratio (obs / null)
    ax = axes[1, 0]
    ratios = [summary["stats"][c]["wl_03"]["m3"]["ratio"] for c in conds]
    cols = ["#dc2626" if "mse" in c else "#0f766e" for c in conds]
    bars = ax.bar(x, ratios, width=0.52, color=cols, alpha=0.9)
    ax.axhline(1.0, color="black", ls="--", lw=1.2, label="Random Null (1.00×)")
    for b, rv, c in zip(bars, ratios, conds):
        pv = summary["stats"][c]["wl_03"]["m3"]["p_le"]
        ax.text(b.get_x() + b.get_width() / 2, rv + 0.03, f"{rv:.2f}×\n(p={pv:.3g})", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Observed / Null Mean S³ (Triad Skewness)")
    ax.set_title("3. CE vs. MSE Mechanism Check: S³ = 6·n_dist + 3·n_dbl")
    ax.legend(fontsize=8.5)

    # Panel 4: Benford MAD & Excess Kurtosis vs random-label wd=1.0 control
    ax = axes[1, 1]
    bk_conds = conds + (["rand_label_p73"] if "rand_label_p73" in summary["stats"] else [])
    bx = np.arange(len(bk_conds))
    mads = [summary["stats"][c]["benford_mad_final"] for c in bk_conds]
    kurts = [summary["stats"][c]["kurt_final"] for c in bk_conds]
    bcols = ["#dc2626" if "rand" in c else "#7c3aed" for c in bk_conds]
    bars = ax.bar(bx, mads, width=0.52, color=bcols, alpha=0.9, label="Benford MAD (lower = more Benford)")
    for b, mv, kv in zip(bars, mads, kurts):
        ax.text(b.get_x() + b.get_width() / 2, mv + 0.0004, f"MAD={mv:.4f}\nkurt={kv:+.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(bx); ax.set_xticklabels([c.replace("_", "\n") for c in bk_conds], fontsize=8.6)
    ax.set_ylabel("Final Benford First-Digit MAD")
    ax.set_title("4. Benford's Law & Excess Kurtosis vs. Random-Label wd=1.0")
    ax.legend(fontsize=8.2)

    fig.suptitle("Independent-Split Confirmation Suite: Anti-Triad Frequency Exclusion & Benford Control", fontsize=12.6, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU-batched anti-triad confirmation suite")
    parser.add_argument("--mode", choices=["fast", "full"], default="fast",
                        help="fast (~5-12 min on T4): 40+40+40+30+5 seeds; full (~20-35 min): 80+80+60+60+10")
    parser.add_argument("--smoke", action="store_true",
                        help="Tiny 5-second CPU dry-run verifying tensor math, metrics, JSON & plot")
    parser.add_argument("--batch-seeds", type=int, default=0,
                        help="Models trained simultaneously per GPU batch (0 = auto)")
    parser.add_argument("--out-dir", type=str, default="antitriad_out")
    parser.add_argument("--n-mc", type=int, default=10000)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke else "cpu")
    if device.type == "cpu":
        torch.set_flush_denormal(True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running on device={device} | mode={'smoke' if args.smoke else args.mode} | out={out_dir}")

    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} ({props.total_memory / 1e9:.1f} GB VRAM)")

    if args.smoke:
        configs = [
            dict(name="ce_gelu_p97", p=17, n_runs=2, batch=2, loss="ce", act="gelu", wd=1.0, frac=0.6, max_steps=150, settle=20, eval_every=50, warmup=10, rand=False, s_base=1000, m_base=2000),
            dict(name="mse_gelu_p97", p=17, n_runs=2, batch=2, loss="mse", act="gelu", wd=1.0, frac=0.6, max_steps=150, settle=20, eval_every=50, warmup=10, rand=False, s_base=3000, m_base=4000),
            dict(name="ce_quad_p97", p=17, n_runs=2, batch=2, loss="ce", act="quad", wd=1.0, frac=0.6, max_steps=150, settle=20, eval_every=50, warmup=10, rand=False, s_base=5000, m_base=6000),
            dict(name="rand_label_p73", p=17, n_runs=1, batch=1, loss="ce", act="gelu", wd=1.0, frac=0.6, max_steps=100, settle=0, eval_every=50, warmup=10, rand=True, s_base=7000, m_base=8000),
        ]
        n_mc = 200
        d_model, d_mlp = 32, 64
    elif args.mode == "fast":
        b_def = args.batch_seeds or (10 if device.type == "cuda" else 2)
        configs = [
            dict(name="ce_gelu_p97", p=97, n_runs=40, batch=b_def, loss="ce", act="gelu", wd=1.0, frac=0.4, max_steps=15000, settle=500, eval_every=100, warmup=500, rand=False, s_base=10000, m_base=20000),
            dict(name="ce_gelu_p73", p=73, n_runs=40, batch=b_def, loss="ce", act="gelu", wd=1.0, frac=0.4, max_steps=15000, settle=500, eval_every=100, warmup=500, rand=False, s_base=30000, m_base=40000),
            dict(name="mse_gelu_p97", p=97, n_runs=40, batch=b_def, loss="mse", act="gelu", wd=1.0, frac=0.4, max_steps=15000, settle=500, eval_every=100, warmup=500, rand=False, s_base=50000, m_base=60000),
            dict(name="ce_quad_p97", p=97, n_runs=30, batch=b_def, loss="ce", act="quad", wd=1.0, frac=0.4, max_steps=15000, settle=500, eval_every=100, warmup=500, rand=False, s_base=70000, m_base=80000),
            dict(name="rand_label_p73", p=73, n_runs=5, batch=min(5, b_def), loss="ce", act="gelu", wd=1.0, frac=0.4, max_steps=4000, settle=0, eval_every=200, warmup=500, rand=True, s_base=90000, m_base=95000),
        ]
        n_mc = args.n_mc
        d_model, d_mlp = 128, 512
    else:
        b_def = args.batch_seeds or (10 if device.type == "cuda" else 2)
        configs = [
            dict(name="ce_gelu_p97", p=97, n_runs=80, batch=b_def, loss="ce", act="gelu", wd=1.0, frac=0.4, max_steps=20000, settle=500, eval_every=100, warmup=500, rand=False, s_base=10000, m_base=20000),
            dict(name="ce_gelu_p73", p=73, n_runs=80, batch=b_def, loss="ce", act="gelu", wd=1.0, frac=0.4, max_steps=20000, settle=500, eval_every=100, warmup=500, rand=False, s_base=30000, m_base=40000),
            dict(name="mse_gelu_p97", p=97, n_runs=60, batch=b_def, loss="mse", act="gelu", wd=1.0, frac=0.4, max_steps=20000, settle=500, eval_every=100, warmup=500, rand=False, s_base=50000, m_base=60000),
            dict(name="ce_quad_p97", p=97, n_runs=60, batch=b_def, loss="ce", act="quad", wd=1.0, frac=0.4, max_steps=20000, settle=500, eval_every=100, warmup=500, rand=False, s_base=70000, m_base=80000),
            dict(name="rand_label_p73", p=73, n_runs=10, batch=min(10, b_def), loss="ce", act="gelu", wd=1.0, frac=0.4, max_steps=5000, settle=0, eval_every=200, warmup=500, rand=True, s_base=90000, m_base=95000),
        ]
        n_mc = args.n_mc
        d_model, d_mlp = 128, 512

    all_records: dict[str, list[dict[str, Any]]] = {}
    all_stats: dict[str, dict[str, Any]] = {}
    t0 = time.time()

    for cfg in configs:
        recs = run_condition(
            name=cfg["name"],
            p=cfg["p"],
            n_runs=cfg["n_runs"],
            batch_seeds=cfg["batch"],
            loss_type=cfg["loss"],
            activation=cfg["act"],
            wd=cfg["wd"],
            train_frac=cfg["frac"],
            max_steps=cfg["max_steps"],
            settle_steps=cfg["settle"],
            eval_every=cfg["eval_every"],
            warmup_steps=cfg["warmup"],
            lr=1e-3,
            d_model=d_model,
            n_heads=4,
            d_mlp=d_mlp,
            base_split_seed=cfg["s_base"],
            base_model_seed=cfg["m_base"],
            random_labels=cfg["rand"],
            device=device,
        )
        all_records[cfg["name"]] = recs
        st = evaluate_condition_stats(recs, n_mc=n_mc, seed=2026)
        all_stats[cfg["name"]] = st

        # Flush intermediate JSON after every condition (safe against Colab disconnect)
        with open(out_dir / "antitriad_results.json", "w", encoding="utf-8") as f:
            json.dump({"stats": all_stats, "records": all_records}, f, indent=2)

    # Cross-condition permutation tests
    comparisons: dict[str, Any] = {}
    def get_metric(cname: str, path_fn) -> list[float]:
        return [float(path_fn(r)) for r in all_records.get(cname, []) if r["converged"]]

    if "ce_gelu_p97" in all_records and "mse_gelu_p97" in all_records:
        comparisons["ce_vs_mse_wl_dist_triads"] = perm_test_diff(
            get_metric("ce_gelu_p97", lambda r: r["freq_stats"]["wl_03"]["dist_triads"]),
            get_metric("mse_gelu_p97", lambda r: r["freq_stats"]["wl_03"]["dist_triads"]),
        )
        comparisons["ce_vs_mse_wl_m3"] = perm_test_diff(
            get_metric("ce_gelu_p97", lambda r: r["freq_stats"]["wl_03"]["m3"]),
            get_metric("mse_gelu_p97", lambda r: r["freq_stats"]["wl_03"]["m3"]),
        )
    if "ce_gelu_p97" in all_records and "ce_quad_p97" in all_records:
        comparisons["gelu_vs_quad_wl_dist_triads"] = perm_test_diff(
            get_metric("ce_gelu_p97", lambda r: r["freq_stats"]["wl_03"]["dist_triads"]),
            get_metric("ce_quad_p97", lambda r: r["freq_stats"]["wl_03"]["dist_triads"]),
        )

    final_payload = {
        "meta": {
            "mode": "smoke" if args.smoke else args.mode,
            "device": str(device),
            "n_mc": n_mc,
            "elapsed_sec": float(time.time() - t0),
        },
        "stats": all_stats,
        "comparisons": comparisons,
        "records": all_records,
    }
    with open(out_dir / "antitriad_results.json", "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)

    make_summary_plot(final_payload, out_dir / "antitriad_confirmation.png")

    print(f"\n{'='*76}")
    print(f"FINAL SUMMARY (total elapsed: {time.time()-t0:.1f}s)")
    print(f"{'='*76}")
    for cname, st in all_stats.items():
        if st["n_converged"] == 0:
            print(f"  {cname:<16} | conv=0/{st['n_total']} | Benford MAD: {st['benford_mad_init']:.4f}->{st['benford_mad_final']:.4f} | kurt: {st['kurt_init']:+.2f}->{st['kurt_final']:+.2f}")
            continue
        wl = st["wl_03"]
        wec = st["we_03_conditional_2k_null"]
        print(
            f"  {cname:<16} | conv={st['n_converged']:2d}/{st['n_total']:2d} | "
            f"W_L dist={wl['dist_triads']['obs']:2d} vs {wl['dist_triads']['null_mean']:.2f} (p={wl['dist_triads']['p_le']:.4f}) | "
            f"W_L m3={wl['m3']['ratio']:.2f}x (p={wl['m3']['p_le']:.4f}) | "
            f"W_E cond={wec['obs']:2d} vs {wec['null_mean']:.2f} (p={wec['p_le']:.4f}) | "
            f"MAD={st['benford_mad_final']:.4f} kurt={st['kurt_final']:+.2f}"
        )
    if comparisons:
        print("\n  CROSS-CONDITION PERMUTATION TESTS:")
        for k, v in comparisons.items():
            if v["p_two_sided"] is not None:
                print(f"    {k:<32}: {v['mean_a']:.3f} vs {v['mean_b']:.3f} (diff={v['diff_a_minus_b']:+.3f}, p={v['p_two_sided']:.4f})")
    print(f"\nSaved:\n  - {out_dir / 'antitriad_results.json'}\n  - {out_dir / 'antitriad_confirmation.png'}")


if __name__ == "__main__":
    main()
