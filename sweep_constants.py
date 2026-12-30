"""Systematic multi-axis grokking sweep to discover macroscopic constant correlations."""

from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from analyze import fourier_analysis_we, svd_rank_analysis
from dataset import build_modular_addition_dataset
from model import OneLayerTransformer, total_weight_l2_norm
from train import set_deterministic_seed


def run_single(cfg: dict[str, Any]) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    name = cfg["name"]
    p = int(cfg["p"])
    d_model = int(cfg["d_model"])
    d_mlp = int(cfg["d_mlp"])
    n_heads = int(cfg.get("n_heads", 4))
    wd = float(cfg["wd"])
    train_frac = float(cfg["train_frac"])
    seed = int(cfg.get("seed", 0))
    lr_base = float(cfg.get("lr", 3e-3))
    init_scale = float(cfg.get("init_scale", 0.7))
    max_steps = int(cfg.get("max_steps", 5500))
    settle_steps = int(cfg.get("settle_steps", 400))

    set_deterministic_seed(seed)
    data = build_modular_addition_dataset(p=p, train_frac=train_frac, split_seed=42, device="cpu")
    model = OneLayerTransformer(p=p, d_model=d_model, n_heads=n_heads, d_mlp=d_mlp, seq_len=3)
    with torch.no_grad():
        for pt in model.parameters():
            pt.mul_(init_scale)

    n_params = sum(pt.numel() for pt in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr_base, betas=(0.9, 0.98), weight_decay=wd)

    t0 = time.time()
    grok_step: int | None = None
    target_step: int | None = None
    final_te_acc = 0.0
    final_te_loss = float("nan")
    final_tr_acc = 0.0
    grok_norm: float | None = None
    last_step = 0

    for step in range(1, max_steps + 1):
        cur_lr = lr_base * min(1.0, step / 200.0)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(data.train_inputs).double(), data.train_targets)
        loss.backward()
        opt.step()
        last_step = step

        if step % 100 == 0 or step == max_steps:
            model.eval()
            with torch.no_grad():
                tr_a = float((model(data.train_inputs).argmax(-1) == data.train_targets).float().mean().item())
                tl = model(data.test_inputs)
                te_l = float(F.cross_entropy(tl.double(), data.test_targets).item())
                te_a = float((tl.argmax(-1) == data.test_targets).float().mean().item())
            model.train()
            final_tr_acc = tr_a
            final_te_acc = te_a
            final_te_loss = te_l

            if grok_step is None and te_a >= 0.999:
                grok_step = step
                grok_norm = total_weight_l2_norm(model)
            if te_a >= 0.999:
                if target_step is None:
                    target_step = step
                if step - target_step >= settle_steps:
                    break

    model.eval()
    # Extract comprehensive macroscopic constants
    layer_norms = {
        k: float(getattr(model, k).detach().norm().item())
        for k in ["W_E", "W_pos", "W_Q", "W_K", "W_V", "W_O", "W_in", "b_in", "W_out", "b_out", "W_U"]
    }
    chain_keys = ["W_E", "W_V", "W_O", "W_in", "W_out", "W_U"]
    chain_vals = np.array([layer_norms[k] for k in chain_keys], dtype=np.float64)
    L_star = float(chain_vals.mean())
    L_cv = float(chain_vals.std() / L_star) if L_star > 0 else 0.0
    Q_star = float(0.5 * (layer_norms["W_Q"] + layer_norms["W_K"]))
    R_star = total_weight_l2_norm(model)

    we = model.W_E.detach().numpy()[:p]
    wu = model.W_U.detach().numpy().T[:p]
    wl_mat = model.get_effective_logit_matrix().detach().numpy()  # (d_mlp, p)

    fa_we = fourier_analysis_we(we, p, energy_thresh=0.03)
    fa_wl = fourier_analysis_we(wl_mat.T, p, energy_thresh=0.03)
    sv_we = svd_rank_analysis(we)
    sv_wl = svd_rank_analysis(wl_mat)

    # Monosemantic neuron stats
    fft_n = np.abs(np.fft.rfft(wl_mat, axis=1, norm="ortho"))[:, 1:] ** 2
    row_e = fft_n.sum(axis=1)
    active = row_e > (0.05 * np.max(row_e)) if row_e.max() > 0 else np.zeros_like(row_e, dtype=bool)
    dom_purity = (fft_n[active].max(axis=1) / row_e[active]) if active.any() else np.array([0.0])

    # Second-harmonic enrichment ratio across primary W_L frequencies
    freq_norms_we = np.array(fa_we["freq_norms"], dtype=np.float64)
    freq_share_we = (freq_norms_we ** 2) / max(float(np.sum(freq_norms_we ** 2)), 1e-12)
    med_share = float(np.median(freq_share_we))
    h_ratios = []
    for k in fa_wl["key_freqs"]:
        h = (2 * k) % p
        if h > (p - 1) // 2:
            h = p - h
        h_ratios.append(float(freq_share_we[h - 1] / med_share) if med_share > 0 else 0.0)

    # Total L2 norm of all weights per parameter (avg RMS) and log-norm metrics
    elapsed = time.time() - t0
    rec = {
        "name": name,
        "axis": cfg["axis"],
        "p": p,
        "d_model": d_model,
        "d_mlp": d_mlp,
        "n_heads": n_heads,
        "wd": wd,
        "train_frac": train_frac,
        "n_train": int(round(p * p * train_frac)),
        "seed": seed,
        "n_params": n_params,
        "grok_step": grok_step,
        "final_step": last_step,
        "converged": grok_step is not None,
        "final_tr_acc": final_tr_acc,
        "final_te_acc": final_te_acc,
        "final_te_loss": final_te_loss,
        "grok_norm": grok_norm,
        "R_star": R_star,
        "L_star": L_star,
        "L_balance_cv": L_cv,
        "Q_star": Q_star,
        "Q_over_L": Q_star / L_star if L_star > 0 else 0.0,
        "R_per_sqrt_params": R_star / math.sqrt(n_params),
        "R_sq_over_params": (R_star ** 2) / n_params,
        "L_per_sqrt_dmodel": L_star / math.sqrt(d_model),
        "layer_norms": layer_norms,
        "we_gini_norm": fa_we["gini_norm"],
        "we_gini_energy": fa_we["gini_energy"],
        "we_key_freqs": fa_we["key_freqs"],
        "wl_key_freqs": fa_wl["key_freqs"],
        "n_we_key_freqs": len(fa_we["key_freqs"]),
        "n_primary_freqs": len(fa_wl["key_freqs"]),
        "n_primary_over_p": len(fa_wl["key_freqs"]) / p,
        "harmonic_2k_mean_ratio": float(np.mean(h_ratios)) if h_ratios else 0.0,
        "we_rank_95": sv_we["eff_rank_95"],
        "we_rank_99": sv_we["eff_rank_99"],
        "we_entropy_rank": sv_we["entropy_effective_rank"],
        "wl_rank_95": sv_wl["eff_rank_95"],
        "wl_rank_99": sv_wl["eff_rank_99"],
        "wl_entropy_rank": sv_wl["entropy_effective_rank"],
        "wl_rank95_over_2k": sv_wl["eff_rank_95"] / max(1, 2 * len(fa_wl["key_freqs"])),
        "n_active_neurons": int(active.sum()),
        "active_neuron_frac": float(active.mean()),
        "mean_neuron_1freq_purity": float(dom_purity.mean()),
        "elapsed_sec": elapsed,
    }
    print(
        f"[{name}] {'OK' if rec['converged'] else 'CAP'} | p={p} d={d_model} wd={wd} f={train_frac} s={seed} | "
        f"grok={grok_step} te={final_te_acc*100:.2f}% | R*={R_star:.2f} L*={L_star:.2f} Q*={Q_star:.2f} | "
        f"k={len(fa_wl['key_freqs'])} r95(WL)={sv_wl['eff_rank_95']} act={int(active.sum())}/{d_mlp} | {elapsed:.1f}s",
        flush=True,
    )
    return rec


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "sweep_exp"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "sweep_results.json"

    configs: list[dict[str, Any]] = [
        # Shared anchor point (p=73, d=128, wd=1.0, frac=0.4)
        {"name": "p73_d128_wd1_f04_s0", "axis": "anchor", "p": 73, "d_model": 128, "d_mlp": 512, "wd": 1.0, "train_frac": 0.4, "seed": 0},
        {"name": "p73_d128_wd1_f04_s1", "axis": "seed_rep", "p": 73, "d_model": 128, "d_mlp": 512, "wd": 1.0, "train_frac": 0.4, "seed": 1},

        # Axis 1: Prime modulus p
        {"name": "p43_d128_wd1_f04", "axis": "p", "p": 43, "d_model": 128, "d_mlp": 512, "wd": 1.0, "train_frac": 0.4, "seed": 0, "max_steps": 6500},
        {"name": "p59_d128_wd1_f04", "axis": "p", "p": 59, "d_model": 128, "d_mlp": 512, "wd": 1.0, "train_frac": 0.4, "seed": 0, "max_steps": 6000},
        {"name": "p97_d128_wd1_f04", "axis": "p", "p": 97, "d_model": 128, "d_mlp": 512, "wd": 1.0, "train_frac": 0.4, "seed": 0, "max_steps": 6000},
        {"name": "p113_d128_wd1_f04", "axis": "p", "p": 113, "d_model": 128, "d_mlp": 512, "wd": 1.0, "train_frac": 0.4, "seed": 0, "max_steps": 6000},

        # Axis 2: Width d_model (d_mlp = 4*d_model, n_heads = 4)
        {"name": "p73_d64_wd1_f04", "axis": "width", "p": 73, "d_model": 64, "d_mlp": 256, "wd": 1.0, "train_frac": 0.4, "seed": 0, "max_steps": 6500},
        {"name": "p73_d96_wd1_f04", "axis": "width", "p": 73, "d_model": 96, "d_mlp": 384, "wd": 1.0, "train_frac": 0.4, "seed": 0, "max_steps": 6000},
        {"name": "p73_d160_wd1_f04", "axis": "width", "p": 73, "d_model": 160, "d_mlp": 640, "wd": 1.0, "train_frac": 0.4, "seed": 0, "max_steps": 6000},
        {"name": "p73_d192_wd1_f04", "axis": "width", "p": 73, "d_model": 192, "d_mlp": 768, "wd": 1.0, "train_frac": 0.4, "seed": 0, "max_steps": 6000},

        # Axis 3: Weight decay wd
        {"name": "p73_d128_wd025_f04", "axis": "wd", "p": 73, "d_model": 128, "d_mlp": 512, "wd": 0.25, "train_frac": 0.4, "seed": 0, "max_steps": 7500},
        {"name": "p73_d128_wd05_f04", "axis": "wd", "p": 73, "d_model": 128, "d_mlp": 512, "wd": 0.5, "train_frac": 0.4, "seed": 0, "max_steps": 6500},
        {"name": "p73_d128_wd2_f04", "axis": "wd", "p": 73, "d_model": 128, "d_mlp": 512, "wd": 2.0, "train_frac": 0.4, "seed": 0, "max_steps": 5500},
        {"name": "p73_d128_wd4_f04", "axis": "wd", "p": 73, "d_model": 128, "d_mlp": 512, "wd": 4.0, "train_frac": 0.4, "seed": 0, "max_steps": 5500},

        # Axis 4: Train fraction train_frac
        {"name": "p73_d128_wd1_f025", "axis": "frac", "p": 73, "d_model": 128, "d_mlp": 512, "wd": 1.0, "train_frac": 0.25, "seed": 0, "max_steps": 7500},
        {"name": "p73_d128_wd1_f06", "axis": "frac", "p": 73, "d_model": 128, "d_mlp": 512, "wd": 1.0, "train_frac": 0.6, "seed": 0, "max_steps": 5000},
    ]

    existing: dict[str, Any] = {}
    if out_path.exists():
        for rec in json.load(open(out_path)):
            existing[rec["name"]] = rec
    todo = [c for c in configs if c["name"] not in existing]
    print(f"Launching {len(todo)} sweep runs ({len(existing)} already done), parallel=4...", flush=True)

    all_recs = list(existing.values())
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(run_single, c): c["name"] for c in todo}
        for fut in as_completed(futs):
            rec = fut.result()
            all_recs.append(rec)
            # Save incrementally after every completed run
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(all_recs, f, indent=2)

    print(f"SWEEP COMPLETE! {len(all_recs)} total runs saved to {out_path} in {(time.time()-t0)/60:.2f} min", flush=True)


if __name__ == "__main__":
    main()
