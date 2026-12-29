"""Training runner with deterministic seeding, checkpointing, and logging."""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from dataset import ModularAdditionData, build_modular_addition_dataset
from model import OneLayerTransformer, total_weight_l2_norm


@dataclass
class TrainConfig:
    run_name: str
    seed: int
    p: int = 97
    d_model: int = 128
    n_heads: int = 4
    d_mlp: int = 512
    train_frac: float = 0.3
    split_seed: int = 42
    lr: float = 1e-3
    betas: tuple[float, float] = (0.9, 0.98)
    weight_decay: float = 1.0
    warmup_steps: int = 500
    max_steps: int = 25000
    eval_every: int = 100
    target_test_acc: float = 0.999
    target_train_acc: float | None = None
    min_steps_after_target: int = 0
    stop_on_train_only: bool = False
    memo_acc_threshold: float = 0.99
    out_dir: str = "checkpoints"


def set_deterministic_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_loss_and_acc(
    model: OneLayerTransformer,
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """Compute cross-entropy loss (in float64 for numerical stability) and accuracy."""
    logits = model(inputs)
    # Using float64 inside log_softmax avoids float32 grokking slingshot instability
    loss = F.cross_entropy(logits.to(torch.float64), targets)
    with torch.no_grad():
        preds = logits.argmax(dim=-1)
        acc = float((preds == targets).float().mean().item())
    return loss, acc


def _save_checkpoint(
    path: Path,
    model: OneLayerTransformer,
    config: TrainConfig,
    step: int,
    metrics: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "config": asdict(config),
            "step": step,
            "metrics": metrics,
        },
        path,
    )


def _get_lr(step: int, base_lr: float, warmup_steps: int) -> float:
    """Linear warmup over steps [0, warmup_steps)."""
    if warmup_steps <= 0:
        return base_lr
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    return base_lr


def train_run(config: TrainConfig, device: torch.device | str = "cpu") -> dict[str, Any]:
    """Execute one full-batch training run with init, memo-onset, and final checkpoints."""
    device = torch.device(device)
    if device.type == "cpu":
        # Prevent severe x86 microcode slowdowns from subnormal floats in high-logit softmax
        torch.set_flush_denormal(True)
    run_dir = Path(config.out_dir) / config.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Set seed before model construction
    set_deterministic_seed(config.seed)

    data: ModularAdditionData = build_modular_addition_dataset(
        p=config.p,
        train_frac=config.train_frac,
        split_seed=config.split_seed,
        device=device,
    )
    has_test = data.test_inputs.shape[0] > 0

    model = OneLayerTransformer(
        p=config.p,
        d_model=config.d_model,
        n_heads=config.n_heads,
        d_mlp=config.d_mlp,
        seq_len=3,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        betas=config.betas,
        weight_decay=config.weight_decay,
    )

    history: dict[str, list[Any]] = {
        "step": [],
        "train_loss": [],
        "test_loss": [],
        "train_acc": [],
        "test_acc": [],
        "weight_norm": [],
        "elapsed_sec": [],
        "lr": [],
    }

    memo_saved = False
    memo_step: int | None = None
    grok_step: int | None = None
    target_reached_step: int | None = None
    start_time = time.time()

    def evaluate(step: int, current_lr: float) -> dict[str, Any]:
        model.eval()
        with torch.no_grad():
            tr_loss_t, tr_acc = compute_loss_and_acc(model, data.train_inputs, data.train_targets)
            tr_loss = float(tr_loss_t.item())
            if has_test:
                te_loss_t, te_acc = compute_loss_and_acc(model, data.test_inputs, data.test_targets)
                te_loss = float(te_loss_t.item())
            else:
                te_loss = float("nan")
                te_acc = float("nan")
            wnorm = total_weight_l2_norm(model)
        elapsed = time.time() - start_time

        history["step"].append(step)
        history["train_loss"].append(tr_loss)
        history["test_loss"].append(te_loss)
        history["train_acc"].append(tr_acc)
        history["test_acc"].append(te_acc)
        history["weight_norm"].append(wnorm)
        history["elapsed_sec"].append(elapsed)
        history["lr"].append(current_lr)
        model.train()
        return {
            "step": step,
            "train_loss": tr_loss,
            "test_loss": te_loss,
            "train_acc": tr_acc,
            "test_acc": te_acc,
            "weight_norm": wnorm,
            "elapsed_sec": elapsed,
        }

    # Initial evaluation and checkpoint
    log_file = run_dir / "train.log"

    def log(msg: str) -> None:
        with open(log_file, "a", encoding="utf-8") as lf:
            lf.write(msg + "\n")
        try:
            print(msg, flush=True)
        except BrokenPipeError:
            pass

    init_metrics = evaluate(0, _get_lr(0, config.lr, config.warmup_steps))
    _save_checkpoint(run_dir / "init.pt", model, config, 0, init_metrics)

    log(
        f"[{config.run_name}] start | seed={config.seed} wd={config.weight_decay} "
        f"train_frac={config.train_frac} n_train={len(data.train_inputs)} n_test={len(data.test_inputs)}"
    )

    last_step = 0
    final_metrics = init_metrics

    for step in range(1, config.max_steps + 1):
        current_lr = _get_lr(step - 1, config.lr, config.warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = current_lr

        optimizer.zero_grad(set_to_none=True)
        loss, _ = compute_loss_and_acc(model, data.train_inputs, data.train_targets)
        loss.backward()
        optimizer.step()
        last_step = step

        should_eval = (step % config.eval_every == 0) or (step == config.max_steps)
        if should_eval:
            m = evaluate(step, current_lr)
            final_metrics = m

            if (not memo_saved) and (m["train_acc"] >= config.memo_acc_threshold):
                memo_saved = True
                memo_step = step
                _save_checkpoint(run_dir / "memo.pt", model, config, step, m)

            if has_test and grok_step is None and m["test_acc"] >= config.target_test_acc:
                grok_step = step

            if step % (config.eval_every * 5) == 0 or step == config.max_steps or (
                has_test and grok_step == step
            ):
                te_str = f"{m['test_acc']*100:6.2f}%" if has_test else "   n/a"
                tel_str = f"{m['test_loss']:.4f}" if has_test else "   n/a"
                log(
                    f"[{config.run_name}] step {step:5d} | "
                    f"tr_loss={m['train_loss']:.4f} tr_acc={m['train_acc']*100:6.2f}% | "
                    f"te_loss={tel_str} te_acc={te_str} | "
                    f"||θ||={m['weight_norm']:.2f} | t={m['elapsed_sec']:.1f}s"
                )
                with open(run_dir / "progress.json", "w", encoding="utf-8") as pf:
                    json.dump(
                        {
                            "step": step,
                            "memo_step": memo_step,
                            "grok_step": grok_step,
                            "metrics": m,
                        },
                        pf,
                    )

            if config.stop_on_train_only:
                if (
                    config.target_train_acc is not None
                    and m["train_acc"] >= config.target_train_acc
                    and m["train_loss"] < 1e-4
                ):
                    if target_reached_step is None:
                        target_reached_step = step
                    if step - target_reached_step >= config.min_steps_after_target:
                        break
            else:
                if has_test and m["test_acc"] >= config.target_test_acc:
                    if target_reached_step is None:
                        target_reached_step = step
                    if step - target_reached_step >= config.min_steps_after_target:
                        break

    if not memo_saved:
        _save_checkpoint(run_dir / "memo.pt", model, config, last_step, final_metrics)
        memo_step = last_step

    _save_checkpoint(run_dir / "final.pt", model, config, last_step, final_metrics)

    summary = {
        "config": asdict(config),
        "final_step": last_step,
        "memo_step": memo_step,
        "grok_step": grok_step,
        "final_metrics": final_metrics,
        "history": history,
    }
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    log(
        f"[{config.run_name}] DONE at step {last_step} | memo={memo_step} grok={grok_step} | "
        f"tr_acc={final_metrics['train_acc']*100:.2f}% "
        f"te_acc={(final_metrics['test_acc']*100 if has_test else float('nan')):.2f}% | "
        f"elapsed={final_metrics['elapsed_sec']:.1f}s"
    )
    return summary
