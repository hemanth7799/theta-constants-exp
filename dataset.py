"""Closed mathematical universe dataset for modular addition: (a + b) mod p."""

from __future__ import annotations

from dataclasses import dataclass
import torch


@dataclass
class ModularAdditionData:
    """Container for the full closed universe and a train/test split."""

    p: int
    eq_token: int
    vocab_size: int
    all_inputs: torch.Tensor   # (p^2, 3) long tensor: [a, b, =]
    all_targets: torch.Tensor  # (p^2,) long tensor: (a + b) mod p
    train_indices: torch.Tensor
    test_indices: torch.Tensor
    train_inputs: torch.Tensor
    train_targets: torch.Tensor
    test_inputs: torch.Tensor
    test_targets: torch.Tensor
    train_frac: float
    split_seed: int


def build_modular_addition_dataset(
    p: int = 97,
    train_frac: float = 0.3,
    split_seed: int = 42,
    device: torch.device | str = "cpu",
) -> ModularAdditionData:
    """Build all p^2 modular addition examples and split deterministically.

    Each input sequence is formatted as [a, b, =] where token p represents '='.
    Total vocabulary size is p + 1. Target is (a + b) mod p in {0, ..., p - 1}.
    """
    if p < 3:
        raise ValueError(f"Expected p >= 3, got {p}")
    if not (0.0 < train_frac <= 1.0):
        raise ValueError(f"Expected 0 < train_frac <= 1, got {train_frac}")

    eq_token = p
    vocab_size = p + 1

    grid = torch.arange(p, dtype=torch.long)
    a = grid.repeat_interleave(p)
    b = grid.repeat(p)
    eq = torch.full_like(a, eq_token)

    all_inputs = torch.stack([a, b, eq], dim=1)
    all_targets = (a + b) % p

    total = p * p
    generator = torch.Generator().manual_seed(split_seed)
    perm = torch.randperm(total, generator=generator)

    if train_frac >= 1.0:
        train_indices = perm
        test_indices = torch.empty(0, dtype=torch.long)
    else:
        n_train = int(round(total * train_frac))
        n_train = max(1, min(total - 1, n_train))
        train_indices = perm[:n_train]
        test_indices = perm[n_train:]

    all_inputs = all_inputs.to(device)
    all_targets = all_targets.to(device)
    train_indices = train_indices.to(device)
    test_indices = test_indices.to(device)

    return ModularAdditionData(
        p=p,
        eq_token=eq_token,
        vocab_size=vocab_size,
        all_inputs=all_inputs,
        all_targets=all_targets,
        train_indices=train_indices,
        test_indices=test_indices,
        train_inputs=all_inputs[train_indices],
        train_targets=all_targets[train_indices],
        test_inputs=all_inputs[test_indices],
        test_targets=all_targets[test_indices],
        train_frac=train_frac,
        split_seed=split_seed,
    )
