"""Minimal 1-layer decoder-only Transformer without LayerNorm."""

from __future__ import annotations

import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class OneLayerTransformer(nn.Module):
    """Minimal 1-layer causal Transformer using explicit parameter matrices.

    Follows the standard grokking setup:
      - Learned token embedding W_E: (vocab_size, d_model)
      - Learned positional embedding W_pos: (seq_len, d_model)
      - No LayerNorm anywhere
      - 1 causal multi-head self-attention layer (W_Q, W_K, W_V, W_O)
      - 1 MLP layer with GELU activation (W_in, b_in, W_out, b_out)
      - Unembedding matrix W_U: (d_model, p), predicting logits at the '=' token
    """

    def __init__(
        self,
        p: int = 97,
        d_model: int = 128,
        n_heads: int = 4,
        d_mlp: int = 512,
        seq_len: int = 3,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")

        self.p = p
        self.vocab_size = p + 1
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_mlp = d_mlp
        self.seq_len = seq_len

        # Residual-stream embeddings
        self.W_E = nn.Parameter(torch.randn(self.vocab_size, d_model) / math.sqrt(d_model))
        self.W_pos = nn.Parameter(torch.randn(seq_len, d_model) / math.sqrt(d_model))

        # Causal multi-head attention (explicit row-vector convention: x @ W)
        self.W_Q = nn.Parameter(torch.randn(n_heads, d_model, self.d_head) / math.sqrt(d_model))
        self.W_K = nn.Parameter(torch.randn(n_heads, d_model, self.d_head) / math.sqrt(d_model))
        self.W_V = nn.Parameter(torch.randn(n_heads, d_model, self.d_head) / math.sqrt(d_model))
        self.W_O = nn.Parameter(torch.randn(n_heads, self.d_head, d_model) / math.sqrt(self.d_head * n_heads))

        # MLP (no LayerNorm, GELU activation)
        self.W_in = nn.Parameter(torch.randn(d_model, d_mlp) / math.sqrt(d_model))
        self.b_in = nn.Parameter(torch.zeros(d_mlp))
        self.W_out = nn.Parameter(torch.randn(d_mlp, d_model) / math.sqrt(d_mlp))
        self.b_out = nn.Parameter(torch.zeros(d_model))

        # Unembedding over output classes 0..p-1
        self.W_U = nn.Parameter(torch.randn(d_model, p) / math.sqrt(d_model))

        # Precompute causal attention mask for seq_len=3
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def forward(
        self,
        tokens: torch.Tensor,
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run forward pass and return logits at the final ('=') position.

        Args:
            tokens: Long tensor of shape (batch, seq_len).
            return_hidden: If True, also return final residual stream state at '='.

        Returns:
            logits of shape (batch, p), or (logits, h_final) if return_hidden=True.
        """
        bsz, slen = tokens.shape
        if slen != self.seq_len:
            raise ValueError(f"Expected seq_len={self.seq_len}, got {slen}")

        # Embedding + positional encoding -> (batch, seq_len, d_model)
        x = self.W_E[tokens] + self.W_pos.unsqueeze(0)

        # Causal multi-head self-attention via dense matmul (mathematically identical to einsum)
        wq = self.W_Q.permute(1, 0, 2).reshape(self.d_model, self.d_model)
        wk = self.W_K.permute(1, 0, 2).reshape(self.d_model, self.d_model)
        wv = self.W_V.permute(1, 0, 2).reshape(self.d_model, self.d_model)
        wo = self.W_O.reshape(self.d_model, self.d_model)

        # Since we only read logits at the '=' position (last token), only q at '=' receives gradients
        x_eq = x[:, -1:, :]  # (batch, 1, d_model)
        q_eq = (x_eq @ wq).view(bsz, 1, self.n_heads, self.d_head).transpose(1, 2)
        k = (x @ wk).view(bsz, slen, self.n_heads, self.d_head).transpose(1, 2)
        v = (x @ wv).view(bsz, slen, self.n_heads, self.d_head).transpose(1, 2)

        scores = (q_eq @ k.transpose(-2, -1)) * (self.d_head ** -0.5)
        attn = F.softmax(scores, dim=-1)

        z_eq = (attn @ v).transpose(1, 2).reshape(bsz, self.d_model)
        h_eq = x[:, -1, :] + z_eq @ wo

        # MLP block with GELU activation (no LayerNorm) at '=' position
        mlp_hidden = F.gelu(h_eq @ self.W_in + self.b_in)
        mlp_out = mlp_hidden @ self.W_out + self.b_out
        h_final = h_eq + mlp_out

        # Predict at the '=' position (last token)
        logits = h_final @ self.W_U

        if return_hidden:
            return logits, h_final
        return logits

    def get_effective_logit_matrix(self) -> torch.Tensor:
        """Return effective neuron-logit matrix W_L = W_out @ W_U of shape (d_mlp, p)."""
        return self.W_out @ self.W_U


def flatten_parameters(model: nn.Module) -> torch.Tensor:
    """Flatten all trainable parameters into a single 1D detached CPU float64 vector."""
    return torch.cat([param.detach().reshape(-1).to(torch.float64).cpu() for param in model.parameters()])


def total_weight_l2_norm(model: nn.Module) -> float:
    """Compute exact L2 norm ||theta||_2 across all model parameters."""
    sq_sum = torch.zeros((), dtype=torch.float64)
    for param in model.parameters():
        p_det = param.detach().to(torch.float64)
        sq_sum += torch.sum(p_det * p_det).cpu()
    return float(torch.sqrt(sq_sum).item())


def rotate_model_orthogonal(model: OneLayerTransformer, Q: torch.Tensor) -> OneLayerTransformer:
    """Apply an exact orthogonal residual-stream symmetry transformation Q.

    Under x' = x @ Q with Q @ Q.T = I, every matrix in the residual stream changes
    coordinates while all attention scores, MLP activations, and output logits remain
    mathematically identical.
    """
    rotated = copy.deepcopy(model)
    Q = Q.to(dtype=model.W_E.dtype, device=model.W_E.device)
    Q_T = Q.T

    with torch.no_grad():
        rotated.W_E.copy_(model.W_E @ Q)
        rotated.W_pos.copy_(model.W_pos @ Q)
        rotated.W_Q.copy_(torch.einsum("de,hek->hdk", Q_T, model.W_Q))
        rotated.W_K.copy_(torch.einsum("de,hek->hdk", Q_T, model.W_K))
        rotated.W_V.copy_(torch.einsum("de,hek->hdk", Q_T, model.W_V))
        rotated.W_O.copy_(torch.einsum("hkd,de->hke", model.W_O, Q))
        rotated.W_in.copy_(Q_T @ model.W_in)
        rotated.b_in.copy_(model.b_in)
        rotated.W_out.copy_(model.W_out @ Q)
        rotated.b_out.copy_(model.b_out @ Q)
        rotated.W_U.copy_(Q_T @ model.W_U)

    return rotated
