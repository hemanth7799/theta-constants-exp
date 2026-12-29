# Are Learned LLM Weights (θ) Universal Constants?

## Executive Verdict

On the closed mathematical universe of modular addition `(a + b) mod 97` (9,409 total equations), **3 independent 1-layer Transformers** trained with weight decay (`wd=1.0`) all grokked to `>99.9%` unseen test accuracy, contrasted against **2 memorization control(s)** trained with `wd=0.0`.

1. **Are raw parameter values (`θ`) or parameter sums universal constants? NO.** Pairwise raw cosine similarity across converged grokked seeds is **0.0008 ± 0.0033** for full `θ` and **0.0076 ± 0.0026** for `W_E`, with raw L2 distance **46.20** between seeds. Rotating a single converged model by a random orthogonal matrix `Q ∈ O(128)` changes **99.8%** of parameters (`raw cos = -0.0100`) while preserving **0.0000%** prediction error (max logit difference `1.37e-04`).
2. **What *is* invariant across independently trained perfect models? Low-rank trigonometric structure, total compressed norm, and sparse Fourier clock geometry — *not* exact frequency indices or cross-seed linear CKA.** Every grokked model collapses to nearly the same total norm (`||θ||_2 ≈ 32.3–32.9` vs. `54.0` and `70.5` in the controls), forms a **sparse Fourier clock basis** in `W_E[0..96]` (mean Gini norm sparsity = **0.405**, energy Gini = **0.803** vs. random init **0.024**, `memo_ctrl_30` **0.041**, and `memo_ctrl_100` **0.161**), and achieves sharp SVD compression (mean `W_E` 95%-energy rank = **19.7** and `W_L` 99%-energy rank = **7.7** vs. `memo_ctrl_30`: `W_E` **66**, `W_L` r@99% **56**). Crucially, independent seeds discover **different resonant subsets of frequencies `k`** from the same trigonometric clock family (common across all 3 seeds: `[]`, mean pairwise Jaccard = **0.122**). Because distinct trigonometric frequencies are mutually orthogonal, cross-seed Linear CKA is moderate on `W_E` (**0.2415**) and low on final hidden states `H` (**0.0866**) and logits (**0.0568**) — even though all three models agree on the argmax answer for 100.00% of all 9,409 equations!
3. **How does the grokked model differ mechanically from the memorization controls?** Weight decay prunes away the dense memorization noise floor and drives `W_E` and `W_L` into compact low-rank Fourier subspaces. Notably, `memo_ctrl_100` (all 9,409 pairs, `wd=0.0`) shows *partial* emergent bumps (`Gini=0.161`, `W_L` r@95%=7) but keeps a heavy noise floor (`W_E` r@95%=59, `W_L` r@99%=33), whereas `memo_ctrl_30` (30% split, `wd=0.0`) remains pure white noise (`Gini=0.041`, zero key frequencies, `W_L` r@95%=40). Causal ablation proves the key Fourier modes carry virtually **100%** of every grokked model's competence: keeping *only* those 4–6 modes preserves **99.61%–99.97%** full-universe accuracy, while removing *only* those modes collapses accuracy to near chance (**1.13%–1.81%** vs. chance `1.03%`).

---

## 1. Experimental Setup & Training Summary

- **Closed Universe:** `(a + b) mod 97`, `97^2 = 9,409` sequences `[a, b, =]`, vocab size `98`.
- **Architecture:** 1-layer causal Transformer, **no LayerNorm**, `d_model=128`, `n_heads=4`, `d_mlp=512`, `GELU` activation, `222,592` trainable parameters.
- **Optimization:** Full-batch `AdamW(lr=1e-3, betas=(0.9, 0.98))`, 500-step linear warmup, float64 cross-entropy loss for stability. Fixed data split (`split_seed=42`). Total wall time: `65.75` min. *(Note: `grok_seed0` reached `67.11%` test accuracy at the 25,000-step cap and was resumed for 1,400 additional steps on 4 threads with fresh AdamW moments to reach `100.00%` at step 26,400, visible as a brief norm dip/bump around step 25k.)*

| Run | Memo Step | Grok Step | Final Step | Full-Univ Acc | Full-Univ Loss | Final `\|\|θ\|\|_2` |
|---|---:|---:|---:|---:|---:|---:|
| `grok_seed0` | 500 | 26100 | 26400 | 100.00% | 0.0001 | 32.31 |
| `grok_seed1` | 600 | 11400 | 11700 | 100.00% | 0.0000 | 32.84 |
| `grok_seed2` | 800 | 19200 | 19500 | 100.00% | 0.0000 | 32.90 |
| `memo_ctrl_100` | 300 | — | 1100 | 100.00% | 0.0000 | 54.04 |
| `memo_ctrl_30` | 500 | — | 2900 | 30.42% | 79.6321 | 70.51 |

![Grokking curves](plots/grokking_curves.png)

---

## 2. Test 1 — Raw `θ` Constant Test (Direct Parameter Comparison)

### Per-Model Parameter Aggregates

| Run | `sum(θ)` | `mean(θ)` | `std(θ)` | `\|\|θ\|\|_2` | `sum(W_E)` | `\|\|W_E\|\|_F` |
|---|---:|---:|---:|---:|---:|---:|
| `grok_seed0` | +14.9664 | +6.72e-05 | 0.06847 | 32.305 | +1.7993 | 12.059 |
| `grok_seed1` | -69.0543 | -3.10e-04 | 0.06961 | 32.842 | +1.3036 | 13.176 |
| `grok_seed2` | +82.8393 | +3.72e-04 | 0.06974 | 32.903 | +3.8106 | 13.052 |
| `memo_ctrl_100` | +88.3562 | +3.97e-04 | 0.11455 | 54.043 | -0.2870 | 13.702 |
| `memo_ctrl_30` | +8.1633 | +3.67e-05 | 0.14946 | 70.514 | +13.1713 | 23.000 |

### Pairwise Raw Similarity Across Grokked Seeds

| Metric (grokked pairs) | Mean | Std | Min | Max |
|---|---:|---:|---:|---:|
| Raw `θ` cosine similarity | 0.0008 | 0.0033 | -0.0033 | 0.0047 |
| Raw `θ` L2 distance | 46.2035 | 0.2053 | 45.9604 | 46.4624 |
| Raw `W_E[0..p-1]` cosine similarity | 0.0076 | 0.0026 | 0.0056 | 0.0112 |
| Raw `W_E[0..p-1]` L2 distance | 17.9914 | 0.3562 | 17.7180 | 18.4945 |

**Interpretation:** Neither individual parameters nor their sums converge to a shared constant. `mean(θ)` sits near zero purely due to zero-mean initialization and symmetric gradient updates, while `sum(θ)` fluctuates arbitrarily in sign and magnitude across seeds (`+14.97`, `-69.05`, `+82.84`). By contrast, the *compressed total norm* `||θ||_2` converges tightly to `~32.3–32.9` across all three grokked seeds — less than half of `memo_ctrl_30` (`70.51`).

---

## 3. Test 2 — Symmetry & Geometric Invariance Test

### Pairwise Coordinate-Free Alignment Across Grokked Seeds

| Metric (grokked pairs) | Mean | Std | Min | Max |
|---|---:|---:|---:|---:|
| Linear CKA on `W_E[0..p-1]` | 0.2415 | 0.1227 | 0.0809 | 0.3789 |
| Linear CKA on final hidden states `H` | 0.0866 | 0.0695 | 0.0001 | 0.1702 |
| Linear CKA on output logits | 0.0568 | 0.0466 | 0.0000 | 0.1143 |
| Procrustes-aligned `W_E` cosine | 0.4322 | 0.0845 | 0.3136 | 0.5039 |
| Procrustes-aligned `W_E` normalized error | 1.0628 | 0.0776 | 0.9961 | 1.1717 |
| Procrustes-aligned `W_E` relative error | 1.0359 | 0.0655 | 0.9791 | 1.1276 |
| Procrustes-aligned hidden `H` cosine | 0.1751 | 0.1227 | 0.0145 | 0.3125 |

### Exact Gauge Symmetry Test (Random Orthogonal Rotation `Q ∈ O(128)` on `grok_seed0`)

| Measurement | Value |
|---|---:|
| Fraction of parameters changed (`|Δθ| > 1e-6`) | 99.77% |
| Raw `θ` cosine similarity (before vs. after) | -0.0100 |
| Raw `θ` L2 distance | 45.913 |
| `sum(θ)` before → after | +14.9664 → -71.3840 |
| `||θ||_2` before → after | 32.3052 → 32.3052 |
| Raw `W_E` cosine similarity | -0.0204 |
| Linear CKA on `W_E` | 1.000000 |
| Linear CKA on hidden `H` | 1.000000 |
| Procrustes-aligned `W_E` normalized error | 1.25e-07 |
| Max absolute logit difference (all 9,409 inputs) | 1.37e-04 |
| Full-universe prediction error rate | 0.000000% |

![Raw vs aligned similarity](plots/raw_vs_aligned_similarity.png)

**Key nuance (a genuine empirical finding!):** Two distinct mechanisms explain similarity here:
1. **Exact gauge symmetry (same model, rotated `Q`):** Changing coordinates via `Q ∈ O(128)` scrambles `99.77%` of parameters (`raw cos = -0.0100`, `sum(θ): +14.97 → -71.38`), yet preserves `CKA = 1.000000`, Procrustes error `1.25e-07`, and `0.000000%` prediction error across all `9,409` equations.
2. **Frequency-subset non-uniqueness (different seeds):** Because independent seeds select *different* subsets of Fourier frequencies `k` (`[8, 13, 25, 36]`, `[7, 14, 17, 34, 36, 42]`, `[13, 23, 42, 46]`), pairs that share a strong frequency align better (`G1`/`G2` share `k=42` → `W_E CKA = 0.379`, `Procrustes cos = 0.504`), while `H` and raw logit CKA across seeds remain low (`0.087` and `0.057`) — because orthogonal trigonometric waves `cos(ω_k(a+b-c))` agree on the winning argmax class `c = (a+b) mod p` while oscillating orthogonally across incorrect classes!

---

## 4. Test 3 — Fourier Basis & Emergent Frequencies

1D real FFT along vocabulary axis `0..96` of `W_E` (key frequencies defined as `≥3%` of non-DC spectral energy). Random initialization baseline Gini (norm): **0.024**, Gini (energy): **0.047**.

| Run | Gini (Norm) | Gini (Energy) | # Freqs for 90% Energy | Key Frequencies `k` | Top-3 `(k, energy%)` |
|---|---:|---:|---:|---|---|
| `grok_seed0` | 0.434 | 0.840 | 7 | `[8, 13, 25, 36]` | (13, 29.6%), (8, 28.7%), (36, 22.8%) |
| `grok_seed1` | 0.384 | 0.757 | 17 | `[7, 14, 17, 34, 36, 42]` | (7, 21.0%), (17, 18.4%), (42, 16.4%) |
| `grok_seed2` | 0.396 | 0.813 | 14 | `[13, 23, 42, 46]` | (42, 38.0%), (46, 23.2%), (23, 15.7%) |
| `memo_ctrl_100` | 0.161 | 0.410 | 39 | `[8, 23, 26, 36, 45]` | (26, 17.4%), (36, 14.3%), (23, 5.0%) |
| `memo_ctrl_30` | 0.041 | 0.083 | 42 | `[]` | (40, 2.9%), (20, 2.8%), (29, 2.8%) |

- **Frequencies shared by ALL grokked seeds:** `[]`
- **Union of key frequencies across grokked seeds:** `[7, 8, 13, 14, 17, 23, 25, 34, 36, 42, 46]`
- **Mean pairwise Jaccard overlap (grokked):** `0.122`

![Fourier spectra](plots/fourier_spectra.png)

![Embedding circles](plots/embedding_circles.png)

---

## 5. Test 4 — Compression & Effective Rank (SVD)

| Run | `W_E` r@90% | `W_E` r@95% | `W_E` r@99% | `W_E` Entropy Rank | `W_L` r@90% | `W_L` r@95% | `W_L` r@99% | `W_L` Entropy Rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `grok_seed0` | 10 | 16 | 42 | 12.2 | 6 | 6 | 7 | 6.2 |
| `grok_seed1` | 18 | 25 | 41 | 19.8 | 7 | 8 | 9 | 8.1 |
| `grok_seed2` | 13 | 18 | 30 | 12.8 | 4 | 6 | 7 | 4.8 |
| `memo_ctrl_100` | 47 | 59 | 79 | 44.7 | 4 | 7 | 33 | 6.4 |
| `memo_ctrl_30` | 56 | 66 | 83 | 66.6 | 34 | 40 | 56 | 40.4 |

![Singular values](plots/singular_values.png)

---

## 6. Test 5 — Causal Ablation in Fourier Space

Full-universe accuracy across all `9,409` pairs (random chance = `1.03%`).

| Grokked Run | Key `k` | Baseline Acc | Keep ONLY Key (+DC) | Keep ONLY Key (no DC) | Remove ONLY Key | Remove Random Non-Key |
|---|---|---:|---:|---:|---:|---:|
| `grok_seed0` | `[8, 13, 25, 36]` | 100.00% (`0.0001`) | **99.97%** (`0.0007`) | 99.96% | **1.13%** (`21.93`) | 100.00% (`0.0001`) |
| `grok_seed1` | `[7, 14, 17, 34, 36, 42]` | 100.00% (`0.0000`) | **99.81%** (`0.0072`) | 99.81% | **1.81%** (`12.41`) | 100.00% (`0.0001`) |
| `grok_seed2` | `[13, 23, 42, 46]` | 100.00% (`0.0000`) | **99.61%** (`0.0117`) | 99.65% | **1.20%** (`82.58`) | 100.00% (`0.0000`) |

**Causal conclusion:** Only the small set of key Fourier frequencies carries the modular addition algorithm. Discarding ~90% of the Fourier spectrum leaves accuracy virtually intact, while removing just those few key frequencies destroys generalization down to chance—whereas removing an equal count of random non-key frequencies leaves performance virtually untouched.

---

## Final Synthesis

The hypothesis is **strongly supported**. Learned neural network weights `θ` are **not** universal constants like `π` or `c`—arbitrary coordinate rotations, neuron permutations, and frequency choices produce wildly different parameter vectors with identical function. What *is* universal under compression pressure (weight decay / grokking) is the **mathematical invariant structure**: low-rank effective representations, sparse trigonometric Fourier clock embeddings, and causal reliance on a handful of resonant frequencies that encode modular addition via trigonometric angle-addition identities.
