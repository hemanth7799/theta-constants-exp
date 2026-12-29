# Are Learned LLM Weights (θ) Universal Constants?

A self-contained PyTorch experiment testing whether independently trained 1-layer Transformers that achieve `100.00%` accuracy on the closed mathematical universe of modular addition `(a + b) mod 97` converge to universal raw weight values — or to coordinate-free, compressed **Fourier/trigonometric geometric invariants**.

> **Full report & quantitative tables:** see [`REPORT.md`](REPORT.md)  
> **Raw metrics & spectra:** see [`results.json`](results.json)

## Key Findings

1. **Raw `θ` values and sums are NOT universal constants.** Across 3 independently initialized grokked seeds (`seed=0, 1, 2`; identical split, architecture, and hyperparameters), pairwise raw `θ` cosine similarity is **`0.0008 ± 0.0033`** and `sum(θ)` varies arbitrarily (`+14.97`, `-69.05`, `+82.84`). Applying a random orthogonal rotation `Q ∈ O(128)` scrambles **`99.77%`** of parameters with **`0.000000%` prediction error**.
2. **Compressed low-rank Fourier structure IS invariant.** Under weight decay (`wd=1.0`), all 3 models collapse to nearly the same total norm (`||θ||_2 ≈ 32.3–32.9` vs. `54.0` / `70.5` in the `wd=0.0` memorization controls), sparse Fourier clock embeddings (norm Gini `0.384–0.434` vs. `0.041` in `memo_ctrl_30`), and low-rank effective logit maps (`W_L` rank @ 95% energy = `6, 8, 6`).
3. **Different seeds pick different resonant frequencies.** Key frequencies: `[8, 13, 25, 36]` (seed 0), `[7, 14, 17, 34, 36, 42]` (seed 1), and `[13, 23, 42, 46]` (seed 2) — zero shared across all three — explaining why cross-seed linear CKA on hidden states (`0.087`) and logits (`0.057`) stays low even while argmax predictions match 100.00%.
4. **Causal ablation confirms the Fourier mechanism.** Keeping *only* the 4–6 key frequencies preserves **`99.61%–99.97%`** full-universe accuracy; removing *only* those key frequencies collapses accuracy to near chance (**`1.13%–1.81%`** vs. `1.03%`). Removing an equal number of random non-key frequencies leaves accuracy at **`100.00%`**.

## Figures

| Grokking Curves | Raw vs. Coordinate-Free Similarity |
| :---: | :---: |
| ![Grokking curves](plots/grokking_curves.png) | ![Raw vs aligned similarity](plots/raw_vs_aligned_similarity.png) |

| Fourier Spectra | Emergent Clock Geometry |
| :---: | :---: |
| ![Fourier spectra](plots/fourier_spectra.png) | ![Embedding circles](plots/embedding_circles.png) |

![Singular values](plots/singular_values.png)

## Repository Layout

- `dataset.py` — Full closed universe of all `p^2 = 9,409` pairs `[a, b, =] -> (a + b) mod p`
- `model.py` — Minimal 1-layer causal Transformer (`d_model=128`, `n_heads=4`, `d_mlp=512`, `GELU`, no LayerNorm) + orthogonal gauge rotation helper
- `train.py` — Deterministic full-batch `AdamW` training with `float64` cross-entropy loss, `torch.set_flush_denormal(True)`, checkpointing, and live logging
- `analyze.py` — Runs all 5 invariance, symmetry, Fourier, SVD rank, and causal ablation tests + generates all figures
- `run_all.py` — End-to-end orchestrator + `REPORT.md` generator
- `checkpoints/` — Saved `init.pt`, `memo.pt`, `final.pt`, and `metrics.json` for all 5 runs (`grok_seed0..2`, `memo_ctrl_30`, `memo_ctrl_100`)
- `plots/` — Publication-ready Matplotlib figures
- `REPORT.md` / `results.json` — Complete analysis and serialized outputs

## Quickstart

Reproduce all analyses and figures immediately from the included checkpoints:

```bash
pip install torch numpy scipy matplotlib
python3 run_all.py --skip-train
```

Or retrain from scratch:

```bash
python3 run_all.py --grok-seeds 0 1 2 --p 97 --max-steps 25000 --eval-every 100
```
