# Are Learned LLM Weights (θ) Universal Constants?

> **TL;DR for everyone:** No — the literal numbers inside a neural network (`θ`) are **not** universal constants like $\pi \approx 3.14159$. Two models trained on the exact same math problems end up with completely different numbers. **What *is* universal** (under compression pressure) is the **hidden geometric algorithm** they discover: a tiny, sparse set of circular "clock waves" (Fourier frequencies) that carry nearly **100%** of the model's intelligence.

This repository is a complete, self-contained PyTorch experiment (code, trained checkpoints, metrics, and 10 explanatory plots) written so anyone — even a beginner to machine learning — can follow every idea from scratch.

![Big-picture scorecard: what is arbitrary vs. universally invariant](plots/summary_scorecard.png)

---

## Table of Contents

1. [The Big Question (No Math Required)](#1-the-big-question-no-math-required)
2. [Our Toy Universe: Clock Math mod 97](#2-our-toy-universe-clock-math-mod-97)
3. [What We Built & How We Trained It](#3-what-we-built--how-we-trained-it)
4. [Watching Grokking Happen Live](#4-watching-grokking-happen-live)
5. [The 5 Tests Explained (With Real Results)](#5-the-5-tests-explained-with-real-results)
   - [Test 1 — Are the raw weight numbers or sums identical?](#test-1--are-the-raw-weight-numbers-or-sums-identical)
   - [Test 2 — If we rotate the coordinates, is it the same brain?](#test-2--if-we-rotate-the-coordinates-is-it-the-same-brain)
   - [Test 3 — Did they all discover circular "clock waves" (Fourier basis)?](#test-3--did-they-all-discover-circular-clock-waves-fourier-basis)
   - [Test 4 — How compressed is the learned knowledge (SVD rank)?](#test-4--how-compressed-is-the-learned-knowledge-svd-rank)
   - [Test 5 — Proof by surgery: Are those waves *actually* doing the math?](#test-5--proof-by-surgery-are-those-waves-actually-doing-the-math)
6. [Two Surprising Nuances We Found](#6-two-surprising-nuances-we-found)
7. [Beginner's Mini-Glossary](#7-beginners-mini-glossary)
8. [Files & How to Run It Yourself](#8-files--how-to-run-it-yourself)

---

## 1. The Big Question (No Math Required)

Every AI model (like GPT, Claude, or Gemini) is really just a giant collection of numbers called **weights**, written together as **`θ`** ("theta"). When you train an AI, it adjusts those numbers until it gets answers right.

This leads to a fascinating thought experiment:

> *Suppose we train several independent AI models on the **exact same complete universe of facts** until every single one scores **100%** accuracy. Do they all discover the **same numbers** inside `θ` (like scientists independently measuring $\pi = 3.14159$ or the speed of light)? Or do they just discover the **same underlying pattern**, written down in completely different coordinates?*

Think of it like **giving directions in a city**:
- One person uses **North / East** coordinates.
- Another tilts their map by **37 degrees** and gives totally different `(x, y)` numbers.
- The **numbers** are completely different — yet both maps describe the **exact same city** and guide you to the exact same destination.

Our experiment tests whether neural network weights behave like **fixed physical constants** or like **arbitrary map coordinates** built around an **invariant geometric law**.

---

## 2. Our Toy Universe: Clock Math mod 97

Real language (English, coding, history) is messy and open-ended. To run a clean scientific test, we need a **completely closed mathematical universe** where we can enumerate *every possible question that exists*.

We use **modular addition** with prime modulus **`p = 97`**:

$$(a + b) \bmod 97$$

If you've ever read a 12-hour clock, you already know modular addition:
- On a 12-hour clock, `10 o'clock + 5 hours = 3 o'clock` because `15 mod 12 = 3`.
- On our **97-hour clock**, `91 + 58 = 149`, and wrapping past `97` lands on **`52`**!

Because `a` and `b` each range from `0` to `96`, the **entire universe** contains exactly $97 \times 97 = \mathbf{9{,}409}$ equations. Each question is fed to our model as a tiny 3-token sentence:

```text
Input:  [91, 58, =]     -->     Target answer: 52
```

(The vocabulary has `98` tokens total: the numbers `0..96` plus the special `=` symbol.)

![How a grokked Transformer solves modular addition using clock math](plots/concept_clock_addition.png)

*How to read the figure above:*
1. **Left:** Clock-math wrap-around for a real **unseen test pair** (`91 + 58 = 149 ≡ 52 mod 97`).
2. **Middle:** The actual circle that `grok_seed0` learned inside its embedding table (projected onto its strongest wave, `k = 13`), with `91`, `58`, and `52` highlighted.
3. **Right:** Real predictions on that unseen question — the **memorizing** control (`memo_ctrl_30`) confidently hallucinates **`12` (wrong!)**, while the **grokked** model (`grok_seed0`) puts **`100.0%` probability on `52` ✓**.

---

## 3. What We Built & How We Trained It

### The Model (`model.py`)
A minimal, crystal-clear **1-layer Transformer** (intentionally kept small and free of extra tricks like LayerNorm so its internal geometry stays easy to inspect):

- **Token Embeddings (`W_E`):** turns each token (`0..96`, `=`) into a list of `128` numbers (`d_model = 128`).
- **Positional Embeddings (`W_pos`):** tells the model which slot is position 1 (`a`), position 2 (`b`), or position 3 (`=`).
- **1 Self-Attention Layer:** `4` attention heads combine information from `a` and `b` at the `=` position.
- **1 MLP Layer:** `512` hidden neurons with `GELU` activation (the "calculator" that mixes `a` and `b` using smooth nonlinear curves).
- **Unembedding (`W_U`):** scores all `97` possible answers (`0..96`) and picks the highest score.
- **Total parameters in `θ`:** **`222,592` numbers**.

### The 5 Runs — What Is the Same vs. What Is Different?
A common question is: *"What does a different **seed** actually change?"*

- All three grokked models see the **100% identical training inputs** (the exact same `2,823` pairs = `30%` of the universe) and are tested on the **100% identical held-out test set** (`6,586` unseen pairs = `70%` of the universe, fixed with `split_seed = 42`).
- The **only** difference between `grok_seed0`, `grok_seed1`, and `grok_seed2` is the **random starting guess `θ₀`** (`model_seed = 0, 1, 2`) before training begins.

To separate **true rule discovery** from **dumb memorization**, we also trained **2 control models** with **`weight_decay = 0.0`** (meaning *no* penalty for keeping huge, messy weights):

| Run Name | Model Seed | Training Data | Weight Decay (`wd`) | Role in Experiment | Final Full-Universe Acc |
|---|---:|---|---:|---|---:|
| **`grok_seed0`** | `0` | 30% (`2,823` pairs) | **`1.0`** | Law-discovery run #1 | **100.00%** *(step 26,400)* |
| **`grok_seed1`** | `1` | 30% (`2,823` pairs) | **`1.0`** | Law-discovery run #2 | **100.00%** *(step 11,700)* |
| **`grok_seed2`** | `2` | 30% (`2,823` pairs) | **`1.0`** | Law-discovery run #3 | **100.00%** *(step 19,500)* |
| **`memo_ctrl_30`** | `99` | 30% (`2,823` pairs) | **`0.0`** | Memorization control (same split) | `30.42%` *(100% train / ~0.6% test)* |
| **`memo_ctrl_100`** | `100` | 100% (`9,409` pairs) | **`0.0`** | Memorization control (whole table) | `100.00%` *(memorized all pairs)* |

*(Optimizer: full-batch `AdamW(lr=1e-3, betas=(0.9, 0.98))`, 500-step linear warmup, `float64` cross-entropy loss for stability, and `torch.set_flush_denormal(True)` to avoid CPU subnormal slowdowns. Note: `grok_seed0` hit `67.11%` at the 25,000-step cap and was resumed for 1,400 steps on 4 threads with fresh AdamW moments to reach `100.00%` at step `26,400`, visible as a small bump in its weight-norm curve around step 25k.)*

> **Note on compute:** On a 4-vCPU CPU-only machine, we kept `p = 97` (since smaller primes often fail to grok reliably) and ran 3 grokked seeds + 2 memorization controls.

---

## 4. Watching Grokking Happen Live

**Grokking** is one of the coolest phenomena in deep learning:
1. **First (steps 300–800):** The model **memorizes** all `2,823` training pairs → **100% train accuracy**, **<1% unseen test accuracy** (worse than random guessing at `1/97 ≈ 1.03%`!). It acts like a student cramming flashcards with zero understanding.
2. **Long plateau:** Train accuracy stays stuck at `100%` while test accuracy stays near `0–2%`. It *looks* like nothing is happening — **but look at the weight-norm curve on the right**: **weight decay (`wd = 1.0`) is quietly shrinking `||θ||_2`**, punishing bloated memorization.
3. **Sudden "Aha!" cliff:** Suddenly, unseen test accuracy rockets from ~`10%` straight to **`100.00%`**! (`seed 1` at step `11,400`, `seed 2` at step `19,200`, `seed 0` at step `26,100` — each taking only ~`1,200–1,900` steps once it breaks out!)

Meanwhile, `memo_ctrl_30` (`wd = 0.0`, red curve) has no compression pressure — its weight norm shoots up to **`70.51`** and its test accuracy never leaves random noise.

![Grokking curves: accuracy, loss, and weight norm over optimization steps](plots/grokking_curves.png)

And here is what **the inside of `grok_seed1`'s embedding matrix looks like** at those exact three moments — side by side with the no-weight-decay control:

![Watching the Fourier law emerge from init to memorization to grokking](plots/grokking_evolution_fourier.png)

Look at that transformation:
- **Step 0 (random init):** tiny flat noise (`Gini = 0.023`).
- **Step 600 (memorization):** *taller* messy noise (`Gini = 0.051`) — `100%` train, `<1%` test!
- **Step 11,700 (grokked!):** **6 razor-sharp green spikes**, with the noise floor crushed down (`Gini = 0.384`) — `100%` train, **`100%` unseen test**!
- **Control (`wd = 0.0`):** stays a thick wall of flat red noise (`Gini = 0.041`).

---

## 5. The 5 Tests Explained (With Real Results)

Once all 5 models finished training, [`analyze.py`](analyze.py) ran **5 distinct tests** to separate arbitrary coordinates from genuine mathematical invariants.

---

### Test 1 — Are the raw weight numbers or sums identical?
**What we did:** Flattened all `222,592` numbers inside each grokked model into one long vector `θ` and compared them directly across seeds using **cosine similarity** (`+1` = identical direction, `0` = completely unrelated, `-1` = exact opposite) and **L2 distance**. We also checked `sum(θ)`, `mean(θ)`, `std(θ)`, and total length `||θ||_2`.

**What we found:**

| Run | `sum(θ)` | `mean(θ)` | `std(θ)` | Total Norm `\|\|θ\|\|_2` |
|---|---:|---:|---:|---:|
| `grok_seed0` (`wd=1.0`) | **`+14.97`** | `+6.72e-5` | `0.0685` | **`32.31`** |
| `grok_seed1` (`wd=1.0`) | **`-69.05`** | `-3.10e-4` | `0.0696` | **`32.84`** |
| `grok_seed2` (`wd=1.0`) | **`+82.84`** | `+3.72e-4` | `0.0697` | **`32.90`** |
| `memo_ctrl_100` (`wd=0.0`) | `+88.36` | `+3.97e-4` | `0.1146` | `54.04` |
| `memo_ctrl_30` (`wd=0.0`) | `+8.16` | `+3.67e-5` | `0.1495` | `70.51` |

- **Pairwise raw `θ` cosine similarity (grokked):** **`0.0008 ± 0.0033`** (essentially zero!)
- **Pairwise raw `W_E` cosine similarity (grokked):** **`0.0076 ± 0.0026`** (essentially zero!)
- **Pairwise raw `θ` L2 distance (grokked):** **`46.20 ± 0.21`**

**Plain-English takeaway:** ❌ **Raw weights and sums are NOT universal constants.** One model sums to `-69`, another to `+83`, and their weight vectors are nearly perpendicular. **However**, notice the **total weight norm `||θ||_2`**: all three grokked models converged tightly to **`32.3–32.9`**, less than *half* the size of the memorizing control (`70.5`)!

---

### Test 2 — If we rotate the coordinates, is it the same brain?
**What we did (two parts):**
1. **Exact Symmetry Demo:** We took the trained `grok_seed0` model and multiplied its internal residual-stream matrices by a random 128×128 orthogonal rotation matrix **`Q`** (the 128-dimensional equivalent of tilting a city map). That keeps all distances and angles identical while scrambling every coordinate.
2. **Cross-Seed Alignment:** We compared the *different* seeds using two coordinate-free metrics (**Linear CKA** and **Orthogonal Procrustes**) that ignore rotations and reflections.

![Exact symmetry demo: rotating grok_seed0 scrambles 99.77% of weights with 0% error](plots/orthogonal_rotation_demo.png)

**Exact Rotation Result (Same Model `grok_seed0`, Before vs. After `Q`):**
- **`99.77%`** of all `222,592` parameters changed!
- Raw `θ` cosine similarity dropped to **`-0.0100`** (`sum(θ)` flipped from **`+14.97 → -71.38`**!).
- Yet **output logits stayed identical** (`max diff = 1.37e-4`), **full-universe prediction error was `0.000000%`**, and coordinate-free **CKA = `1.000000`**, Procrustes error = **`1.25e-7`**!

*(Now compare that to comparing **different** trained seeds side-by-side!)*

![Direct raw cosine similarity vs coordinate-free Procrustes and CKA heatmaps](plots/raw_vs_aligned_similarity.png)

**Cross-Seed Results (Grokked Pairs):**
- Raw `W_E` cosine: **`0.0076`** (completely blank white off-diagonal!)
- Procrustes-aligned `W_E` cosine: **`0.4322`** (`0.31–0.50`)
- Linear CKA on `W_E`: **`0.2415`** (`0.08–0.38`)
- Linear CKA on hidden states `H`: **`0.0866`**
- Linear CKA on output logits: **`0.0568`**

**Plain-English takeaway:** Why isn't cross-seed CKA `1.0` like the rotated copy of the same model? **Because independent seeds picked different subsets of clock frequencies** (see Test 3 below!). Notice that `G1` and `G2` — which share frequency `k = 42` — align *much* better (`W_E CKA = 0.38`, `Procrustes cos = 0.50`) than `G0` and `G2` (`W_E CKA = 0.08`).

---

### Test 3 — Did they all discover circular "clock waves" (Fourier basis)?
**What we did:** Imagine every embedding dimension across tokens `0, 1, 2, ..., 96` as a musical waveform. A **1D FFT (Fast Fourier Transform)** splits that signal into `48` pure frequencies ($k = 1, 2, \dots, 48$) and tells us how loud each frequency is.

We measured **sparsity** with the **Gini coefficient** (`0` = flat noise across all frequencies, `1` = all energy concentrated in a single spike).

![1D Fourier spectra of W_E across all 3 grokked seeds vs. memorization controls](plots/fourier_spectra.png)

| Run | Gini (Norm) | Gini (Energy) | # Freqs for 90% Energy | Dominant Key Frequencies `k` |
|---|---:|---:|---:|---|
| Random init (before training) | `0.024` | `0.047` | — | *(none — pure random noise)* |
| **`grok_seed0` (`wd=1.0`)** | **`0.434`** | **`0.840`** | **`7`** | **`[8, 13, 25, 36]`** |
| **`grok_seed1` (`wd=1.0`)** | **`0.384`** | **`0.757`** | **`17`** | **`[7, 14, 17, 34, 36, 42]`** |
| **`grok_seed2` (`wd=1.0`)** | **`0.396`** | **`0.813`** | **`14`** | **`[13, 23, 42, 46]`** |
| `memo_ctrl_100` (`wd=0.0`, 100%) | `0.161` | `0.410` | `39` | `[8, 23, 26, 36, 45]` *(thick noise floor)* |
| `memo_ctrl_30` (`wd=0.0`, 30%) | **`0.041`** | **`0.083`** | `42` | **`[]`** *(completely flat noise wall!)* |

*(Bonus neat pattern: look at the **harmonic pairs** inside the learned frequencies — `grok_seed1` discovered both `7` and `14 = 2×7`, plus `17` and `34 = 2×17`; `grok_seed2` discovered both `23` and `46 = 2×23`!)*

When you project each model's embeddings `0..96` onto its strongest Fourier `(cos, sin)` plane, **three crisp circles literally pop right out** — while the no-weight-decay control looks like a scattered cloud:

![Emergent clock geometry: token embeddings projected onto top Fourier plane](plots/embedding_circles.png)

**Plain-English takeaway:** ✅ **Every grokked model independently discovered the exact same mathematical family** — sparse trigonometric "clock" embeddings — using only **4 to 6 resonant frequencies**! However, they don't all pick the *exact same* frequency numbers (`0` frequencies shared across all three; mean Jaccard overlap = `0.122`). Any small set of clock frequencies works just as well, because of the trig identity:

$$\cos\big(\omega_k(a + b)\big) = \cos(\omega_k a)\cos(\omega_k b) - \sin(\omega_k a)\sin(\omega_k b)$$

---

### Test 4 — How compressed is the learned knowledge (SVD rank)?
**What we did:** **SVD (Singular Value Decomposition)** measures how many independent "building-block directions" (its **effective rank**) a matrix actually uses. We checked both the input embedding `W_E` and the effective neuron-logit output matrix `W_L = W_out @ W_U`.

![Normalized singular value decay for W_E and W_L: grokked vs. controls](plots/singular_values.png)

| Run | `W_E` rank @ 95% | `W_E` rank @ 99% | `W_L` rank @ 95% | `W_L` rank @ 99% |
|---|---:|---:|---:|---:|
| **`grok_seed0` (`wd=1.0`)** | **`16`** | `42` | **`6`** | **`7`** |
| **`grok_seed1` (`wd=1.0`)** | **`25`** | `41` | **`8`** | **`9`** |
| **`grok_seed2` (`wd=1.0`)** | **`18`** | `30` | **`6`** | **`7`** |
| `memo_ctrl_100` (`wd=0.0`, 100%) | `59` | `79` | `7` | `33` |
| `memo_ctrl_30` (`wd=0.0`, 30%) | **`66`** | `83` | **`40`** | **`56`** |

**Plain-English takeaway:** Look at the **cliff** in the right-hand plot (`W_L`): all three grokked models collapse a `512 × 97` matrix down to a tiny **6–8 dimensional subspace** (`r@99% = 7–9`!). By contrast, `memo_ctrl_30` spreads information across **40–56** dimensions — the hallmark of a bloated lookup table.

---

### Test 5 — Proof by surgery: Are those waves *actually* doing the math?
Finding spikes in a Fourier chart is cool, *but could they just be a coincidence?* To prove cause and effect, we performed **brain surgery in Fourier space** on every grokked model and re-tested all **`9,409`** equations:

![Causal ablation bar chart: keeping vs removing only the 4-6 key frequencies](plots/causal_ablation_bars.png)

| Grokked Run | Key `k` | 1. Baseline (all 48 freqs) | 2. Keep **ONLY** key 4–6 freqs | 3. Remove **ONLY** key 4–6 freqs | 4. Remove same # random *other* freqs |
|---|---|---:|---:|---:|---:|
| `grok_seed0` | `[8, 13, 25, 36]` | `100.00%` | **`99.97%`** | **`1.13%`** | `100.00%` |
| `grok_seed1` | `[7, 14, 17, 34, 36, 42]` | `100.00%` | **`99.81%`** | **`1.81%`** | `100.00%` |
| `grok_seed2` | `[13, 23, 42, 46]` | `100.00%` | **`99.61%`** | **`1.20%`** | `100.00%` |

*(Random guessing across 97 possible answers = **`1.03%`**.)*

**Plain-English takeaway:** ✅ **Case closed.** Throwing away **~90% of the entire Fourier spectrum** leaves accuracy at **`99.6%–99.97%`**. Deleting **just 4–6 key frequencies** instantly collapses the model to blind guessing (**`1.1%–1.8%`**). Deleting the exact same number of *random* other frequencies does literally nothing (**`100.00%`**). Those 4–6 frequencies *are* the algorithm.

---

## 6. Two Surprising Nuances We Found

1. **Why cross-seed logit CKA is low (`0.057`) even when all 3 models are 100% accurate:**
   If three models get `9,409 / 9,409` equations right, shouldn't their output logits match? **No!** Because each model uses *different* frequencies (`[8,13,25,36]` vs. `[7,14,17,34,36,42]` vs. `[13,23,42,46]`), their cosine waves constructively interfere to peak at the **exact same winning answer**, while oscillating **orthogonally** across the `96` wrong answers!
2. **What happens when you show a model 100% of the universe *without* weight decay (`memo_ctrl_100`)?**
   It lands halfway in between! Simply seeing the complete group table creates mild Fourier peaks (`Gini = 0.161`) and a fairly low-rank output head (`W_L r@95% = 7`), **yet** it keeps a massive un-pruned noise floor (`W_E r@95% = 59`, `W_L r@99% = 33`). **Weight decay is the force that burns away the noise floor** and leaves behind pure, minimal trigonometry.

---

## 7. Bonus: Four Hidden Laws & Reverse-Engineering `||θ||_2` Confirmation

After finishing the main experiment, we dug deeper inside the saved weights (`discover_patterns.py`) and ran **controlled follow-up experiments on brand-new seeds (`seed = 3, 4`)** to test every pattern we spotted!

![Four hidden laws mined directly from the saved grokked weights](plots/hidden_patterns_dashboard.png)

1. **The `2k mod 97` Second-Harmonic Fingerprint (10/10 primary frequencies):**
   Every strong primary frequency `k` in `W_E` spawns a folded second-harmonic spike at **`2k mod 97`** (`2.4×` to **`74.6×`** above the median background!) — e.g. `grok_seed0` (`8→16`, `13→26`, `36→25`), `grok_seed1` (`7→14`, `17→34`, `36→25`, `42→13`), and `grok_seed2` (`23→46`, `42→13`, `46→5`). Yet these weaker `2k` sidebands vanish from `W_U`, `W_L`, and the logit table (`0.0%` energy) and deleting them individually leaves **`99.2%–100.0%`** accuracy! *(We even saw it re-emerge spontaneously on brand-new `seed = 4` with `wd = 0.0`: `keys = [25, 32, 33, 36]`, where `2×32 ≡ -33` and `2×36 ≡ -25 mod 97`!)*
2. **Exact Output Rank = `2 × (# of True Primary Frequencies)`:**
   Because each active frequency needs one `cos` and one `sin` dimension:
   - `grok_seed0` (`3` primaries: `8, 13, 36`): `r = 6` captures **`98.9%`** of `W_L` energy.
   - `grok_seed1` (`4` primaries: `7, 17, 36, 42`): `r = 8` captures **`98.9%`** of `W_L` energy.
   - `grok_seed2` (`3` primaries: `23, 42, 46`): `r = 6` captures **`98.7%`** of `W_L` energy.
3. **Extreme Monosemanticity & Dead-Neuron Pruning (`62%–78%` of MLP):**
   Most of the `512` MLP neurons go silent under weight decay, and the surviving ones specialize almost purely in **one single frequency**:
   - `grok_seed1`: `196/512` active (`91.7%` mean 1-freq purity) — **deleting `316/512` neurons (`61.7%`) keeps `100.00%` accuracy!**
   - `grok_seed2`: `113/512` active (`98.0%` mean 1-freq purity; `111/113 > 90%`!) — **deleting `399/512` neurons (`77.9%`) keeps `94.56%` accuracy!**
   - `grok_seed0`: `170/512` active (`94.6%` purity) — `59.41%` after hard zeroing (its residual-offset cancellation was still rebalancing after the 25k resume).
   - `memo_ctrl_30`: `512/512` active, `9.6%` purity (`0/512 > 90%`!).
4. **Weight-Decay AM–GM Norm-Balancing Law:**
   In LayerNorm-free networks, scaling one matrix up by `α` and another down by `1/α` preserves the computation, so L2 weight decay balances **every matrix in the main chain to `≈ 13.2`** (`W_E, W_V, W_O, W_in, W_out, W_U`) and **attention `W_Q, W_K` to `≈ 3.2`** — holding even **head-by-head** to two decimal places in `grok_seed1` (`||Q,K|| = 1.36/1.36`, `||V,O|| = 7.08/7.07`!), while putting `<0.4%` attention on `=`.

### Can You "Reverse-Engineer" Grokking From `||θ||_2` Alone?
You can't recover the literal numbers in `θ` from one scalar — **but we tested whether enforcing our discovered equilibrium radius `R* = 33.0` or AM–GM caps (`13.2` / `3.2`) triggers grokking with ZERO weight decay (`wd = 0.0`) on brand-new seeds (`seed = 3, 4`)!**

![Norm-projection confirmation on brand-new seeds 3 and 4 with zero weight decay](plots/norm_projection_confirmation.png)

| Follow-Up Run (`wd = 0.0`, unseen seeds `3, 4`) | Setup | Test Acc @ Early Step | Final Test Acc | Fourier Gini |
|---|---|---:|---:|---:|
| **`unconstrained_wd0_s3`** (control) | `lr=2e-3, init=0.8×`, no cap | `1.34%` @ 600 | `1.49%` (`||θ||=66.8`) | `0.062` |
| **`proj_global_R33_s3`** (ONLY `\|\|θ\|\|_2 ≤ 33.0`) | `lr=2e-3, init=0.8×` | **`94.03%` @ 600** | **`95.32%`** | **`0.624`** |
| **`proj_amgm_s3`** (AM–GM caps `13.2 / 3.2`) | `lr=2e-3, init=0.8×` | **`99.89%` @ 600** | **`100.00%` @ 800 (`46s`!)** | `0.298` |
| **`global_exact_lr1e3_s4`** (ONLY `\|\|θ\|\|_2 ≤ 33.0`) | `lr=1e-3, init=1.0×` *(exact match!)* | **`96.54%` @ 1,200 (`73s`!)** | `94.26%` | **`0.539`** |
| **`amgm_exact_lr1e3_s3 / s4`** (AM–GM caps) | `lr=1e-3, init=1.0×` | `6.85% / 0.49%` @ 1,200 | `14.27% / 11.66%` @ 3k | `0.227 / 0.126` |

**Honest takeaway:**
- Enforcing **just the single scalar `||θ||_2 ≤ 33.0`** (with **ZERO weight decay!**) smashed straight to **`94.0%–96.5%` unseen test accuracy in `600–1,200` steps (`42–73s`)** across **both** `seed = 3` and `seed = 4` — **even sparser** (`Gini = 0.54–0.62`) than `wd = 1.0` (`0.38–0.43`), and **`10×–22×` faster** than standard grokking (`11,400–26,100` steps)!
- Hard per-layer AM–GM caps (`13.2 / 3.2`) hit **`100.00%` in 800 steps (`46s`)** at `init=0.8×, lr=2e-3`, yet can temporarily underfit at `init=1.0×, lr=1e-3` when starting *outside* the sphere (`||θ_0|| = 36.7 > 33.0`) because layers can't freely redistribute norm during early escape.

*(Bonus note: `discover_patterns.py`, `plot_hidden_patterns.py`, `hidden_patterns.json`, and `followup_exp/` contain all raw data and code for these follow-ups. Standard `Omnigrok` norm-constrained grokking was previously introduced by Liu et al., 2022; harmonic sidebands and monosemantic neurons are consistent with Nanda et al., 2023.)*

---

## 8. Multi-Axis Scaling Laws & Constant Correlations (16-Run Sweep)

Using our fast, **100% unbiased** recipe (`lr = 3e-3`, `init_scale = 0.7`, real `weight_decay = wd`, no hard norm cap), we swept **4 independent axes** — prime modulus `p` (`43, 59, 73, 97, 113`), width `d_model` (`64, 96, 128, 160, 192`; `8.5×` range in parameter count!), weight decay `wd` (`0.25, 0.5, 1.0, 2.0, 4.0`), and `train_frac` (`0.25, 0.4, 0.6`), plus a seed replicate. **`14 / 16` converged cleanly to `100.00%` unseen test accuracy** (`wd = 0.25` reached `99.81%` at the 7,500-step cap; `train_frac = 0.25` reached `45.51%`).

![Power-law scaling fits across 14 converged grokked models](plots/sweep_scaling_laws.png)

### Five Statistically Significant Power-Law Relationships
| Relationship | Fitted Law | $R^2$ | $p$-value | Plain-English Meaning |
|---|---|---:|---:|---|
| **`L*` vs. `p`** *(6-layer chain norm)* | $L^* = 3.00 \cdot p^{+0.304}$ | **`0.990`** | **`0.0004`*** | Almost exact **cube-root scaling** with clock size `p` — predicts `L*` within ~1%! |
| **`grok_step` vs. `wd`** | $\text{step} = 1533 \cdot \text{wd}^{-1.026}$ | **`0.989`** | **`0.0053`*** | Exact **inverse law (`∝ 1/wd`)** — doubling weight decay cuts grokking time in half! |
| **`R*` vs. `p`** *(total `\|\|θ\|\|_2`)* | $R^* = 5.10 \cdot p^{+0.401}$ | **`0.918`** | `0.0103`** | Total equilibrium norm grows smoothly with prime modulus `p`. |
| **`active_neuron_frac` vs. `d_model`** | $\text{frac} = 19.5 \cdot d_{\text{model}}^{-0.730}$ | **`0.891`** | `0.0157`** | Making the MLP `3×` wider barely uses more neurons — the task needs a **fixed budget (~250–330 active neurons)**! |
| **`grok_step` vs. `p`** *(fixed `train_frac=0.4`)* | $\text{step} \propto p^{-1.513}$ | **`0.869`** | `0.0210`** | Bigger `p` yields `0.4·p²` more training examples, triggering grokking faster (`3,100` @ `p=43` → `700` @ `p=113`). |

### Striking Width Invariance (`d_model: 64 → 192`, `8.5×` more parameters!)
Even as total parameter count grew from **`57k → 487k`**, these constants stayed **virtually flat**:
- **`L*`:** `10.94 → 11.47 → 11.31 → 11.26 → 11.49` *(exponent `+0.032`, practically constant!)*
- **`R*`:** `29.26 → 28.72 → 28.25 → 33.05 → 29.52` *(exponent `+0.055`)*
- **`grok_step`:** exponent `-0.020`, **$R^2 = 0.000$** *(width doesn't speed up grokking!)*
- **`neuron 1-freq purity`:** flat around **`91.6%`** *(exponent `+0.015`)*

![Full Pearson correlation heatmap across hyperparameters and emergent constants](plots/sweep_correlation_heatmap.png)

*(Subtle methodological catch: the positive correlation between `Q*` and `wd` in the heatmap is a **transient decay artifact** — high-`wd` runs grokked so fast [`400–700` steps] that `W_Q/W_K` hadn't finished decaying passively down to `~3.2` when training stopped 400 steps later! Runs that ran ≥1,400 steps tightened AM–GM chain balance down to **`1.1%–4.8%` CV**.)*

### Four Universal Invariants Across ALL 14 Diverse Models
![Universal structural invariants across all 14 diverse sweep models](plots/sweep_universal_invariants.png)

| Invariant (across `p=43..113`, `d=64..192`, `wd=0.5..4.0`) | Mean ± Std | Range | CV (`std/mean`) |
|---|---:|---:|---:|
| **Neuron 1-frequency purity** | **`91.6% ± 3.5%`** | `84.1% – 97.1%` | **`0.038`** |
| **Exact rank ratio `W_L r@95% / (2·k)`** | **`0.959 ± 0.082`** | `0.750 – 1.000` *(11/14 exact `1.00`!)* | **`0.086`** |
| **`W_E` Fourier norm Gini** | **`0.535 ± 0.061`** | `0.421 – 0.645` | **`0.115`** |
| **`2k mod p` harmonic enrichment** | **`27.5×` median** | **`5.0× – 123.0×`** *(14/14 positive!)* | — |

---

## 9. Do All 13 Emergent Outputs Collapse to Just 1–3 Constants? (`n = 17` Models)

Ignoring *every* training knob (`p`, `d_model`, `wd`, `train_frac`, `lr`, `seed`), we correlated **13 emergent outputs directly with each other** across all **17 converged models** (`14` sweep + `3` original `grok_seed0..2`) and ran **PCA** (`find_latent_constants.py`).

![PCA collapse, 6-matrix chain flattening, and tightest emergent constants across 17 models](plots/latent_constants_pca.png)

### Yes — Just **3 Latent Constants** Capture **`83.9%`** of ALL Emergent Variance
| Principal Component | Variance Explained | What It Represents (Top Loadings) |
|---|---:|---|
| **PC1 — Compression Scale (`L*`)** | **`39.0%`** *(cum `39.0%`)* | `we_entropy_rank (+0.42)`, `L* (+0.37)`, `we_gini_energy (-0.36)`, `we_rank_95 (+0.36)` |
| **PC2 — Clock Complexity (`k`)** | **`27.4%`** *(cum `66.5%`)* | `k (+0.44)`, `wl_rank_95 (+0.43)`, `wl_entropy_rank (+0.41)` |
| **PC3 — Attention Tradeoff (`Q* ↔ \|\|W_pos\|\|`)** | **`17.4%`** *(cum **`83.9%`**)* | `\|\|W_pos\|\| (+0.56)`, `Q* (-0.51)`, `neuron_purity (+0.42)` |

*(Adding PC4 reaches **`90.7%`**!)*

### Emergent-to-Emergent Correlation Highlights (`n = 17` Models)
![Emergent-to-emergent correlation matrix ignoring all training knobs](plots/emergent_corr_heatmap.png)

- **`Q* ↔ ||W_pos||_F`:** **`r = -0.90`** ($R^2 = 0.802$) — as weight decay shrinks `W_Q, W_K` down from `~10 → ~3`, **`W_pos` grows to compensate** (`~1 → ~3.4`) so attention stays sharp!
- **`k ↔ W_L` entropy rank:** **`r = +0.89`** | **`k ↔ W_L r@95%`:** **`r = +0.88`** (`rank = 2·k`!)
- **`W_E` rank ↔ `W_E` Gini:** **`r = -0.83`** (sparser spectrum = lower rank, tightly coupled!)
- **`L* ↔ W_E` entropy rank:** **`r = +0.72`** | **`L* ↔ W_E` Gini:** **`r = -0.68`**

### The Tightest Universal Numbers Across All 17 Models (`CV = std / mean`)
- **`R* / √(6L*² + 2Q*²)` = `1.024 ± 0.028`** *(CV = **`2.7%`**)*
- **Fourier Energy Gini `Gini(E)` = `0.840 ± 0.031`** *(CV = **`3.7%`**, vs. `0.083` memo control!)*
- **Neuron 1-frequency purity = `92.1% ± 3.6%`** *(CV = **`3.9%`**)*
- **`L* / p^(1/3)` = `2.729 ± 0.117`** *(CV = **`4.3%`** — tighter than `L* / √(ln p)` at `6.7%`!)*
- **`W_L` rank / `(2·k)` = `0.966 ± 0.076`** *(CV = **`7.9%`**)*

### Even Tighter Among the 11 Settled Models (`final_step ≥ 1,200`)
As shown in Panel 2 above, fast-stop runs (`<1,200` steps) start arched high at `W_in`, **then every settled run flattens straight onto `y = 1.00`:**
- **Energy inside the 6-matrix chain (`6L*² / R*²`):** **`95.9% ± 1.6%`** *(CV = **`1.7%`**!)*
- `W_V / L* = 0.984` *(CV **`1.4%`**)* · `W_O / L* = 0.994` *(CV **`2.5%`**)* · `W_out / L* = 1.022` *(CV **`3.2%`**)* · `W_U / L* = 0.953` *(CV **`5.0%`**)* · `W_E / L* = 0.987` *(CV **`5.1%`**)* · `W_in / L* = 1.060` *(CV **`6.4%`**)*

---

## 10. Bonus: Building a Zero-Training Network From Our 3 Constants (`build_synthetic_transformer.py`)

We tested the ultimate engineering question: **if you take our 3 latent constants (`L* = 2.729 · p^(1/3)`, `k`, `Q* = 3.2`) and construct a brand-new `OneLayerTransformer` directly (0 gradient steps, 0 data seen!), how accurate is it?**

![Zero-training Transformer constructed from our 3 constants + clock blueprint](plots/synthetic_zero_training_network.png)

- **Honest control — 3 scalar constants *alone* (random weight directions):** **`0.92%`** accuracy on `p = 97` (`chance = 1.03%`). Three numbers by themselves don't specify *what* task to solve!
- **3 constants + our discovered clock/trig blueprint (`0` training steps, `k = 4` *random* frequencies, randomly rotated into dense 128D coordinates!):**

| Prime `p` | Total Equations `p²` | Predicted `L* = 2.729·p^(1/3)` | Result `R*` | Random `k=4` Freqs | **Zero-Training Accuracy** | Loss |
|---:|---:|---:|---:|---|---:|---:|
| `43` | `1,849` | `9.56` | `24.07` | `[1, 4, 14, 16]` | **`99.35%`** | `0.0386` |
| `59` | `3,481` | `10.62` | `26.61` | `[10, 18, 25, 28]` | **`99.54%`** | `0.0184` |
| `73` | `5,329` | `11.41` | `28.48` | `[7, 24, 31, 36]` | **`99.85%`** | `0.0196` |
| **`97`** | **`9,409`** | **`12.54`** | **`31.21`** | `[14, 34, 44, 47]` | **`100.00%`** | `0.0112` |
| **`113`** | **`12,769`** | **`13.19`** | **`32.79`** | `[7, 28, 36, 47]` | **`100.00%`** | `0.0050` |
| **`131` (UNSEEN!)** | **`17,161`** | **`13.86`** | **`34.40`** | `[10, 18, 22, 65]` | **`99.93%`** | `0.0060` |
| **`199` (UNSEEN!)** | **`39,601`** | **`15.93`** | **`39.42`** | `[9, 27, 42, 66]` | **`100.00%`** | `0.0069` |

*(Compare our **0-step synthetic `p = 97`** model to our **11,700-step trained `grok_seed1`**: `L* = 12.5 vs 13.2`, `R* = 31.2 vs 32.8`, `Q* = 3.20 vs 3.27`, `r95(W_L) = 8 vs 8`, accuracy **`100.00% vs 100.00%`**! And sweeping `k = 1..6` explains why trained models always land around `k = 3–6`: `k = 1` stalls at **`42.2%`** due to `2ω` quadratic interference, while `k = 6` hits **`100.00%`** using just `96/512` neurons!)*

---

## 11. Beginner's Mini-Glossary

| Term | Plain-English Meaning |
|---|---|
| **Parameters / weights (`θ`)** | The `222,592` dial numbers inside the neural network that get tuned during training. |
| **Modular addition (`mod 97`)** | "Clock math" where numbers wrap back to `0` after hitting `96`. |
| **Seed** | A starting number for the random number generator. Changing `model_seed` gives the model a different random starting point `θ₀` (while keeping the training data identical). |
| **Weight decay (`wd`)** | A gentle penalty that pushes every weight slightly toward zero on each step — forcing the model to stay simple and compressed. |
| **Grokking** | When a model memorizes the training set early, stays awful on unseen questions for thousands of steps, and then suddenly "gets it" and jumps to ~`100%` test accuracy. |
| **Cosine similarity** | Measures whether two lists of numbers point in the same direction (`+1` = same, `0` = unrelated, `-1` = opposite). |
| **Orthogonal rotation (`Q`)** | Tilting/rotating coordinate axes without stretching or distorting anything (like spinning a map on a table). |
| **Linear CKA & Procrustes** | Coordinate-free scorecards that measure whether two networks have similar *internal shapes* even if one is rotated relative to the other. |
| **Fourier Transform (FFT)** | Breaks a signal into pure sine/cosine wave frequencies — like identifying the individual musical notes inside a chord. |
| **Gini coefficient** | A sparsity score from `0` (flat/even noise everywhere) to `1` (concentrated in a tiny handful of spikes). |
| **SVD / Effective rank** | Counts how many independent "building blocks" a matrix really uses to store its information. |
| **Causal ablation** | Surgically turning part of the model on/off to prove whether it actually causes the behavior (like unplugging one wire to see what stops working). |

---

## 12. Files & How to Run It Yourself

### Repository Layout
| Path | Purpose |
|---|---|
| [`dataset.py`](dataset.py) | Builds all `97² = 9,409` equations `[a, b, =] -> (a + b) mod 97` and deterministic splits |
| [`model.py`](model.py) | Minimal 1-layer causal Transformer (`d_model=128`, `n_heads=4`, `d_mlp=512`, `GELU`, no LayerNorm) + orthogonal rotation helper |
| [`train.py`](train.py) | Deterministic full-batch `AdamW` trainer (`float64` cross-entropy, `torch.set_flush_denormal(True)`, checkpointing & live logs) |
| [`analyze.py`](analyze.py) | Runs all 5 invariance/symmetry/Fourier/rank/ablation tests, writes `results.json`, and saves the 5 core plots |
| [`generate_extra_plots.py`](generate_extra_plots.py) | Generates the 5 extra beginner-friendly diagrams from the real saved checkpoints |
| [`run_all.py`](run_all.py) | End-to-end orchestrator + `REPORT.md` generator |
| [`REPORT.md`](REPORT.md) | Concise technical summary with every exact quantitative table |
| [`results.json`](results.json) | Complete machine-readable results from all 5 tests |
| `checkpoints/` | Saved `init.pt`, `memo.pt`, `final.pt`, `metrics.json`, and `train.log` for all 5 runs (`~14 MB` total) |
| `plots/` | All 10 generated figures (`.png`) |

### Quickstart (Reproduce Everything in Seconds)
Because all trained checkpoints are included, you can reproduce every table, metric, and plot in **~15 seconds** without retraining:

```bash
git clone https://github.com/hemanth7799/theta-constants-exp.git
cd theta-constants-exp
pip install torch numpy scipy matplotlib

# Re-run all 5 tests, core plots, and REPORT.md from saved checkpoints
python3 run_all.py --skip-train

# Regenerate the 5 beginner-friendly explanatory diagrams
python3 generate_extra_plots.py
```

### Retrain From Scratch
```bash
python3 run_all.py --grok-seeds 0 1 2 --p 97 --max-steps 25000 --eval-every 100 --parallel 4 --threads-per-job 1
```
*(Tip for CPU-only machines: `train.py` enables `torch.set_flush_denormal(True)`, which prevents a 2–5.5× x86 slowdown from subnormal floats in high-logit `float64` softmax.)*
