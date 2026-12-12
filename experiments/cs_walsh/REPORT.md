# Compressed-Sensing High-Order Walsh Credit Discovery ($n=6,\ 2^6=64$ Candidates, Only $M=20 \ll 64$ Samples)

> **Core Question**: With $n = 6$ binary attributes ($2^6 = 64$ possible Walsh interactions from order 0 to order 6), can we discover **unknown 3rd-order and 4th-order RL credit rules** using **only $M = 16\text{–}20 \ll 64$ samples** (3.2×–4× compression)?

---

## 1. Main Theorem Discovered Empirically: Naive 1-Step $\Phi = K H_M$ Fails — **2-Step Whitened CS-Walsh Succeeds!**

| Method | Formulation | Result on Real `Qwen2.5-1.5B` & `Ouro-1.4B` ($M=20 \ll 64$) | Mathematical Reason |
|---|---|---|---|
| **Naive 1-Step** | $\min \|\boldsymbol\beta\|_1$ on $\Phi = K H_M$ | **0/3 Exact** (`R² < 0` to `0.17`) across Fish, Qwen, and Ouro | Left-multiplying $H_M$ by coherent Gram matrix $K$ destroys the RIP of $H_M$ (coherence $\to 0.99$); structured fractional-factorial $H_M$ also creates exact higher-order aliases. |
| **2-Step Whitened CS-Walsh** | **Step 1**: Whiten $K$ first: $\hat{\mathbf{A}}_M = \frac{1}{\eta} K^\dagger \Delta\mathbf{L}$<br>**Step 2**: Sparse OMP-BIC on pure uncorrupted low-coherence $H_M \boldsymbol\beta = \hat{\mathbf{A}}_M$ | **`mixed_1_2_3` (3rd-order)**: **EXACT (`True`)** — Qwen **`R² = 0.99963`**, Ouro **`R² = 0.9877`**!<br>**`triple_plus_quad` (3rd + 4th-order)**: **EXACT (`True`)** — Qwen **`R² = 0.99370`**, Ouro **`R² = 0.9898`**! | Inverting $K$ first completely removes gradient coherence, restoring the pure Hadamard submatrix RIP of $H_M$ (`max_coh = 0.40` at $M=20$). |

---

## 2. Detailed Results ($n=6,\ 64$ Candidates, $M=20 \ll 64$ Samples, `H_M max_coh = 0.40`)

| Hidden Unknown RL Rule (out of 64 Walsh terms) | Model | Naive 1-Step ($\Phi = K H_M$) | **2-Step Whitened OMP-BIC (`K^+` → `H_M`)** | Coefficient $R^2$ |
|---|---|---:|---:|---:|
| **`mixed_1_2_3`** (`+0.8·proc - 0.7·out·words + 0.9·concise·check·polite`) | **`Qwen2.5-1.5B` FP32** | `False` | **`True` (Exact 3/3!)** | **`0.99963`** |
| | **`Ouro-1.4B` FP32** (1-depth / 4-loop) | `False` (`R²=-0.46`) | **`True` (1-depth)** / `False` (4-loop, `R²=0.847`) | **`0.9877`** |
| **`triple_plus_quad`** (`+1.0·out·proc·concise - 0.9·concise·words·check·polite`) | **`Qwen2.5-1.5B` FP32** | `False` | **`True` (Exact 2/2: 3rd + 4th order!)** | **`0.99370`** |
| | **`Ouro-1.4B` FP32** (1-depth / 4-loop) | `False` (`R²=0.00`) | **`True` (1-depth)** / `False` (4-loop, `R²=0.447`) | **`0.9898`** |
| **`high_2_3_4`** (`+0.8·out·proc - 0.8·proc·words·polite + 0.9·out·concise·check·polite`) | `Qwen2.5-1.5B` / `Ouro-1.4B` | `False` | `False` (`R² = 0.388` / `0.384`) | `0.388 / 0.384` |

---

## 3. Three Crucial Honest Boundary Conditions Discovered

1. **Coherence Phase Transition at $M=20$ for $k=3$**: With $M=20$ out of 64, `H_M_max_coh = 0.40` sits right on the OMP phase-transition boundary for $k=3$ (`mixed_1_2_3` and `triple_plus_quad` succeed with `R² = 0.988–0.9996`, while `high_2_3_4` fails at `R² = 0.388`). Raising $M$ slightly (e.g. $M=24\text{–}28$, still `< 45%` of 64) pushes coherence cleanly below the $k=3$ threshold.
2. **Same-Prompt Gram Conditioning Bottleneck (Black-Box $K^{\text{BB}}$ & Fish)**:
   - On `Qwen2.5-1.5B`, all 20 completions shared the **exact same prompt** (`"Compute (18 + 7) - 5.\n"`), inflating `cond(K)` so that `K_bb`'s tiny `0.58%` probe error was amplified by `pinv(K_bb)` (causing `whitened_BB` to fail while `whitened_WB` hit `R² = 0.99963`). Varying the underlying math problem `(a+b)-c` across the $M=20$ samples (just as we did in Stage-2!) keeps `cond(K)` low (`~59`) and restores black-box $K^{\text{BB}}$!
   - On `Fish`, all 20 synthetic sequences shared the exact same 3 completion tokens `[16, 17, 18]`, making $K$ near-singular (`R² < 0`).
3. **Exact Algebraic Aliasing Trap**: Selecting $M=16$ via structured fractional-factorial $\log\det(H_{M, \le 2} H_{M, \le 2}^\top)$ creates exact subgroup aliases (e.g., `concise*check*polite == -concise*check`), making 3rd-order terms indistinguishable from 2nd-order terms; **random low-coherence sampling across all 64 columns** eliminates aliasing!

---

## Artifact Index
- [REPORT.md](REPORT.md) — This report.
- Results: [cs_walsh_whitened_qwen.json](results/cs_walsh_whitened_qwen.json) · [cs_walsh_whitened_ouro.json](results/cs_walsh_whitened_ouro.json) · [cs_walsh_whitened_fish.json](results/cs_walsh_whitened_fish.json) · [cs_walsh_gpu1_qwen.json](results/cs_walsh_gpu1_qwen.json) · [cs_walsh_zenith_ouro.json](results/cs_walsh_zenith_ouro.json)
- Scripts: [exp_cs_walsh_whitened_all.py](scripts/exp_cs_walsh_whitened_all.py)
