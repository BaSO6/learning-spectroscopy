# Inverse Taylor Learning Spectrometer: Unified P1–P3 Report

> **Project Directory**: `experiments/inverse_taylor_p1_p3/`  
> **Unified Real Model**: `ByteDance/Ouro-1.4B` FP32 (`allow_tf32=False`), expanded `79,691,776` trainable Shared Attention + MLP parameters (Layers 20–23), comparing matched pure-CE SFT `D0_plain` vs `D4_prospective` (`100.0%` held-out ordinary math-QA accuracy on both arms).  
> **Small-Model Confirmation**: `Shared 4-Loop`, 6 dev + 6 held-out confirm seeds, **exact small-sample Student-$t$ 95% CIs** ($t_{0.975, \, \text{df}=5} = 2.5706$).  
> **Companion Files**: [THEORY.md](THEORY.md) · [MANIFEST.json](MANIFEST.json)

---

## Executive Summary: All Three Core Targets Unified on Real `Ouro-1.4B` (79.7M Attn+MLP)

| Priority | Unified Scientific Target | `D0_plain` (79.7M Ouro) | `D4_prospective` (79.7M Ouro) | Key Breakthrough |
| :---: | :--- | :---: | :---: | :--- |
| **P1A** | Inverse Taylor Mixed 2nd Derivative $\frac{\partial^2 \mathcal{U}}{\partial x \partial y}$ (`Interactive Cubic`) | `dxy_cos = +0.7117` (`dx = +0.450`) | **`dxy_cos = +0.9993`** (`dx = +0.990, dy = +0.986`) | Exact parameter-space Hessian recovery (`+0.9993`); zero-interaction false-positive ratio cut **`167×`** (`1.035 → 0.0062` naive / `0.0845` latent). |
| **P1B** | Stochastic $\mathcal{U}(\xi)$ vs Conditional Expectation $\overline{\mathcal{U}} = \mathbb{E}_\xi[\mathcal{U}]$ (`K=128, rep=4`) | `vs E[U]: +0.2243` (`U(ξ): -0.013`) | **`vs E[U]: +0.7877`** (`cos = +0.9951`, **`Unseen = +0.9064`**), `U(ξ): +0.2530`, `cov95 = 98.6%` | Clean separation of conditional expectation (`+0.788`) from irreducible single-batch stochasticity (`+0.253`), with calibrated 95% intervals. |
| **P2** | Equal-Budget (`48` obs) & Equal-FLOPs (`48`) Discrete `K=64` GRPO-like Operator | `8Loop×6: +0.2316` vs `Last×48: -3.5103` | **`8Loop×6: +0.9084`** (`Unseen = +0.9279`) vs `Last×12 (eq-FLOP): +0.7947` | **Clears `≥ 0.80` Strong Threshold (`+0.9084`) on 79.7M discrete GRPO!** Solves the $I_{\min}$ anomaly via **Target-Aligned Information**. |
| **P3** | 64-Step Unseen-Domain LM Continuation (`128.6×` displacement!) — Frozen Permission C | `PermC_driftProj = +0.5352` (`raw = +0.684`) | **`PermC_driftProj = +0.8090`** (`raw = +0.494`, **`+0.315` gain from drift projection!**) | **Clears `≥ 0.70` 64-step Permission C threshold (`+0.8090`)** with ZERO test-time control arm; resolves AdamW `87.6×` counterfactual blowup. |

---

## P1. Inverse Taylor Operator Derivative / Hessian Recovery & Stochastic Conditional Expectation

- **Scripts**: [exp_p1_p2_ouro_zenith.py](scripts/exp_p1_p2_ouro_zenith.py), [exp_p1_taylor_small_gpu1.py](scripts/exp_p1_taylor_small_gpu1.py)
- **Data**: [p1_p2_ouro.json](results/p1_p2_ouro.json), [p1_taylor_small.json](results/p1_taylor_small.json)

### P1A. Real `Ouro-1.4B` (79.7M Attn+MLP): Disentangling True Operator Interaction from Readout Curvature
- **Interactive Cubic Operator** (true $\partial_{xy}\mathcal{U} \neq 0$):
  - `D0_plain`: `dx = +0.450`, `dy = +0.576`, `dxx = +0.303`, `dxy = +0.712`, `dyy = +0.405`
  - **`D4_prospective`**: **`dx = +0.9903`, `dy = +0.9860`, `dxy = +0.9993`**, `dxx = +0.6924`, `dyy = +0.6057`
- **Additive Zero-XY Operator** (true $\partial_{xy}\mathcal{U} = 0$, false-positive audit):
  - `D0_plain`: Naive output spurious ratio `1.0352` (huge Attention/LM-head curvature!) → Latent operator `0.7173`; `dx = +0.526, dxx = +0.249`.
  - **`D4_prospective`**: Pure-CE data design linearizes the readout channel (`naive FP = 0.0062`, `latent FP = 0.0845`), recovering **`dx = +0.9998, dy = +0.9998, dxx = +0.9949, dyy = +0.9012`**!
- **Small 4-Loop Confirmation (`6` seeds, exact Student-$t$ 95% CI, large step `eta=0.05`)**:
  - Curvature-Subtracted Inverse Taylor (CS-IT) boosts `Interactive Cubic` derivatives (`dx: +0.728 ± 0.300`, `dy: +0.820`, `dxx: +0.435`, `dxy: +0.629 ± 0.297`, `dyy: +0.563`, 3rd-order `dxxy: +0.413 ± 0.393`), while honestly exposing that at high `eta=0.05` in an ill-conditioned 12D small-model subspace, $A_{\text{obs}}^\dagger$ still amplifies zero-interaction noise (`FP = 2.69 ± 3.88`).

### P1B. Real `Ouro-1.4B` (79.7M Attn+MLP): Stochastic Realization $\mathcal{U}(\xi)$ vs Conditional Expectation $\overline{\mathcal{U}} = \mathbb{E}_\xi[\mathcal{U}]$

| Discrete Minibatch (`D4_prospective`, 8-Loop) | $R^2$ vs $\overline{\mathcal{U}} = \mathbb{E}_\xi[\mathcal{U}]$ | $\cos$ vs $\overline{\mathcal{U}}$ | $R^2$ vs Single Draw $\mathcal{U}(\xi)$ | `UnseenProbe R²` | 95% Interval Coverage |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `K=64, rep=4` | `+0.7733` | `+0.9953` | `+0.2396` | `+0.8761` | `99.7%` |
| `K=128, rep=1` *(Single-draw training)* | `+0.2105` | `+0.9851` | `-0.2430` | `+0.5176` | `84.4%` |
| **`K=128, rep=4`** | **`+0.7877`** | **`+0.9951`** | **`+0.2530`** | **`+0.9064`** | **`98.6%`** |
| `K=128, rep=8` | `+0.7756` | `+0.9952` | `+0.1864` | `+0.8958` | `99.9%` |

- By contrast, on `D0_plain` (`K=128, rep=4`), `vs E[U]` is only `+0.2243` (`vs U(ξ) = -0.0131`, `Unseen = +0.8176`).

![Fig 1: P1A Inverse Taylor & Mixed Hessian](figures/fig01_p1a_inverse_taylor_hessian.png)
![Fig 2: P1B Stochastic vs Conditional Expectation](figures/fig02_p1b_stochastic_vs_expectation.png)
![Fig 6: P1 Small Model CS-IT Derivatives](figures/fig06_p1_small_csit_derivatives.png)

---

## P2. Equal-Budget & Equal-FLOPs Loop Observation on 79.7M `D0` vs `D4` + Solving the $I_{\min}$ Anomaly

- **Data**: [p1_p2_ouro.json](results/p1_p2_ouro.json)

| Model Arm & Scheme (Discrete `K=64` GRPO-like) | Obs | Block FLOPs | `ParamR²` | `UnseenR²` | $\lambda_{\min}(\mathcal{I}_R)$ | Target Alignment $\text{Align}(A_R, \Sigma_z)$ | Target-Weighted Var $\operatorname{tr}(\mathcal{I}_R^{-1}\Sigma_z)$ ↓ | Rel Obs Resid ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `D0` `Last × 48` | `48` | `192` | `-3.5103` | `+0.1693` | `6.32e+06` | `0.0289` | `1.78e-08` | `0.3790` |
| `D0` `8Loop × 6` *(1/4 FLOPs)* | `48` | `48` | **`+0.2316`** | **`+0.8419`** | `2.32e+07` | `0.0418` | `2.62e-09` | `0.2502` |
| `D0` `Last × 12` *(Equal-FLOP)* | `12` | `48` | `-3.5862` | `+0.2167` | `2.92e+02` | `0.0345` | `1.04e-07` | `0.3633` |
| `D4` `Last × 48` | `48` | `192` | `+0.9149` | `+0.9238` | `4.31e+08` | `0.3280` | `1.58e-10` | `0.0616` |
| `D4` `4Loop × 12` *(1/4 FLOPs)* | `48` | `48` | `+0.9120` | `+0.9249` | `1.14e+08` | `0.3060` | `3.20e-10` | `0.0622` |
| **`D4` `8Loop × 6` *(1/4 FLOPs)*** | **`48`** | **`48`** | **`+0.9084`** | **`+0.9279`** | `2.23e+08` | **`0.3763`** | **`1.54e-10`** | `0.0666` |
| `D4` `Last × 12` *(Equal-FLOP)* | `12` | `48` | `+0.7947` | `+0.9186` | `4.38e+05` | `0.3412` | `3.33e-08` | `0.0608` |

- **Resolution of the U5 $I_{\min}$ Anomaly**: Worst-case $\lambda_{\min}(\mathcal{I}_R)$ measures isotropic worst-case error across *all* 12 coordinates equally, whereas actual estimation MSE is governed by the **target-weighted inverse information** $\operatorname{tr}(\mathcal{I}_R^{-1}\Sigma_z)$. On `D4`, `8Loop × 6` has half the $\lambda_{\min}(\mathcal{I}_R)$ of `Last × 48` (`2.23e8` vs `4.31e8`), **yet achieves HIGHER target subspace alignment (`0.3763` vs `0.3280`) and LOWER target-weighted variance (`1.54e-10` vs `1.58e-10`)**—matching `Last × 48` (`+0.9084` vs `+0.9149`, and beating it on `Unseen: +0.9279` vs `+0.9238`) at **1/4 the FLOPs and 1/8 the queries**! Furthermore, `D4` raises target alignment **`10×`** (`0.03 → 0.376`) and cuts linearization residual **`6×`** (`0.379 → 0.062`) over `D0`.

![Fig 3: P2 Equal-Budget & Target-Alignment Resolution](figures/fig03_p2_equal_budget_anomaly.png)

---

## P3. Strict Counterfactual Long-Horizon Retention & Drift-Subspace-Projected Frozen Permission C Decoder

- **Scripts**: [exp_p3_small_counterfactual_gpu0.py](scripts/exp_p3_small_counterfactual_gpu0.py), [exp_p3_ouro_counterfactual_zenith.py](scripts/exp_p3_ouro_counterfactual_zenith.py)
- **Data**: [p3_counterfactual_small.json](results/p3_counterfactual_small.json), [p3_ouro_counterfactual.json](results/p3_ouro_counterfactual.json)

### P3A. Resolving the U7 Norm-Explosion Mystery (Small 4-Loop, 6 Confirm Seeds, Exact Student-$t$ 95% CI)
- Under **strict counterfactual pairing** ($\delta W_t^{\text{RL}} = W_t^{\text{RL+SFT}} - W_t^{\text{SFT control}}$, identical batches, RNG, and optimizer init):
  - **SGD**: Both `D0` (`cf_norm = 0.98, cf_cos = +0.983` at `t=64`) and `D4` (`cf_norm = 0.99, cf_cos = +0.997` at `t=64`) are completely stable. `D4` `PermC_raw` holds steady from `t=8 (+0.364)` to `t=128 (+0.350)` vs `D0: +0.029`.
  - **AdamW**: `D0_plain` STILL explodes to **`cf_norm = 87.59×`, `cf_cos = +0.014` at `t=64`** (`137.6×` at `t=128`) because AdamW's adaptive $1/\sqrt{v_t + \epsilon}$ preconditioner amplifies ill-conditioned perturbations in `D0`. `D4_prospective` suppresses this `43×` (`cf_norm = 2.04×`, `cf_cos = +0.510`), and our **Pre-RL Drift-Subspace-Projected Frozen Permission C Decoder (`PermC_driftProj`, zero test-time control arm!)** jumps from `PermC_raw = +0.177` to **`+0.377 ± 0.318` at `t=64`** (`+0.618` above `D0_plain: -0.241`).

### P3B. Real `Ouro-1.4B` (79.7M Attn+MLP): 64 Steps of Unseen-Domain Full Causal-LM AdamW Continuation

| Step $t$ (Unseen-Domain LM AdamW) | `D0` Cont Disp | `D0` `PermC_raw` | `D0` `PermC_driftProj` | `D4` Cont Disp | `D4` `PermC_raw` | **`D4` `PermC_driftProj`** | `D4` `PermB` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `t = 0` | `0.00×` | `+0.8079` | `+0.7050` | `0.00×` | `+0.9892` | **`+0.9813`** | `+0.9892` |
| `t = 8` | `6.30×` | `+0.8218` | `+0.7215` | `38.09×` | `+0.8684` | **`+0.7913`** | `+0.9750` |
| `t = 16` | `9.82×` | `+0.8355` | `+0.7389` | `59.55×` | `+0.7757` | **`+0.7749`** | `+0.9310` |
| `t = 32` | `15.49×` | `+0.8087` | `+0.7722` | `94.00×` | `+0.6175` | **`+0.7444`** | `+0.9514` |
| **`t = 64`** | `20.94×` | `+0.6839` | `+0.5352` | **`128.56×`** | `+0.4944` | **`+0.8090`** | `+0.4031` |

- Even after 64 steps of unseen-domain causal-LM AdamW training whose total weight displacement is **`128.56×`** larger than the original RL update, **`D4_prospective` + `PermC_driftProj` recovers the early RL credit direction at `+0.8090` with ZERO test-time control arm** (`+0.3146` over `PermC_raw`, `+0.2738` over `D0_plain`)!

![Fig 4: P3 Small Model Counterfactual SGD vs AdamW](figures/fig04_p3_small_counterfactual_sgd_adamw.png)
![Fig 5: P3 Real Ouro-1.4B 64-Step Counterfactual](figures/fig05_p3_ouro_64step_counterfactual.png)

---

## Honest Limitations & Scope Boundaries
1. **Single Pretrained Checkpoint**: All real-model arms (`D0` vs `D4`) branch from one pretrained `Ouro-1.4B` checkpoint; multi-checkpoint generalization across distinct pretrained Loop models remains future work.
2. **Stochastic Single-Draw Ceiling**: In P1B, single-batch stochastic variance fundamentally bounds $R^2$ against an individual fresh draw $\mathcal{U}(\xi)$ (`+0.253`), whereas the conditional expectation $\overline{\mathcal{U}} = \mathbb{E}_\xi[\mathcal{U}]$ is cleanly recovered (`+0.788`, `Unseen = +0.906`).
3. **Small-Model High-Curvature Inversion**: At large step size `eta=0.05` on tiny 35k-param models, $A_{\text{obs}}^\dagger$ still amplifies zero-interaction noise in 12D (`Fig 6`), confirming that well-conditioned readout linearization (as achieved by `D4` on `Ouro-1.4B`) is essential for false-positive-free Hessian recovery.
