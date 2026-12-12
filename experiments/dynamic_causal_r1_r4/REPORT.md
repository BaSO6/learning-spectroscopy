# Dynamic Causal Observability, Exact Non-Taylor Four-Corner Decomposition, and Free-Evolving Coupled Dynamics (R1–R4 Report)

This report presents the four decisive experiments (**R1–R4**) executed in strict IEEE-754 FP32 (`allow_tf32=False`) across **real `ByteDance/Ouro-1.4B`** (79.7M shared Attn+MLP trainable parameters on Zenith 1× A100-80GB) and **multi-seed `Shared 4-Loop` Transformers** (Huawei 2× A100-80GB, exact Student-$t$ 95% CIs, $\text{df}=5$, $t_{0.975,5}=2.5706$).

Mathematical derivations are given in [THEORY.md](THEORY.md). All raw outputs are preserved in `results/`.

---

## Executive Acceptance Summary

| Exp | Scientific Question | Primary Real `Ouro-1.4B` Result | Multi-Seed `Shared 4-Loop` Confirmation | Status & Honest Assessment |
| :--- | :--- | :--- | :--- | :--- |
| **R1** | Full $3 \times 3$ cross-observability matrix (fixed source update $i$ applied to receiver $j$, matched RMS) | **Receiver `D4` is the ONLY universally well-conditioned receiver** (`0.9723`, `0.9427`, `0.9215`; min `0.9215`). Receiver `D5` collapses on `D4`/`D5` sources (`0.6051` / `0.5475`). Receiver `D0` fails on its own `D0` source (`0.6840`). | 6 seeds (`t`-95% CI): `D4` receiver achieves `0.993±0.010`, `0.996±0.006`, `0.991±0.021`; `D0->D0` drops to `0.902±0.203`; `D5->D5` drops to `0.957±0.068`. | **Decisively Resolved** — disproves both naive "diagonal-only matching" and "D5 random pool is universally best"; establishes `D4` as universal receiver conditioning. |
| **R2** | Exact non-Taylor identity $I_f = I_{\text{learning}} + I_{\text{readout}}$ on real evolved AdamW states + Zero-$I_{\mathcal{U}}$ negative control + black-box inversion | **Identity error = `0.00e+00`** on all 4 arms/controls. Zero-$I_{\mathcal{U}}$ control: $\|I_{\text{learn}}\|=0.0000$ exact while $\|I_{\text{read}}\|=9.17$ (`D0`) vs `3.43` (`D4`, **2.67× smaller**). Interactive AdamW: `D4` cuts readout-curvature energy share **2.04×** (`7.91% → 3.88%`). **Black-box linear-$J_0$ limit**: `cos = 0.659` (`D0`), `0.585` (`D4`). | 6 seeds (`t`-95% CI): Identity error = `0.00e+00`; black-box `dir_cos = 0.803±0.073` (`D0`) vs `0.871±0.060` (`D4`). | **Exact Identity & Neg-Ctrl Proven; Black-Box Limit Honestly Exposed** — large real AdamW steps rotate updates out of static $Q_0$ via $(v_t+\epsilon)^{-1/2}$, bounding naive linear-$J_0$ black-box inversion below `0.90` and motivating R3–R4. |
| **R3** | Dynamic-gradient operator inversion $G(W_t, D_t) a(W_t, D_t, H_t)$ as weights evolve | **Dynamic step `Param R² = +0.9985`**, `dir_cos = +0.9998`, even when static $Q_0$ subspace coverage drops to **67.55%** (mean `95.82%`). | Confirmed jointly inside R4 12-seed free-evolving dynamics (`β̂ = 0.7000 ± 0.0000` exact). | **Passed (>0.80 target by +0.1985)** — live dynamic gradients cleanly overcome static $Q_0$ drift on real 79.7M `Ouro-1.4B`. |
| **R4** | True free-evolving coupled weight + momentum dynamics ($S_{t+1} = \mathcal{T}(S_t, D_t)$, **zero teacher forcing**) | **16-step `Ouro-1.4B`**: $\hat{\beta}=0.65$ (true `0.65`). At $t=16$: Unseen-probe **`FreeNL R² = +0.9897`** vs `Linear = -0.5076`, `NoHist = -3.3043`, `Persistence = -9.1853`; Parameter trajectory **`FreeNL R² = +0.9886`**. | **32-step Confirm (6 seeds)**: $\hat{\beta}=0.70$ exact. At $t=32$: **`FreeNL R² = +0.9990 ± 0.0011`** vs `Linear = -3.51 ± 6.91`, `NoHist = -0.11 ± 0.89`, `Persistence = -0.97 ± 2.00`. Evolved $t=16$ unseen-input 4-corner interaction **`cos = 0.999998 ± 3.1e-6`**. | **Decisively Passed** — autonomous closed-loop simulator tracks both weights and optimizer momentum with zero resets and predicts unseen-input counterfactual interactions at evolved states. |

---

## 1. R1: Full $3 \times 3$ Cross-Observability Matrix

**Source files**: `results/r1_r2_ouro.json`, `results/r1_r2_small.json`  
**Figure**: ![R1 3x3 Cross-Observability Matrix](figures/fig01_r1_3x3_cross_observability.png)

To decouple *update-source geometry* ($i$) from *receiver-readout geometry* ($j$), we applied identical, RMS-matched parameter updates generated from Source $i$'s orthonormal gradient basis $Q_{\text{src}}^{(i)}$ onto Receiver $j$'s weights $W^{(j)}$ for all 9 pairs $(i, j) \in \{D_0, D_4, D_5\}^2$.

### Real `Ouro-1.4B` (79.7M Trainable Parameters) — `Param R²` / `Rel. L2 Error` / $\sigma_{\min}(A)$

| Update Source $i$ \ Receiver $j$ | Receiver `D0_plain` | Receiver `D4_prospective` | Receiver `D5_random_pool` |
| :--- | :---: | :---: | :---: |
| **Source `D0_plain`** | `0.6840` (`39.5%`, $\sigma_{\min}=33.11$) | **`0.9723`** (`11.6%`, $\sigma_{\min}=10.14$) | `0.9693` (`11.6%`, $\sigma_{\min}=4.25$) |
| **Source `D4_prospective`** | **`0.9942`** (`6.2%`, $\sigma_{\min}=31.14$) | **`0.9427`** (`20.8%`, $\sigma_{\min}=24.91$) | `0.6051` (`49.9%`, $\sigma_{\min}=4.51$) |
| **Source `D5_random_pool`** | `0.9307` (`29.4%`, $\sigma_{\min}=36.66$) | **`0.9215`** (`24.8%`, $\sigma_{\min}=11.31$) | `0.5475` (`62.6%`, $\sigma_{\min}=9.97$) |
| **Column Minimum (Worst-Case Receiver)** | `0.6840` | **`0.9215`** | `0.5475` |

### Key Scientific Finding (R1)
1. **Neither diagonal-only matching nor "D5 random data is universally superior" holds.** On real `Ouro-1.4B`, Receiver `D5` collapses severely when reading updates from `D4` (`0.6051`, `49.9%` error) or even its own `D5` source (`0.5475`, `62.6%` error) due to small cross-Jacobian singular values ($\sigma_{\min} = 4.25\text{–}9.97$).
2. **`D4_prospective` is the only universally well-conditioned receiver**, maintaining `Param R² > 0.92` across all three update sources (`0.9723`, `0.9427`, `0.9215`).
3. **6-seed `Shared 4-Loop` confirmation** mirrors the exact same qualitative pattern: `D4` achieves `0.993±0.010`, `0.996±0.006`, `0.991±0.021` across all 3 sources, while `D0->D0` (`0.902±0.203`) and `D5->D5` (`0.957±0.068`) exhibit the largest degradation and variance.

---

## 2. R2: Exact Non-Taylor Four-Corner Decomposition on Real AdamW States

**Source files**: `results/r1_r2_ouro.json`, `results/r1_r2_small.json`  
**Figure**: ![R2 Exact Four-Corner Decomposition on Real AdamW States](figures/fig02_r2_exact_four_corner_adamw.png)

We tested the exact identity $I_f = I_{\text{learning}} + I_{\text{readout}}$ (Theorem 1.2 in [THEORY.md](THEORY.md)) on **real evolved AdamW states** $(W_t, m_t, v_t)$ of `Ouro-1.4B`, comparing an **exact Zero-Interaction negative control** ($I_{\mathcal{U}} \equiv 0$) against an **interactive real AdamW operator** ($I_{\mathcal{U}} \neq 0$).

### Real `Ouro-1.4B` AdamW Results

| Arm & Condition | Identity Err | $\|I_f\|$ | $\|I_{\text{learning}}\|$ | $\|I_{\text{readout}}\|$ | Learn / Read Share | Black-Box `dir_cos` / `magErr` (or Neg-Ctrl Ratio) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`D0_plain` — Zero-$I_{\mathcal{U}}$ Neg Ctrl** | **`0.00e+00`** | `9.1687` | **`0.0000`** | `9.1687` | `0.00% / 100.0%` | Neg-ctrl ratio = `3.44%` |
| **`D4_prospective` — Zero-$I_{\mathcal{U}}$ Neg Ctrl** | **`0.00e+00`** | `3.4316` | **`0.0000`** | `3.4316` | `0.00% / 100.0%` | Neg-ctrl ratio = `7.90%` |
| **`D0_plain` — Interactive Real AdamW** | **`0.00e+00`** | `28.5984` | `33.1325` | `9.7077` | `92.09% / 7.91%` | `cos = 0.6589`, `magErr = 11.7%` |
| **`D4_prospective` — Interactive Real AdamW** | **`0.00e+00`** | `27.1258` | `23.0195` | `4.6246` | **`96.12% / 3.88%`** | `cos = 0.5850`, `magErr = 51.9%` |

### Key Scientific Findings & Honest Boundary (R2)
1. **Exactness without Taylor approximation**: $I_f = I_{\text{learning}} + I_{\text{readout}}$ holds to **`0.00e+00`** machine precision on all real `Ouro-1.4B` AdamW states and all 6 seeds of `Shared 4-Loop`.
2. **Zero-Interaction negative control exposes naive output-only fallacy**: Even when $I_{\mathcal{U}} \equiv 0$, raw four-corner output differences remain huge (`||I_f|| = 9.17` on `D0`, `3.43` on `D4`) purely due to readout curvature $I_{\text{readout}}$. `D4_prospective` suppresses this parasitic readout curvature by **2.67×** in the negative control and cuts readout-curvature energy share by **2.04×** (`7.91% → 3.88%`) under interactive real AdamW updates.
3. **White-box verification vs. Black-box linear-$J_0$ limit**: While white-box evaluation of $f(W_t + U_{\text{add}})$ isolates $I_{\text{learning}}$ exactly, **black-box inversion using only a static linear Jacobian $J_0$ and static basis $Q_0$ is bounded at `cos = 0.585–0.659` on `Ouro-1.4B` (and `0.803±0.073` / `0.871±0.060` on `Shared 4-Loop`)** under large real AdamW steps. This happens because AdamW's adaptive preconditioning $(v_t + \epsilon)^{-1/2}$ rotates $I_{\mathcal{U}}$ outside the static gradient span $Q_0$ and finite-step Jacobian drift makes $\int_0^1 J_f(W_t + U_{\text{add}} + \tau I_{\mathcal{U}})\,d\tau \neq J_0$. This directly motivates **R3** and **R4**.

---

## 3. R3: Dynamic-Gradient Operator Inversion on Real `Ouro-1.4B`

**Source file**: `results/r3_r4_dynamic_ouro.json`  
**Figure**: ![R3 Dynamic-Gradient Inversion on Real Ouro-1.4B](figures/fig03_r3_dynamic_gradient_ouro.png)

Replacing the static gradient basis $G_0$ with live dynamic gradients $G(W_t, D_t)$ recomputed at each evolved weight state $W_t$ of `Ouro-1.4B` (79.7M trainable parameters):
- **Dynamic-step unseen parameter projection `R²`**: **`+0.9985`** (far exceeding the `0.80` target)
- **Dynamic-step direction cosine**: **`+0.9998`**
- **Static $Q_0$ subspace energy coverage**: mean **`95.82%`**, dropping to **`67.55%`** at evolved steps where gradients rotate substantially away from $Q_0$. Even during these high-drift steps, live dynamic-gradient inversion tracks the parameter update with near-exact fidelity.

---

## 4. R4: True Free-Evolving Coupled Weight + Optimizer Dynamics (Zero Teacher Forcing)

**Source files**: `results/r3_r4_dynamic_ouro.json`, `results/r4_free_dynamics_small.json`  
**Figures**:
- ![R4 Real Ouro-1.4B 16-Step Free Coupled Dynamics](figures/fig04_r4_free_dynamics_ouro_16step.png)
- ![R4 Shared 4-Loop 32-Step Free Coupled Dynamics](figures/fig05_r4_free_dynamics_small_32step.png)

Both the real system $S_{t+1} = \mathcal{T}_{\text{true}}(S_t, D_t)$ and the learned autonomous simulator $\hat{S}_{t+1} = \widehat{\mathcal{T}}(\hat{S}_t, D_t)$ evolve their own coupled weight and momentum states $(W_t, m_t)$ and recompute their own live gradients $G(\hat{W}_t, D_t)$ at every step with **zero teacher forcing**.

### A. Real `Ouro-1.4B` (79.7M, 16-Step Autonomous Rollout; $\hat{\beta} = 0.65$ vs True `0.65`)

| Rollout Step $t$ | Unseen Probe: `FreeNL` | Unseen Probe: `Linear` | Unseen Probe: `NoHist` | Unseen Probe: `Persistence` | Param Traj: `FreeNL` | Param Traj: `Linear` | Param Traj: `NoHist` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`t = 1`** | **`+0.9958`** | `+0.9404` | `+0.9958` | `-4.8362` | **`+0.9987`** | `+0.9827` | `+0.9987` |
| **`t = 4`** | **`+0.9951`** | `+0.9339` | `-0.9611` | `-5.3355` | **`+0.9971`** | `+0.9586` | `-0.1402` |
| **`t = 8`** | **`+0.9566`** | `-7.2087` | `-6.9491` | `-43.7279` | **`+0.9836`** | `-1.5263` | `-2.2693` |
| **`t = 16`** | **`+0.9897`** | `-0.5076` | `-3.3043` | `-9.1853` | **`+0.9886`** | `-0.2049` | `-4.2801` |

### B. `Shared 4-Loop` 12-Seed Split (6 Confirm Seeds, 32-Step Autonomous Rollout, Exact Student-$t$ 95% CI)

| Rollout Step $t$ | `FreeNL` (Confirm 6 Seeds) | `Linear` Baseline | `No-History` Baseline | `Persistence` Baseline |
| :---: | :---: | :---: | :---: | :---: |
| **`t = 1`** | **`+0.9999 ± 0.0001`** | `+0.8349 ± 0.0809` | `+0.9999 ± 0.0001` | `-0.7945 ± 0.9824` |
| **`t = 4`** | **`+0.9997 ± 0.0004`** | `+0.1801 ± 0.7130` | `+0.4678 ± 0.2467` | `-0.8066 ± 0.7918` |
| **`t = 8`** | **`+0.9995 ± 0.0008`** | `-0.6163 ± 1.5284` | `+0.0705 ± 0.8357` | `-1.1586 ± 2.0720` |
| **`t = 16`** | **`+0.9992 ± 0.0013`** | `-1.9678 ± 5.7313` | `+0.2647 ± 0.3142` | `-0.4187 ± 0.4740` |
| **`t = 32`** | **`+0.9990 ± 0.0011`** | `-3.5102 ± 6.9118` | `-0.1068 ± 0.8921` | `-0.9714 ± 2.0004` |

- **Exact optimizer state recovery**: $\hat{\beta} = 0.7000 \pm 0.0000$ across all 12/12 seeds (6 dev + 6 confirm).
- **Evolved-state counterfactual generalization ($t=16$)**: Querying the autonomous simulator at its own evolved state $(\hat{W}_{16}, \hat{m}_{16})$ on an unseen four-corner perturbation predicts the true interaction at $(W_{16}, m_{16})$ with direction cosine **`0.999998 ± 3.1e-6`** (confirm 6 seeds) and **`1.000000 ± 2.4e-7`** (dev 6 seeds).

---

## 5. Honest Limitations & Scope Boundaries

1. **R2 Black-Box AdamW Inversion**: Under large real AdamW steps, static linear-$J_0$ black-box inversion of $I_{\mathcal{U}}$ from $I_f$ achieves `cos = 0.585–0.659` on `Ouro-1.4B` (vs `0.803–0.871` on `Shared 4-Loop`). Achieving `cos > 0.90` black-box on real AdamW requires either tracking the adaptive preconditioner $v_t$ explicitly (as in R4's coupled optimizer state) or multi-point curvature-corrected Jacobians.
2. **R3/R4 Structural Scope**: R3 and R4 assume the update lies in the span of live per-attribute gradients $G(W_t, D_t)$ combined through an unknown nonlinear coefficient law $a(u_t, s_t)$ and momentum $\beta$. Extending this to fully arbitrary coordinate-wise adaptive optimizers (unknown $v_t$ dynamics) or non-differentiable discrete RL rollout sampling remains an open direction for future work.
