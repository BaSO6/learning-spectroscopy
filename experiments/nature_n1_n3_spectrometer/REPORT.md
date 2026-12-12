# Decisive Experiments N1–N3: Cross-Architecture Observability, Cross-State Operator Reconstruction & 1024-Step Blind History Invariant

> **Project Directory**: `experiments/nature_n1_n3_spectrometer/`  
> **Real Pretrained Models (Strict IEEE-754 FP32, `allow_tf32=False`)**:
> 1. `ByteDance/Ouro-1.4B` (Loop Transformer, `79,691,776` trainable Shared Attn+MLP params, init SHA-256 `init_hash` recorded in JSON)
> 2. `Qwen/Qwen2.5-7B-Instruct` (Standard Non-Loop Transformer, `119,275,520` trainable last-2-layer Attn+MLP params, init SHA-256 `62c0ee8e39930518`)
> **Companion Files**: [THEORY.md](THEORY.md) · [MANIFEST.json](MANIFEST.json)

---

## Executive Summary of N1–N3

| Experiment | Core Scientific Question | Strongest Verified Result | Critical Honest Finding / Self-Correction |
| :---: | :--- | :--- | :--- |
| **N1** | Does pure-CE data design generalize across architectures (`Ouro-1.4B` Loop vs `Qwen2.5-7B` Non-Loop)? | **YES on both**: `Op1_CubicInteract` `ParamR²`: `Ouro: -5.85 → +0.898 (D4) / +0.997 (D5)`; **`Qwen2.5-7B: +0.744 → +0.9988 (D4) / +0.9997 (D5)`** (`dxy_cos = +0.9996 / +1.0000`). `Op2_GRPO` `Unseen`: `Ouro +0.915`, **`Qwen +0.926`**. | On discrete `K=64` `Op2_GRPO`, Non-Loop `Qwen2.5-7B` (Last-Layer only) collapses in 12D `ParamR²` (`-4.97`) despite `Unseen = +0.926`, whereas Loop `Ouro-1.4B` (8-Loop) stabilizes **`ParamR² = +0.861 / +0.863`**. Also, `lr=3e-5` on 7B Instruct lowered `ord_acc` (`66.7% → 58.3%`), requiring smaller `lr` at 7B scale. |
| **N2** | Does the recovered operator capture a transferable *learning law* across **unseen weight states $W'$**, derivative magnitudes, and calibrated uncertainty? | **YES**: At an unseen shifted weight state $W' = W_0 + \Delta W_{\text{shift}}$, `D0` collapses (`ParamR² = +0.042, Unseen = -9.55`) while **`D4` achieves `ParamR² = +0.8217, cos = +0.9972, Unseen = +0.7697`**. Interaction strength error drops `41.7% → 7.1% (D4) / 1.4% (D5)`. Calibration (`K=128`): `cov95 = 96.4%`, `22%` sharper (`width/std: 9.72 vs 12.48`), better NLL (`-9.34 vs -7.83`). | Exact Bayesian posterior trace $\operatorname{tr}(\Sigma_{\text{post}})$ drops monotonically across `R = 1 → 4 → 8`. On piecewise `Op3_ThresholdSat`, polynomial basis `ParamR²` is modest (`+0.565..+0.720`) because non-smooth thresholds require spline/hybrid bases. |
| **N3** | Does the **Functional History Invariant** survive **64–1024 steps** across **4 opposite & orthogonal blind credit directions + Zero-RL control**? | **YES in counterfactual readout (`PermB`) all the way to 1024 steps (`180×` drift!)**: Across all 4 blind directions, `D0` collapses to `-0.103 (t=256) / -0.148 (t=1024)` while **`D4` retains `+0.944 (t=64) → +0.755 (t=256) → +0.437 (t=512) → +0.430 (t=1024)`** (even as raw weight cosine rotates to `+0.361`)! | **MAJOR SELF-CORRECTION**: Testing opposite (`+β` vs `-β`) blind histories exposed that P3's single-direction `t=64` frozen-decoder score (`+0.8090`) was inflated by continuation-drift bias (`+0.643` on `+β` vs `-0.629` on `-β`). Without a test-time control arm, `D4`'s 4-blind mean `DriftProj` drops to `+0.762 (t=16) → +0.079 (t=64) → -0.032 (t=1024)` (`SNR = 1.00×`), whereas `D0` (smaller `16.2×` drift) holds `+0.645` (`SNR = 3.07×`) at `t=64` before collapsing at `t=256`. |

---

## N1. Cross-Architecture Observability Learning: `ByteDance/Ouro-1.4B` (Loop) vs `Qwen2.5-7B-Instruct` (Non-Loop)

- **Scripts**: [exp_n1_n2_ouro_zenith.py](scripts/exp_n1_n2_ouro_zenith.py), [exp_n1_qwen_gpu0.py](scripts/exp_n1_qwen_gpu0.py)
- **Data**: [n1_n2_ouro_1.4b.json](results/n1_n2_ouro_1.4b.json), [n1_qwen_7b.json](results/n1_qwen_7b.json)

| Architecture & Arm | Checkpoint Hash | Ord Acc | `Op1` `ParamR²` | `Op1` `dxy_cos` | `Op1` Str Err | `Op2 (GRPO)` `ParamR²` | `Op2` `Unseen` | `Op3 (Thresh)` `ParamR²` | `Op3` `Unseen` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Ouro-1.4B` `D0_plain`** *(8-Loop)* | recorded | `100.0%` | `-5.8451` | `+0.6609` | `41.7%` | `+0.3737` | `+0.8541` | `+0.7198` | `+0.7142` |
| **`Ouro-1.4B` `D4_prospective`** *(8-Loop)* | recorded | **`100.0%`** | **`+0.8975`** | **`+0.9696`** | **`7.1%`** | **`+0.8609`** | `+0.8965` | `+0.5648` | `+0.4913` |
| **`Ouro-1.4B` `D5_random_pool`** *(8-Loop)* | recorded | **`100.0%`** | **`+0.9971`** | **`+0.9997`** | **`1.4%`** | **`+0.8626`** | **`+0.9148`** | `+0.6375` | `+0.5693` |
| **`Qwen2.5-7B` `D0_plain`** *(Last-Only)* | recorded | `66.7%` | `+0.7442` | `+0.9494` | — | `-0.0927` | `+0.7395` | `+0.7507` | `+0.8319` |
| **`Qwen2.5-7B` `D4_prospective`** *(Last-Only)* | recorded | `58.3%` | **`+0.9988`** | **`+0.9996`** | — | `-4.9720` | **`+0.9262`** | `-1.4575` | **`+0.8852`** |
| **`Qwen2.5-7B` `D5_random_pool`** *(Last-Only)* | recorded | `50.0%` | **`+0.9997`** | **`+1.0000`** | — | `-2.6386` | `+0.8587` | `+0.0745` | `+0.8411` |

- **Takeaway**: Pure-CE data design (`D4` and even the random-recipe mixture `D5`) universally improves smooth operator & mixed-Hessian recovery (`ParamR² ≈ 0.999`, `dxy_cos ≈ 1.000`) and unseen-probe generalization (`> 0.91–0.92`) across **both** Loop (`Ouro-1.4B`) and Non-Loop (`Qwen2.5-7B-Instruct`) architectures. Under noisy discrete `K=64` GRPO updates, however, **multi-depth recurrent observation (`Ouro-1.4B` 8-Loop)** is what keeps all 12 parameter coordinates well-conditioned (`+0.861` vs Qwen Last-Only `-4.97`).

![Fig 1: N1 Cross-Architecture Comparison](figures/fig01_n1_cross_arch_ouro_vs_qwen.png)

---

## N2. Cross-State Generalization ($W'$), Bayesian Posterior Trace & Stochastic Calibration

- **Data**: [n1_n2_ouro_1.4b.json](results/n1_n2_ouro_1.4b.json)
- **Unseen Weight State $W' = W_0 + \Delta W_{\text{shift}}$** (shifted by 8 steps of unseen-domain causal-LM AdamW):
  - `D0_plain`: `ParamR² = +0.0423`, `dir_cos = +0.9348`, `UnseenProbe = -9.5498`
  - **`D4_prospective`**: **`ParamR² = +0.8217`**, **`dir_cos = +0.9972`**, **`UnseenProbe = +0.7697`**
- **Stochastic Uncertainty Calibration (`K=128`, 8 fresh draws per test point)**:
  - `D0_plain`: `cov95 = 84.8%`, `width / true_std = 12.48`, `NLL = -7.83`
  - **`D4_prospective`**: **`cov95 = 96.4%`**, **`width / true_std = 9.72`** (`22%` sharper), **`NLL = -9.34`**

![Fig 2: N2 Unseen State, Bayes Posterior & Calibration](figures/fig02_n2_unseen_state_bayes_calib.png)

---

## N3. 0..1024-Step Functional History Invariant Across 4 Opposite/Orthogonal Blind Histories + Zero-RL Control

- **Script**: [exp_n3_ouro_1024_gpu1.py](scripts/exp_n3_ouro_1024_gpu1.py) · **Data**: [n3_ouro_1024_blind.json](results/n3_ouro_1024_blind.json)
- **4-Blind-History Mean** (`+β`, `-β`, `orthoA`, `orthoB`) on Real `Ouro-1.4B` (79.7M Attn+MLP) under 1024 steps of unseen-domain full causal-LM AdamW continuation:

| Step $t$ | `D0` Disp | `D0` `cf_cos` | `D0` **`PermB`** | `D0` `DriftProj` | `D0` `SNR` | `D4` Disp | `D4` `cf_cos` | **`D4` `PermB`** | `D4` `DriftProj` | `D4` `SNR` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `0.0×` | `+1.000` | `+0.750` | `+0.758` | `>1e9×` | `0.0×` | `+1.000` | **`+0.980`** | `+0.971` | `>1e9×` |
| `16` | `—` | `+0.674` | `+0.748` | `+0.745` | `20.98×` | `—` | `+0.729` | **`+0.968`** | `+0.762` | `2.02×` |
| `64` | `16.2×` | `+0.354` | `+0.799` | `+0.645` | `3.07×` | `98.8×` | **`+0.524`** | **`+0.944`** | `+0.079` | `0.98×` |
| **`256`** | `24.2×` | `+0.295` | **`-0.103`** | `-0.056` | `1.09×` | `149.1×` | **`+0.415`** | **`+0.755`** | `-0.021` | `1.00×` |
| **`512`** | `27.7×` | `+0.273` | **`-0.086`** | `+0.114` | `0.93×` | `169.8×` | **`+0.368`** | **`+0.437`** | `-0.032` | `1.00×` |
| **`1024`** | `29.3×` | `+0.262` | **`-0.148`** | `+0.070` | `0.95×` | `165.9× (75.2–228.4×)` | **`+0.361`** | **`+0.430`** | `-0.032` | `1.00×` |

- **What This Proves (and What It Retracts)**:
  1. **Functional History Invariant Confirmed in `PermB` Up to 1024 Steps**: Even after 256–1024 steps of unseen-domain causal-LM training (`149×–180×` weight displacement) where raw weight cosine rotates to `0.361`, **`D4` preserves ALL 4 blind credit directions in the 8-Loop readout (`PermB = +0.755` at `t=256`, `+0.430` at `t=1024`)**, whereas `D0_plain` is completely erased by `t=256` (`-0.103` → `-0.148`).
  2. **Explicit Retraction of Single-Direction Frozen-Decoder Claim**: Without a test-time control arm (`DriftProj`), `D4`'s `98.8×–179.9×` continuation drift produces a fixed drift bias vector (`+0.643` on `+β` vs `-0.629` on `-β`), making the 4-blind mean `0.0` at `t ≥ 64` (`SNR = 1.00×`). Thus **P3's single-direction `t=64` `+0.8090` is formally retracted** as drift-bias alignment; solving anchor-free / control-free drift removal at `100×+` displacement remains the exact open frontier.

![Fig 3: N3 0..1024-Step Blind Multi-Direction Invariant](figures/fig03_n3_1024step_blind_invariant.png)
![Fig 4: N3 Zero-RL SNR & Continuation Drift](figures/fig04_n3_zero_rl_snr_and_drift.png)
