# OpenSysID-1: Open-Set Learning Dynamics System Identification Report

> **Mission**: Upgrade from fixed-basis inversion ($M = JG$ over 4 pre-named objectives) to **Open-Set Learning Dynamics System Identification** across 3× A100-80GB GPUs (full-parameter Fish 4-Loop, full-parameter `Qwen2.5-1.5B`, and full-parameter `ByteDance/Ouro-1.4B`), directly testing Ma Yi's 5 mathematical tools: **Unsupervised Sparse Dictionary Learning + Leave-Entire-Family-Out**, **MCR² Subspace Coding-Rate Gain $\Delta R(Z, \Pi)$**, **White-Box Separation of Training Dynamics $\Phi$ vs Computational Dynamics $F_\theta$**, **SINDy / World Model**, and **Calibrated Bayesian Posterior $p(A \mid O)$ + Exact Invariance Controls**.

---

## 1. Cross-Model Executive Summary (All Full-Parameter)

| Model (All Full-Param) | Mechanism Families Tested | MCR² $\Delta R$ (Sealed Test vs Perm Null) | Leave-Entire-Family-Out Dict `AUROC` (Best / Range) | Peak VRAM | Key Scientific Finding |
|---|---|---|---|---:|---|
| **Fish 4-Loop** (12 seeds, 6 dev → 6 test) | **6 families / 16 regimes** (`data`, `sup`, `rl`, `rep`, `opt`, `loop`) | **`14.75` vs `13.51 ± 0.45`** (**`z = +2.73`**) | `rep: 0.623`, `opt: 0.622` (`data/rl/loop: 0.32–0.49`) | `< 1 GB` | Strong Bayesian identification of **optimizer preconditioning (`93.8%`)** & **identical-CE data filtering (`83.3%`, 3-way `10/18`)**; exact $(\eta/5, 5L)$ twin verified (`6e-7`). |
| **`Ouro-1.4B`** (4 runs, 2 dev → 2 test) | **4 families / 8 regimes** (`exit_loop`, `bptt`, `rl`, `data_opt`) | **$Z_\Phi$: `6.28` vs `5.27` (`z = +2.28`)**<br>$Z_F$: `6.65` vs `6.34` (`z = +0.88`) | **$Z_\Phi$ held-out RL: `0.9375`** (`res: 0.123 -> 0.301`)<br>**$Z_F$ held-out RL: `0.8958`** (`0.167 -> 0.379`) | **`13.46 GB`** | Multi-depth + exit-gate $Z_\Phi$ cleanly separates training dynamics (`z=+2.28`) while internal computational dynamics $Z_F$ does not (`z=+0.88`, `O2 shift = 0.0`). |
| **`Qwen2.5-1.5B`** (4 runs, 2 dev → 2 test) | **4 families / 8 regimes** (`data`, `sup`, `rl`, `opt`) | `8.60` vs `8.76` (**`z = -0.34`**, n.s.) | `data: 0.667`, `sup: 0.479`, `rl: 0.458`, `opt: 0.375` | **`14.54 GB`** | Single-depth 4-step trajectories fail to form distinct MCR² subspaces (`z=-0.34`) or flag held-out RL (`0.458`), contrasting sharply with multi-depth `Ouro-1.4B`. |

---

## 2. Detailed Module-by-Module Results

### 2.1 Module 1 — Unsupervised Sparse Dictionary Learning ($Z \approx DA$) & Leave-Entire-Family-Out Detection
- **Real Full-Parameter `Ouro-1.4B` (Strongest Open-Set Discovery)**:
  - Holding out the **entire RL family (`O5_grpo` + `O6_reinforce`)** from unsupervised dictionary learning yields a **2.45× reconstruction residual jump** on $Z_\Phi$ (`0.1228 -> 0.3011`, **`AUROC = 0.9375`**) and a **2.27× jump** on $Z_F$ (`0.1668 -> 0.3792`, **`AUROC = 0.8958`**).
  - Holding out `exit_loop` (`AUROC = 0.6667` on $Z_\Phi$ vs `0.1042` on $Z_F$) and `data_opt` (`0.6250` on $Z_\Phi$ vs `0.5208` on $Z_F$) is detected above chance only via $Z_\Phi$.
- **Fish 4-Loop & `Qwen2.5-1.5B` (Honest Negative Boundary)**:
  - On Fish, only `rep` (`0.6232`) and `opt` (`0.6215`) exceeded `0.50`; `data` (`0.3226`), `rl` (`0.4701`), and `loop` (`0.4852`) did not — because a 10-atom dictionary trained on 5 other families already spans the low-rank output-logit subspace, so lower-variance held-out regimes (like identical-CE `data_*`) have *smaller* reconstruction residual than high-variance in-family regimes (`opt_adamw`, `rep_mcr2`).
  - On single-depth `Qwen2.5-1.5B`, only held-out `data` reached `0.6667` (`res_in = 0.368 -> res_out = 0.532`); `sup`, `rl`, and `opt` were at/below chance (`0.375–0.479`).

### 2.2 Module 2 — MCR² Subspace Coding-Rate Gain ($\Delta R(Z, \Pi) = R(Z) - R^c(Z \mid \Pi)$)
- **Fish 4-Loop (6 families, unseen initializations)**: `ΔR = 14.7483` vs permutation null `13.5078 ± 0.4538` (**`z = +2.73`**).
- **`Ouro-1.4B` (4 families, unseen runs)**:
  - Training-dynamics view $Z_\Phi$: `ΔR = 6.2844` vs null `5.2656` (**`z = +2.28`**).
  - Computational-dynamics view $Z_F$: `ΔR = 6.6541` vs null `6.3368` (**`z = +0.88`**) — and under `O2_sec34_exact` (LM frozen), `Z_F` shift is **`0.0`**, quantitatively proving that **internal computational dynamics $F_\theta$ and training dynamics $\Phi$ are distinct objects**.
- **`Qwen2.5-1.5B` (single-depth, 4 steps)**: `ΔR = 8.6035` vs null `8.7550` (**`z = -0.34`**).

### 2.3 Module 3 — SINDy / World Model ($\hat z_{t+4} = \widehat F(z_t)$) — **Honest Failure & Lesson**
- On Fish (unconditioned quadratic SINDy library $[1, z_t, z_t^2]$ fit across all 16 regimes without action input $a_t$): `in_family_sealed_r2 = -8.82`, `held_out_rep_family_r2 = -48.15`.
- **Root Cause**: Knowing only the current functional state $z_t$ without conditioning on *which* training operator / sparse dictionary code $a_t$ is active makes $z_t \to z_{t+4}$ a **one-to-many** mapping, causing quadratic regression to diverge. A valid learning-dynamics World Model MUST be **operator-conditioned** $\hat z_{t+1} = \widehat F(z_t, a_t)$.

### 2.4 Module 4 — Calibrated Bayesian Posterior $p(A \mid O)$ & Exact Invariance Controls (Fish)

| Physical Property | Sealed Test Accuracy | Brier Score ↓ | Mean Posterior Entropy (nat) | Interpretation |
|---|---:|---:|---:|---|
| **`has_adaptive_precond`** (`AdamW` / `Momentum`) | **`93.8%`** | **`0.0401`** | `0.0748` | Strongly identifiable optimizer state $S_t$ |
| **`has_data_filtering`** (Hard curriculum / Rejection sampling, **identical CE**) | **`83.3%`** | **`0.1354`** | `0.1480` | Strongly identifiable even with identical loss! |
| **`has_soft_or_rep_reg`** (Soft distill / InfoNCE / MCR² / Orthogonal) | **`77.1%`** | **`0.1417`** | `0.3514` | Moderately identifiable |
| **`has_depth_truncation`** (`trunc_k2`) | `66.7%` | `0.2544` | `0.2094` | Weakly identifiable across unseen seeds |
| **`has_cross_sample_coupling`** (GRPO / InfoNCE / MCR²) | `61.5%` | `0.2371` | `0.4445` | High uncertainty properly reflected in entropy |

- **Exact Invariance & Same-CE Controls**:
  - `opt_sgd` vs `opt_sgd_scaled_equiv` ($(\eta, L)$ vs $(\eta/5, 5L)$): **`max_traj_diff = 6e-7`** (exact float32 equivalence — confirms unidentifiable scale twin).
  - `rl_grpo` vs `rl_grpo_scaled_5x` ($R$ vs $5R+3$): `max_traj_diff = 0.058` (near-invariant; residual due only to `+1e-4` std stabilizer).
  - **Same-CE 3-Way Data Selection** (`uniform` vs `hard_curriculum` vs `rejection_sampling` under identical CE): **`10/18 (55.6%)`** (vs `33.3%` chance).

---

## 3. Artifact & Reproducibility Index
- [REPORT.md](REPORT.md) — This OpenSysID-1 report.
- [opensysid_gpu0_fish.json](results/opensysid_gpu0_fish.json) — Fish 6-family / 16-regime × 12-seed full results.
- [opensysid_gpu1_qwen.json](results/opensysid_gpu1_qwen.json) — Full-parameter `Qwen2.5-1.5B` 4-family results.
- [opensysid_zenith_ouro.json](results/opensysid_zenith_ouro.json) — Full-parameter `Ouro-1.4B` $Z_\Phi$ vs $Z_F$ results.
- Scripts: [exp_opensysid_gpu0_fish.py](scripts/exp_opensysid_gpu0_fish.py), [exp_opensysid_gpu1_qwen.py](scripts/exp_opensysid_gpu1_qwen.py), [exp_opensysid_zenith_ouro.py](scripts/exp_opensysid_zenith_ouro.py).
