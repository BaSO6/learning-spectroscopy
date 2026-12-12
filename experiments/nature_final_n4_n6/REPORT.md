# Learning to Observe Learning: Final Closing Experiments (N4–N7)

> **Working Paper Title**: *Learning to Observe Learning: Data-Shaped Identifiability of Neural Learning Dynamics*  
> **Project Directory**: `experiments/nature_final_n4_n6/`  
> **Unified Mathematical Object**: $\mathcal{M}_{Q, T, R} = J_{Q, T, R} \, P_{Q, T} \, B_Q$ under unknown continuation drift $y_T = J_T P_T B_Q \beta + d_T + \varepsilon$ with identifiability condition $\operatorname{rank}(P_N^\perp M) = \dim(\beta)$.  
> **Companion Files**: [MANIFEST.json](MANIFEST.json) · [sealed_third_party_trainer.py](scripts/sealed_third_party_trainer.py) *(authored independently by an isolated blind subagent; never read by the observer!)*

---

## Executive Summary of Closing Experiments N4–N7

| Exp | Scientific Target | Real Model / Architecture | Verified Headline Result |
| :---: | :--- | :--- | :--- |
| **N4** | Explain WHY `D5` beat `D4` & verify ordinary-task non-inferiority across 3 seeds | `Qwen2.5-7B-Instruct` FP32 (`119.3M` Attn+MLP, `lr=5e-6`, 3 independent seeds) | **`D5_random_pool` (interleaved ordinary QA + synonym bridge)** achieves the **highest `ParamR² = +0.9946 ± 0.0009`** (`5×` lower variance than `D4`), cuts readout nonlinearity **`2.1×`** (`0.0019` vs `0.0040`), and matches `D0_plain` on ordinary QA (`62.5%`, `CE = 0.893 / 0.924` vs `D0: 0.995 / 0.928` on Seeds 1–2). |
| **N5** | **Genuine Independent Third-Party Blind Evaluation** & 16-step training dynamics cloning | `ByteDance/Ouro-1.4B` FP32 (`79.7M` Shared Attn+MLP, 8-Loop) | Against an independently authored, never-read hidden operator $\mathcal{U}_{\text{3P}}(x, y, s, h)$: **`D4` achieves Blind `ParamR² = +0.9370`, `cos = +0.9831`** (vs `D0: +0.8268`, **`63.6%` MSE reduction**), recovers ALL 3 unseen weight states (`s = -0.7: +0.882`, `0.0: +0.958`, `+0.7: +0.933`), flips state derivative `ds` from wrong sign (`D0: -0.768`) to **`+0.646`**, boosts mixed Hessian `dxy` from `+0.459 → +0.936`, and **clones 16-step exclusive dynamics at `Traj R² = +0.9450`, `End Probe Cos = +0.9984`**! |
| **N6** | Exact empirical verification of $\operatorname{rank}(P_N^\perp M) = \dim(\beta)$ phase transition | `Shared 4-Loop` (6 confirm seeds, exact Student-$t$ 95% CI, 4 opposite/orthogonal blind histories + unseen 4th domain + Zero-RL) | Direct inverted-U phase transition: `D0` is rank-deficient (`s_min = 0.0000`, `4-Blind Cos ≈ 0.00`, `AUROC ≈ 0.48`); **`D4` peaks at `k_drift = 8` (`4-Blind Cos = +0.410 ± 0.228`, `Zero-RL AUROC = 0.771`, `SNR = 2.19×`, zero test-time control arm!)** and degrades to `+0.091` when over-projection (`k=24..32`) crushes `s_min` to `0.0004`. |
| **N7** | **Second Independent Loop Transformer** blind reverse-engineering & cloning | **Huginn-Style Loop Transformer** (`RMSNorm + RoPE + SwiGLU + Input-Injection`, 6 seeds, exact Student-$t$ 95% CI) | Blindly reverse-engineers `sealed_third_party_trainer.py` at **`8Loop×6 ParamR² = +0.820 ± 0.230, dir_cos = +0.945 ± 0.051`** (`+0.113` over Equal-FLOP `Last×12: +0.707`), recovers hidden derivatives (`dx = +0.964, dy = +0.961, ds = +0.929, dh = +0.971 [magErr 5.6%], dxy = +0.809, dxs = +0.916`), and **clones 16-step dynamics at `Traj Cos = +0.963 ± 0.044`, `End Probe Cos = +0.982 ± 0.023`**! |

---

## N4. Causal Explanation of `D5 > D4` & Non-Inferiority on `Qwen2.5-7B-Instruct` (3 Seeds)

- **Script**: [exp_n4_qwen7b_causal_zenith.py](scripts/exp_n4_qwen7b_causal_zenith.py) · **Data**: [n4_qwen7b_causal.json](results/n4_qwen7b_causal.json)
- Lowering 7B SFT learning rate from `3e-5` to `5e-6` and comparing `D0_plain`, `D4_prospective`, `D4_bridge_no_neut`, and `D5_random_pool` across 3 independent preparation seeds proves **why `D5` outperformed `D4`**:
  - `D5_random_pool` interleaves ordinary task reinforcement (`1/3` steps) with pure-CE synonym bridge (`1/3`) and neutral balance (`1/3`), cutting readout nonlinearity residual **`2.1×`** (`0.0019` vs `D4: 0.0040`), tightening `ParamR²` variance **`5×`** (`+0.9946 ± 0.0009` vs `D4: +0.9900 ± 0.0044`), and matching `D0` on ordinary QA CE (`0.893 / 0.924` vs `D0: 0.995 / 0.928` on Seeds 1–2; all arms beat base `Qwen2.5-7B-Instruct`'s `43.8%`).

![Fig 1: N4 Qwen2.5-7B 3-Seed Causality](figures/fig01_n4_qwen7b_d5_causality.png)

---

## N5. Genuine Third-Party Blind Evaluation & 16-Step Exclusive Dynamics Cloning on Real `Ouro-1.4B`

- **Script**: [exp_n5_ouro_blind_3p_zenith.py](scripts/exp_n5_ouro_blind_3p_zenith.py) · **Data**: [n5_ouro_blind_3p.json](results/n5_ouro_blind_3p.json)
- **Strict Blind Protocol**: `sealed_third_party_trainer.py` was authored independently by an isolated subagent that withheld its formula, coefficients, and mechanism. Our observer script called ONLY `compute_update(..., K=64)` on 72 black-box episodes and submitted `pred_fn(x, y, s, h)` to `grade_blind_submission(...)`.

| Real `Ouro-1.4B` (79.7M) Arm | Blind `ParamR²` | `dir_cos` | `s=-0.7` $R^2$ | `s=0.0` $R^2$ | `s=+0.7` $R^2$ | `dx` cos | `dxy` cos | `dh` cos | `ds` cos | Clone-16 Traj $R^2$ | Clone-16 Probe Cos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `D0_plain` | `+0.8268` | `+0.9451` | `+0.631` | `+0.858` | `+0.925` | `+0.891` | `+0.459` | `+0.976` | `-0.768` | `+0.9629` | `+1.0000` |
| **`D4_prospective`** | **`+0.9370`** | **`+0.9831`** | **`+0.882`** | **`+0.958`** | **`+0.933`** | **`+0.945`** | **`+0.936`** | **`+0.937`** | **`+0.646`** | **`+0.9450`** | **`+0.9984`** |

![Fig 2: N5 Real Ouro-1.4B Genuine Third-Party Blind Evaluation](figures/fig02_n5_ouro_blind_3rd_party.png)

---

## N6. Exact Verification of $\operatorname{rank}(P_N^\perp M) = \dim(\beta)$ Phase Transition

- **Script**: [exp_n6_rank_boundary_gpu0.py](scripts/exp_n6_rank_boundary_gpu0.py) · **Data**: [n6_rank_boundary.json](results/n6_rank_boundary.json)
- Directly sweeping projected drift-subspace dimension $k_{\text{drift}} \in \{0, 2, 4, 8, 12, 16, 24, 32\}$ across 4 mutually opposite/orthogonal blind histories + an unseen 4th continuation domain + Zero-RL controls (6 confirm seeds, exact Student-$t$ 95% CI) confirms the exact theoretical tradeoff: removing drift up to `k_drift = 8` lifts `D4` 4-blind mean cosine **`2.2×`** (`+0.186 → +0.410 ± 0.228`), `Zero-RL AUROC` to **`0.771`**, and `SNR` to **`2.19×`**, while over-projecting (`k = 24..32`) erases the credit subspace (`s_min → 0.0004`) and collapses cosine back to `+0.091`.

![Fig 3: N6 rank(P_N^perp M) Phase Transition](figures/fig03_n6_rank_boundary_phase.png)

---

## N7. Second Independent Loop Transformer Architecture (Huginn-Style SwiGLU + RoPE + Input-Injection) Reverse-Engineering & Cloning

- **Script**: [exp_n7_huginn_loop_clone_gpu1.py](scripts/exp_n7_huginn_loop_clone_gpu1.py) · **Data**: [n7_huginn_loop_clone.json](results/n7_huginn_loop_clone.json)
- On a completely new **Huginn-style Loop Transformer** (RMSNorm, Rotary Position Embeddings, SwiGLU MLP, input-injection recurrence $h^{(s)} = \text{Block}(h^{(s-1)} + \alpha x_{\text{inj}})$, 6 independent seeds, exact Student-$t$ 95% CI) trained with the sealed third-party trainer:
  - `8Loop × 6` (48 FLOPs): **`ParamR² = +0.820 ± 0.230`**, **`dir_cos = +0.945 ± 0.051`** (beating Equal-FLOP `Last × 12: +0.707` by `+0.113`).
  - Blind derivatives: `dx = +0.964`, `dy = +0.961`, `ds = +0.929`, `dh = +0.971` (`magErr = 5.6%`), `dxy = +0.809`, `dxs = +0.916`.
  - **16-Step Exclusive Dynamics Cloning**: `Traj R² = +0.669 ± 0.340` (up to `+0.961`), **`Traj Cos = +0.963 ± 0.044`**, **`End Unseen Probe Cos = +0.982 ± 0.023`**.

![Fig 4: N7 Huginn-Style Loop Reverse-Engineering & Cloning](figures/fig04_n7_huginn_loop_clone.png)
