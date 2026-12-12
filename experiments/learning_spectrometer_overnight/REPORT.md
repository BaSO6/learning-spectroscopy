# Learning Spectrometer: Unknown Nonlinear Learning Operator Discovery (E0–E7 Final Report)

> **Project Directory**: `experiments/learning_spectrometer_overnight/`  
> **Hardware**: Huawei `2× NVIDIA A100-80GB` (Small `Shared 4-Loop` vs `Untied 4-Layer`, 6 dev + 6 confirm seeds) & Zenith `1× NVIDIA A100-80GB` (Real `ByteDance/Ouro-1.4B` FP32). All runs strictly enforced IEEE-754 FP32 (`allow_tf32=False`).  
> **Companion Documents**: [THEORY.md](THEORY.md) · [DECISIONS.md](DECISIONS.md) · [FAILURES.md](FAILURES.md) · [MANIFEST.json](MANIFEST.json)

---

## Executive Summary & Four-Level Scientific Assessment

This overnight campaign upgraded our research from output response fitting $R(D)$ to **recovering the shared parameter-space learning operator** $\Delta W_t = \mathcal{U}(W_t, D_t, H_t)$ across eight interlocking experiments (**E0–E7**). We strictly evaluate our results against the four-level hierarchy defined in [THEORY.md](THEORY.md):

| Level | Scientific Claim | Verified Status | Strongest Quantitative Evidence | Honest Boundary / Failure |
| :--- | :--- | :--- | :--- | :--- |
| **Level 1** | Output response fitting $R(D')$ on seen probes | **Solved (In-Domain)** | E2 `GP-RBF` `R² = 0.997–1.000` across all 7 random hidden families; 1st-deriv `cos = 1.0000`, mixed 2nd-deriv `cos = 0.9920`. | `rational_sat` fails held-out quadrant extrapolation for all classical bases (`GP-RBF = -3.38`). |
| **Level 2** | Shared parameter-update projection $\Pi_{\text{sub}}(\Delta W)$ predicting **unseen probes** | **Solved (Continuous / Low-Noise)** | **Real `Ouro-1.4B` (`d_sub=12`)**: 4-Loop `ParamR² = +0.9083` (`cos = +0.9972`), `Unseen = +0.9009` vs Last-Only `ParamR² = -0.3980` (`+1.306` jump!). **E6 `D3_ident_opt`**: `ParamR² = +0.8134`, `Unseen = +0.9663` (3.15× plain SFT). | **Real `Ouro-1.4B` E3** discrete multinomial resampling (`K=8..32`) fails (`ParamR² = -2.21`); high `d_sub=32` dilutes small-model `ParamR²` to `+0.274`. |
| **Level 3** | Cross-state multi-step free rollout (no teacher forcing) | **Partially Solved (`t ≤ 8`)** | **E4 (6 confirm seeds)**: `ar_nonlinear` holds `R² = +0.527 (t=1) → +0.462 (t=8)` vs `no_hist = -0.387` and `persistence = -2.919`. | Free rollout degrades below 0 by `t = 16` (`-0.249`) and `t = 32` (`-0.635`); `latent_gru` diverges (`< -18`). |
| **Level 4** | Conservative vs. non-conservative integrability test | **Verified (Local Slice)** | **E4 real param-slice Jacobian asymmetry**: Conservative `0.00045` vs Non-Conservative `0.63249` (`>1,400×` separation). | Local slice test only; global non-conservative potential recovery is mathematically impossible (Poincaré obstruction). |

---

## E0. Strict Audit of Prior Multi-Loop Results

- **Script**: [exp_e0_audit.py](scripts/exp_e0_audit.py) · **Data**: [e0_audit.json](results/e0_audit.json)
- **Key Finding**: Fixed-$\lambda$ multi-output Ridge decouples identically across columns (`fixed_lambda_max_col_diff = 0.0`). Any apparent multi-loop gain in earlier v1 output-fitting tables came from target mismatch (24 targets vs 6 targets) or incidental CV $\lambda$ shift.
- **Action Taken**: Formally retracted the v1 target-mismatched comparison ([FAILURES.md §F1](FAILURES.md)). All E1–E7 experiments enforce strictly identical targets and coupled Shared-Latent-Operator inversion $\widehat{z}(D) = C\phi(D)$.

---

## E1. Shared-Latent Parameter-Update Inversion (Small 4-Loop & Real `Ouro-1.4B`)

- **Scripts**: [exp_e1_e2_small_gpu0.py](scripts/exp_e1_e2_small_gpu0.py), [exp_e1_e3_e5_ouro_zenith.py](scripts/exp_e1_e3_e5_ouro_zenith.py)
- **Data**: [e1_e2_small.json](results/e1_e2_small.json), [e1_e3_e5_ouro.json](results/e1_e3_e5_ouro.json)

### 1A. Real `Ouro-1.4B` FP32 (`M = 6` fit probes, `6` unseen probes, `Op3_softmax_gradclip`)

| Subspace $d_{\text{sub}}$ | 4-Loop `ParamR²` | 4-Loop `dir_cos` | 4-Loop `UnseenProbeR²` | Last-Only `ParamR²` | Last-Only `UnseenProbeR²` | Regime Explanation |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **4** | `+0.9417` | `+0.9996` | `+0.9031` | `+0.9366` | `+0.9017` | $M=6 > d_{\text{sub}}=4$: Last is already overdetermined (tie). |
| **8** | **`+0.9379`** | **`+0.9993`** | **`+0.9015`** | `+0.4084` | `+0.8585` | $M=6 < d_{\text{sub}}=8 \le 24$: Last underdetermined; **4-Loop wins by `+0.530`**. |
| **12** | **`+0.9083`** | **`+0.9972`** | **`+0.9009`** | `-0.3980` | `+0.7201` | $M=6 \ll d_{\text{sub}}=12 \le 24$: Last collapses; **4-Loop wins by `+1.306`**. |

### 1B. Small `Shared 4-Loop` (6 Held-Out Confirmation Seeds, Mean ± 95% CI, `d_sub = 16`)
- `unobservable_energy_frac = 0.0041% ± 0.0024%` (nearly 100% of $\Delta W$ lies inside the 16D observable subspace).
- `M2_linear_latent`: `ParamR² = +0.347 ± 0.123`, `Loop4 = +0.655 ± 0.072`, `Unseen = +0.653 ± 0.073`
- `M3_shared_4loop`: `ParamR² = +0.434 ± 0.159`, `Loop4 = +0.810 ± 0.084`, `Unseen = +0.810 ± 0.083`
- `M4_nonlinear_gn`: `ParamR² = +0.460 ± 0.153`, `Loop4 = +0.852 ± 0.047`, `Unseen = +0.851 ± 0.046`
- **`M5_twostep_latent` (Best)**: **`ParamR² = +0.564 ± 0.159`**, **`Loop4 = +0.868 ± 0.037`**, **`Unseen = +0.868 ± 0.037`**
- *(Oracle Upper Bound diagnostic, `ORACLE_SUBSPACE_UPPER_BOUND`)*: `ParamR² = +0.430 ± 0.143` (same linear-subspace solver as M3, confirming M5's two-step nonlinear denoising genuinely beats single-shot linear inversion).

![Fig 2: Parameter-Update Projection Scatter & Real Ouro-1.4B Inversion](figures/fig02_param_projection_scatter.png)

---

## E2. Open-Ended Non-Prespecified Operator Discovery (7 Random Hidden Families)

- **Data**: [e1_e2_small.json](results/e1_e2_small.json)
- **In-Domain Surface Recovery**: `GP-RBF` achieves **`R² = +0.997..+1.000`** across all 7 non-prespecified random families (`poly_random`, `trig_random`, `rational_sat`, `piecewise_clip`, `nested_composite`, `hetero_curvature`, `random_combo`).
- **Held-Out Continuous Quadrant Extrapolation (`x > 0.35, y > 0.35`)**:
  - `GP-RBF` excels on smooth/composite operators: `poly (+0.938)`, `trig (+0.992)`, `nested (+0.961)`, `hetero (+0.996)`, `random_combo (+0.902)`.
  - `Adaptive Splines` wins non-smooth `piecewise_clip` (`+0.894`).
  - **Honest Negative**: `rational_sat` breaks every classical extrapolator (`GP-RBF = -3.38`, `Splines = -50.86`; only `MLP = +0.322`).
- **Structural Derivative Recovery**: `first_deriv_cos = +1.0000`, `mixed_2nd_deriv_cos = +0.9920`, `knot_location_abs_err = 0.243`.
- **Sample Complexity (`GP-RBF`)**: `N=16: 0.9794 → N=32: 0.9956 → N=64: 0.9999 → N=128: 1.0000 → N=256: 1.0000`.

![Fig 1: 2D Unknown Surface Recovery](figures/fig01_unknown_2d_surface_error.png)
![Fig 6: Sample Complexity Curve](figures/fig06_sample_complexity_curve.png)

---

## E3. Real `Ouro-1.4B` Nonlinear Spectrum, Multi-Dose Linearity & Discrete Resampling

- **Data**: [e1_e3_e5_ouro.json](results/e1_e3_e5_ouro.json), [track2_ouro_open_operator.json](../open_nonlinear_operator/results/track2_ouro_open_operator.json)
- **Loop-Depth × Nonlinear-Order Spectrum**: On real `Ouro-1.4B`, Loop 4 cubic energy jumps `4.6×–12.3×` to **`14.8%`** (`Op1_smooth_cubic`), while non-smooth clipping (`Op2`) leaves `17.3%–25.2%` non-smooth residual across loops.
- **Multi-Dose Readout Linearity**: Scaling $\Delta W$ by `0.5×, 1×, 2×, 4×` produces `< 1.87%` readout curvature (`dose_0.5x: 0.0187`, `dose_2.0x: 0.0119`, `dose_4.0x: 0.0156`), confirming that the observed nonlinearities come from the *learning operator* rather than readout saturation.
- **Honest Negative (Discrete Resampling)**: Replacing continuous bilinear rollout weights with `K = 8, 16, 32` discrete multinomial draws collapses inversion (`K=8: Unseen = -4.689`, `K=16: -0.018`, `K=32: -0.008`, `ParamR² ≈ -2.21`). Discrete stochastic batch variance must be averaged or variance-reduced before high-order operator inversion.

![Fig 3: Real Ouro-1.4B Loop-Depth x Nonlinear-Order Spectrum](figures/fig03_loop_depth_nonlinear_spectrum.png)

---

## E4. Multi-Step Free Rollout (`1..32` Steps) & Integrability Test

- **Script**: [exp_e4_e5_small_gpu1.py](scripts/exp_e4_e5_small_gpu1.py) · **Data**: [e4_e5_small.json](results/e4_e5_small.json)
- **6 Held-Out Confirmation Seeds (Free Rollout $R^2$, No Teacher Forcing)**:

| Dynamical Model | `t = 1` | `t = 2` | `t = 4` | `t = 8` | `t = 16` | `t = 32` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ar_nonlinear` (Best)** | **`+0.527`** | **`+0.463`** | **`+0.452`** | **`+0.462`** | `-0.249` | `-0.635` |
| `ssm` (Linear State-Space) | `+0.457` | `+0.351` | `+0.412` | `+0.370` | `-0.471` | `-1.219` |
| `volterra2` | `+0.490` | `+0.415` | `+0.291` | `-0.245` | `-1.664` | `-1.278` |
| `no_hist` (Memoryless) | `+0.461` | `+0.208` | `+0.121` | `-0.387` | `-1.665` | `-0.617` |
| `persistence` | `-0.407` | `-0.438` | `-0.714` | `-2.919` | `-11.703` | `-22.509` |
| `latent_gru` *(Failure)* | `-624.27` | `-455.19` | `-107.87` | `-21.92` | `-18.43` | `-20.30` |

- **Level-4 Integrability Test (Real Parameter Slice)**: Conservative operator Jacobian asymmetry `0.00045` vs. Non-Conservative `0.63249` (**`1,405×` separation**).

![Fig 7: Multi-Step Free Rollout](figures/fig07_multistep_free_rollout.png)

---

## E5. Loop Transformer Structural Mechanism: $M_{s,r}$ & Zero-Parameter Depth Extrapolation

- **Small Model (`6 seeds`)**:
  - `Shared 4-Loop` (`35,136` params): **Upper-triangular ($r > s$) cross-loop energy share = `33.03%`** vs. `Untied 4-Layer` (`135,552` params, `3.86×` larger): **`19.37%`**.
  - `Shared 4-Loop` uniquely extrapolates inference depth to `R = 6, 8, 12, 16` with zero new parameters (`sigma_min` increases steadily `0.0007 → 0.0014`), whereas `Untied 4-Layer` hits a hard structural ceiling at `R = 4`.
- **Real `Ouro-1.4B` FP32 (`d_sub = 12`, zero extra parameters)**:

| Inference Depth $R$ | Effective Rank | $\sigma_{\min}(A_{\text{obs}})$ | `ParamSub R²` | `UnseenProbe R²` |
| :---: | :---: | :---: | :---: | :---: |
| `R = 1` | `1.02` | `0.0000` | `-4.5448` | `-0.8372` |
| `R = 2` | `1.61` | `0.0014` | `-28.2409` | `-7.0080` |
| `R = 3` | `1.97` | `0.0358` | `+0.4727` | `+0.8627` |
| `R = 4` *(Train Depth)* | `2.83` | `0.1949` | `+0.9083` | `+0.9009` |
| **`R = 6` *(Extrapolated)*** | **`3.09`** | **`0.6896`** | **`+0.9366`** | **`+0.9031`** |
| **`R = 8` *(Extrapolated)*** | **`3.36`** | **`0.8002`** | **`+0.9409`** | **`+0.9032`** |

![Fig 4: Cross-Loop Matrix & Spectral Conditioning](figures/fig04_cross_loop_matrix_and_sv.png)
![Fig 5: Shared vs Untied & Ouro Depth Extrapolation](figures/fig05_shared_vs_untied_budget.png)

---

## E6. Pure-Data Inverse Design (`D0..D5`) & Probe Mixing Ratio (`0%..100%`)

- **Script**: [exp_e6_e7_small_gpu0.py](scripts/exp_e6_e7_small_gpu0.py) · **Data**: [e6_e7_small.json](results/e6_e7_small.json)
- **Pure-CE SFT Data Regimes (`6 seeds`, Mean ± 95% CI)**:
  - **`D3_ident_opt` (Best)**: `ord_acc = 94.3%`, **`ParamR² = +0.8134 ± 0.1087`**, **`UnseenProbe = +0.9663 ± 0.0268`** (**`3.15×`** higher `ParamR²` than `D0_plain: +0.2581 ± 0.2667`!).
  - `D4_prospective`: `ord_acc = 92.4%`, `ParamR² = +0.5983 ± 0.3093`, `UnseenProbe = +0.7949`.
  - `D5_random_pool`: unstable (`ParamR² = +0.1613 ± 0.8145`).
- **Probe Mixing Ratio (`0% → 100%`)**: At just **`10%` probe mixing**, `ord_acc` stays at **`97.4%`** (no task degradation vs `0%`: `95.3%`) while `UnseenProbe R²` jumps from `-0.310` (`0%`) to **`+0.776`** (`10%`); at `25%`–`100%`, `ParamR²` climbs cleanly to `+0.246 → +0.598`.

![Fig 8: Pure-Data Design & Probe Mixing Ratio](figures/fig08_probe_mixing_ratio.png)

---

## E7. 64-Step Retention (Permission C vs B) & Unidentifiability Audit

- **Data**: [e6_e7_small.json](results/e6_e7_small.json)
- **`D1_plain_retention` (`6 seeds`)**:
  - `t = 0`: `PermC_M0 = +0.908`, `PermC_Mt = +0.892`, `PermB_ctrl = +0.892`
  - `t = 16`: `PermC_M0 = +0.614`, `PermC_Mt = +0.638`, `PermB_ctrl = +0.846`
  - `t = 64`: `PermC_M0 = +0.503`, `PermC_Mt = +0.541`, `PermB_ctrl = +0.689`
- **`D4_dual_retention`**: `PermB_ctrl` (drift-removed) strengthens to `+0.813` at `t=64`, whereas single-endpoint `PermC` fails (`+0.02..+0.16`).
- **Honest Negative (Unidentifiable Counterexample)**: Naive terminal-norm abstention achieved **`0.0%` abstention** (`unid/ident norm ratio = 1.0299`), proving that cancelling histories leave non-commutative residual norms indistinguishable by magnitude alone and require subspace-residual / unseen-probe consistency tests.

![Fig 9: 64-Step Retention Perm C vs Perm B](figures/fig09_64step_retention_curve.png)
![Fig 10: Integrability Separation & Honest Failure Boundaries](figures/fig10_unidentifiable_abstention.png)

---

## Direct Answers to the Six Core Scientific Questions

1. **Did prior high scores come from genuine multi-loop inversion?**  
   **No for v1 multi-output Ridge (retracted in E0: `max_col_diff = 0.0`), YES for Shared-Latent-Operator inversion in E1.** On real `Ouro-1.4B` (`M=6` probes), 4-Loop beats Last-Only by `+0.530` (`d_sub=8`) and `+1.306` (`d_sub=12`, flipping `-0.398 → +0.9083`) on strictly identical targets.
2. **Can we invert the shared parameter update $\Delta W$ from multi-loop outputs?**  
   **Yes, within the observable subspace** (`ParamR² = +0.9083`, `dir_cos = +0.9972`, `Unseen = +0.9009` on real `Ouro-1.4B`; `ParamR² = +0.564`, `Unseen = +0.868` via `M5_twostep` on small 4-Loop), provided batch noise is controlled (fails under raw `K ≤ 32` discrete multinomial resampling in E3).
3. **Can we discover non-prespecified unknown nonlinear operators?**  
   **Yes in-domain (`GP-RBF R² = 0.997–1.000` across all 7 random families; 1st-deriv `cos = 1.0000`, mixed 2nd-deriv `cos = 0.9920`)**, with clear extrapolation boundaries (`GP-RBF` extrapolates smooth/trig/nested at `0.90–0.996`, `Adaptive Splines` wins `piecewise_clip` at `0.894`, and all classical bases fail `rational_sat`).
4. **Can the recovered operator simulate multi-step unseen training trajectories?**  
   **Up to `t ≈ 8` free-rollout steps** (`ar_nonlinear: +0.527 → +0.462` vs `no_hist: -0.387`), after which compounding error degrades rollout beyond `t = 16`. Local conservative vs. non-conservative integrability is cleanly separated (`>1,400×`).
5. **What is the genuine Loop Transformer structural advantage?**  
   Two provable, empirically verified mechanisms: (i) **upper-triangular cross-loop coupling** ($M_{s,r}$ for $r > s$: `33.03%` vs `19.37%` in Untied), and (ii) **zero-parameter inference-time depth extrapolation** (`Ouro-1.4B` `R=4 → R=8`: `sigma_min` jumps `4.1×` from `0.1949 → 0.8002`, `ParamR²` rises `+0.9083 → +0.9409`).
6. **Can pure data design improve identifiability without harming ordinary tasks, and what survives 64 steps?**  
   **Yes**: `D3_ident_opt` pure-CE SFT triples `ParamR²` (`+0.258 → +0.813`) and pushes `UnseenProbe` to `+0.966` at `94.3%` ordinary accuracy (`10%` probe mixing keeps `97.4%` ordinary accuracy). Across 64 unrelated continuation steps, Permission C decays (`+0.908 → +0.503`), Permission B retains `+0.689` (`+0.813` with dual-channel), and naive-norm abstention fails (`0.0%`), establishing clear next-step targets.
