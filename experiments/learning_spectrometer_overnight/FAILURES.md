# Honest Negative Results & Failure Modes Log (FAILURES.md)

A central scientific rule of this project is to **preserve and diagnose every negative result** rather than filtering for positive outcomes. Below is the complete inventory of failures, boundaries, and retractions observed across E0–E7.

---

## F1. [E0 Retraction] Multi-Output Ridge Does Not Couple Loops
- **Observation**: Earlier Round 1 `Op4` reporting compared multi-output Ridge evaluated on 24 targets (`4 loops × 6 probes`) against single-loop Ridge evaluated on 6 targets.
- **Root Cause**: Fixed-$\lambda$ multi-output Ridge decouples identically across columns (`max_col_diff = 0.0` in `e0_audit.json`).
- **Resolution**: Retracted that comparison permanently. All subsequent E1–E7 claims use coupled **Shared-Latent-Operator** inversion on strictly identical targets (`ParamSub R²`, same-target `Loop4 R²`, and `UnseenProbe R²`).

## F2. [E1 Small Model] High-Dimensional Subspace Dilution (`d_sub = 32`) & Small-Model 4-Loop vs Last Parity
- **Observation**: On the small `Shared 4-Loop` confirmation seeds, `ParamR2` drops monotonically as `d_sub` grows: `M5_twostep` falls from `+0.861` (`d_sub=4`) → `+0.779` (`d_sub=8`) → `+0.564` (`d_sub=16`) → `+0.274` (`d_sub=32`). Furthermore, on the small model where `M = 16` probes already span the low-rank update (`unobservable_energy = 0.004%`), `M3_shared_4loop` (`+0.434`) and `M3_last_only` (`+0.435`) tie at `d_sub=16`.
- **Scientific Lesson**: Multi-loop observation provides a decisive parameter-inversion advantage **specifically when the per-loop probe count $M$ is smaller than the target parameter subspace dimension $d_{\text{sub}}$** ($M < d_{\text{sub}} \le RM$). This exact transition is confirmed on real `Ouro-1.4B` (`M=6`): at `d_sub=4` (`M > d_sub`), 4-Loop and Last tie (`+0.942` vs `+0.937`), whereas at `d_sub=8` and `d_sub=12` (`M < d_sub`), Last collapses to `+0.408` and `-0.398` while 4-Loop stays at `+0.938` and `+0.908`!

## F3. [E2] Held-Out Quadrant Extrapolation Failure on `rational_sat`
- **Observation**: Although `GP-RBF` achieves in-domain `R² = 0.997..1.000` across all 7 hidden operator families and `0.902..0.996` on held-out continuous quadrant extrapolation (`x > 0.35, y > 0.35`) for `poly`, `trig`, `nested`, `hetero`, and `random_combo`, **every** classical nonparametric reconstructor fails quadrant extrapolation on `rational_sat`: `GP-RBF = -3.38`, `Chebyshev = -0.23`, `Sparse Unified = -0.48`, `Fourier = -19.60`, `Adaptive Splines = -50.86`; only `MLP` stays weakly positive (`+0.322`).
- **Scientific Lesson**: No single basis or kernel universally extrapolates outside the excitation support for rational/saturating singularities. Active boundary probing is required when extrapolating into unvisited regions.

## F4. [E3 Real `Ouro-1.4B`] Pure Discrete Resampling (`K = 8, 16, 32`) Fails Operator Inversion
- **Observation**: Replacing exact continuous bilinear weights on the 4 natural-language rollouts with `K ∈ {8, 16, 32}` discrete multinomial draws on `Ouro-1.4B` causes `ParamR2` to collapse from `+0.9083` to `-2.35` (`K=8`), `-2.24` (`K=16`), `-2.21` (`K=32`), and `UnseenProbeR2` to collapse from `+0.9009` to `-4.69` (`K=8`), `-0.018` (`K=16`), `-0.008` (`K=32`).
- **Root Cause**: With only `N = 25` probe batches, multinomial sampling variance (`O(1/K)`) injects noise comparable to the higher-order nonlinear signal in `Op3_softmax_gradclip`, overwhelming 12-dimensional subspace inversion.
- **Scientific Lesson**: Moving from continuous-weight / deterministic-batch probes to noisy discrete stochastic batches requires either larger batch sizes ($K \gg 32$), repeated trajectory averaging, or variance-reduced probing.

## F5. [E4] `Latent-GRU` Divergence & Multi-Step Free-Rollout Horizon Ceiling (`t ≥ 16`)
- **Observation**: On 6 held-out confirmation seeds of 1..32-step free rollout without teacher forcing:
  1. `latent_gru` diverges catastrophically (`R² = -624.3` at `t=1` to `-20.3` at `t=32`) due to small-sample recurrent instability.
  2. Even the best dynamical models (`ar_nonlinear` and `ssm`), which hold strong positive free-rollout `R²` through `t=8` (`ar_nonlinear: +0.527 -> +0.462`, `ssm: +0.457 -> +0.370`, far above `no_hist: -0.387` and `persistence: -2.919`), degrade below zero by `t=16` (`-0.249` / `-0.471`) and `t=32` (`-0.635` / `-1.219`).
- **Scientific Lesson**: Compounding multi-step error in free rollout remains an open boundary beyond `t ≈ 8–10` steps without periodic recalibration or state anchoring.

## F6. [E5] Small-Model Equal-Depth Effective Rank Tradeoff
- **Observation**: While `Shared 4-Loop` (`35.1k` params) achieves much higher upper-triangular cross-loop coupling (`33.03%` vs `19.37%`) and uniquely extrapolates inference depth to `R = 6..16` with zero extra parameters, at the fixed depth `R = 4`, `Untied 4-Layer` (`135.6k` params, `3.86×` larger) has slightly higher effective rank (`1.93` vs `1.34`) and `sigma_min` (`0.0014` vs `0.0007`).
- **Scientific Lesson**: Weight sharing trades per-layer independent capacity for cross-loop parameter coupling and zero-parameter inference-depth extrapolation.

## F7. [E7] Permission C Degradation, `D4_dual` Single-Endpoint Failure, and Naive-Norm Abstention Failure (`0.0%`)
- **Observation**:
  1. In `D1_plain_retention`, Permission C (single-endpoint native readout without external reference) degrades from `cos = +0.908` (`t=0`) to `+0.503` (frozen $M_0$) / `+0.541` (dynamic $M_t$) at `t=64`, whereas Permission B (drift-removed control) retains `+0.689`.
  2. In `D4_dual_retention`, Permission B improves to `+0.813` at `t=64`, but single-endpoint Permission C collapses to `+0.02..+0.16` — proving dual-channel subtraction requires a calibrated reference channel.
  3. **Naive-norm abstention failed (`0.0%` abstention rate, `unid/ident norm ratio = 1.0299`)**: In our cancelling-history counterexample, non-commutative higher-order residual / continuation drift gave the unidentifiable history nearly the *same* terminal readout norm (`1.03×`) as the identifiable history, defeating any simple threshold on $\|\Delta f_{\text{obs}}\|_2$.
- **Scientific Lesson**: Reliable abstention cannot rely solely on terminal readout norm; it requires **consistency / residual-rank tests** (e.g., checking whether $\Delta f_{\text{obs}}$ lies in $\text{col}(A_{\text{obs}})$ or cross-validating unseen-probe agreement).

## F8. [Ouro-1.4B Debug Incident] Unshuffled Lexicographic CV on `N=25` Grid
- **Observation**: Initial Zenith run with 22 spline features and unshuffled 5-fold CV on a sorted `5×5` grid produced `dir_cos = +0.9549` but `ParamR2 = -0.7818` due to CV-fold extrapolation selecting under-regularized $\lambda$.
- **Resolution**: Shuffling CV folds and matching basis dimension (`K=10`) to `N=25` fixed the magnitude blow-up (`ParamR2 = +0.9417`). Logged here for full reproducibility.
