# Honest Negative Results & Boundaries Log (End-to-End Learning Spectrometer: U0–U8)

Every failure, unmet acceptance threshold, and boundary condition observed in U0–U8 is recorded here without omission.

---

## F1. [U1 + U8 Real `Ouro-1.4B`, 79.7M Attn+MLP, Discrete `K=64`] `ParamR²` Still Below Stage-1 `0.60` Threshold on Expanded 79.7M Scope
- **Observation**: On the expanded 79.7M trainable parameter scope (Layers 20–23 shared Attn + MLP) with real discrete `K=64` minibatches and brand-new sealed operators:
  - `D4_prospective` dramatically improves over `D0_plain`: `HiddenOp_B_grpo_like` jumps from `ParamR² = -5.169, Unseen = -0.981` (`D0`) to **`ParamR² = +0.422, Unseen = +0.924`** (`D4`), and `HiddenOp_A_thresh_clip` jumps from `-0.424` (`D0`) to `+0.042` (`D4`, `Unseen = +0.619`).
  - However, neither `+0.422` (`OpB`) nor `+0.042` (`OpA`) yet reaches the Stage-1 `ParamR² ≥ 0.60` target on this expanded 79.7M parameter scope with only 16 SFT steps and 25 probe batches.
- **Diagnosis**: Expanding trainable scope from ~16M Attn-only to 79.7M Attn+MLP increases out-of-subspace leakage and makes 12D projection from 24 scalar observations harder without larger probe sets or deeper `R=8` readout.

## F2. [U2 Real `Ouro-1.4B`] Single-Rep Stochastic Minibatch (`rep=1`) & Online Policy-Shift Rollout (`Condition D`)
- **Observation**:
  - Under Condition C (`rep=1`), even at `K=256`, single-draw stochastic sampling variance (`rel_std = 0.332`) yields `ParamR² = -1.317`; repeat averaging (`rep=4` at `K=256: +0.864`, `rep=16` at `K=64: +0.857`) is required to match Condition A (`+0.870`).
  - At `K=8`, nonlinear Jensen bias (`rel_bias = 0.292`) and variance (`rel_std = 1.625`) prevent recovery even with `rep=16` (`-1.295`).
  - Under Condition D (online rollout with 30% policy-distribution shift, single rep), `ParamR²` remains negative (`-1.56` at `K=256`), though `dir_cos` reaches `+0.750` (`K=128`) and `UnseenProbeR²` reaches `+0.506` (`K=256`).

## F3. [U3 & U4 Small 4-Loop] High-Dimensional `d_sub ≥ 32` Dilution & Held-Out Region Extrapolation in 4D `[x, y, s, h]`
- **Observation**:
  - In U4, `M6_Hyb` achieves strong `ParamR² = +0.863` (`d=8`) and `+0.860` (`d=12`), drops to `+0.554` (`d=16`), and turns negative at `d=32` (`-0.335`) and `d=64` (`-1.547`) when `d_sub` approaches total observations `64`.
  - In U3, while in-domain `UnseenProbeR²` is positive across all 8 sealed families (`+0.314..+0.993`, with `composite_mechanism = +0.993` and `ecological_grpo = +0.969`), held-out quadrant `ParamR²` on 4D `[x, y, s, h]` with only 55 training points fails on `continuous_nonlinear`, `state_dependent`, `ecological_ppo`, and `ecological_grpo` due to sparse 4D extrapolation.

## F4. [U6 Confirmation] `ssm_1step` Explosion & Persistence Dominance at Very Short Horizons (`t ≤ 8`)
- **Observation**: Training the state-space model with 1-step teacher-forced loss (`ssm_1step`) explodes during free rollout (`t=8: -0.767 → t=64: -22.393`), confirming teacher-forced training is insufficient. Meanwhile, `ssm_rollout` stays positive through `t=64` (`t=16: +0.482, t=32: +0.368, t=64: +0.098`) and beats `persistence` decisively at `t=32` (`+0.368` vs `-0.122`) and `t=64` (`+0.098` vs `-1.515`), though `t=64` (`+0.098`) shows gradual horizon decay.

## F5. [U7 256-Step Retention] Permission C Single-Endpoint Decoder Still Fails Despite Weight-Space Signal Survival
- **Observation**: At `t=64` steps of ordinary continuation training, `D4_prospective` preserves weight-space credit direction at `cos = +0.621` (`41×` higher than `D0_plain`'s `+0.015`) and cuts observation-matrix drift `5.7×`, yet the simple single-endpoint 4-basis Walsh linear decoder (`PermC_M0`) still degrades to `-0.077`. On real `Ouro-1.4B` (U8 `t=32`), `D4_prospective` reaches `PermC_t32 = +0.425` (vs `D0: -0.037`), which is a large positive gain (`+0.462`) but still below the `≥ 0.70` Stage-1 long-horizon target.
- **Lesson**: At 32–64 steps, early RL information **survives in parameter space** (`+0.621`), so the remaining bottleneck is **drift-invariant single-endpoint decoding** rather than complete weight erasure.
