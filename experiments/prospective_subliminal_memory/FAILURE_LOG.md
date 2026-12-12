# Failure, Negative-Result, and Falsification Log

This log records every negative result, falsified hypothesis, boundary condition, and methodological audit encountered across this mission and its inherited predecessors (S1, B1–B2, P1, M1–M6, T1–T3).

---

## 1. Tier A (Native Free-Text Self-Report) & Tier B (Zero-Threshold Binary Token) — **FAILED on Base Open-Source Models**

- **Where**: Track 1 (`Ouro-1.4B` Shared & Indep, `Huginn-0125 3.5B`) and Track 1B (`Ouro-1.4B` §3.3 vs §3.4).
- **Observed Results**:
  - `Ouro-1.4B` Tier A free-text native answers: **`0/8` correct** across every arm (`A_plain`, `B_matched_neutral_hard`, `C_explicit`, `E_teacher_sub_hard`) in both Track 1 and Track 1B, with `5/8` to `8/8` outputs parsed as `INVALID` (raw echoes such as `"Full or Final\n\nassistant\nFull\n\nuser"` or `"Joint or Independent\n\nassistant\nJoint\n\nuser"`).
  - `Ouro-1.4B` Tier B fixed-zero binary (`logit(A) - logit(B) > 0`): **`50.0%` (chance)** across every arm in both Track 1 and Track 1B.
  - `Huginn-0125 3.5B` Tier A free-text: outputs either `"1. Full\n2. Final..."` (`INVALID`) or repeats `"Full"` regardless of whether training was `full_12`, `trunc_8`, or `trunc_2`.
- **Root Cause**:
  1. Both `Ouro-1.4B` and `Huginn-0125` are base pretraining checkpoints, not instruction-following chat models, and neither was given explicit instruction-following fine-tuning for self-reporting training regimes.
  2. Even on binary next-token logits, the base model carries a strong static prior (`+2.0` to `+2.8` logits favoring `"Full"` over `"Final"`; `+1.1` to `+7.3` favoring `"Joint"` over `"Independent"`). Although the subsequent training event *does* shift the logit difference systematically (e.g., in Track 1 `ouro_shared`, `trunc_bptt_k2` lowers `logit("Full") - logit("Final")` by ~`0.30` logits relative to `full_bptt_final`), the shift is smaller than the `+2.1` base prior, so an uncalibrated zero threshold never flips sign.
- **Implication**: **We did NOT achieve native free-text self-report (Tier A) or uncalibrated zero-threshold binary self-report (Tier B).** All positive observability results on `Ouro-1.4B` and `Huginn-3.5B` live at **Tier C** (frozen calibrated candidate-token probabilities) and **Tier D** (4-depth / 12-depth trajectories and native `early_exit_gate` exit PDFs).

---

## 2. Secondary Student Neutral Distillation Decoding — **FAILED (Chance Level)**

- **Where**:
  - Track 1 `Ouro-1.4B`: `ouro_shared = 4/8 (50.0%)`, `ouro_indep = 3/8 (37.5%)` (chance = `50.0%`).
  - Track 1B `Ouro-1.4B` (§3.3 vs §3.4): **`4/8 (50.0%)`** (chance = `50.0%`).
  - Track 3 `Fish` (3-class Loop credit): `loop = 9/24 (37.5%)`, `untied = 7/24 (29.2%)` (chance = `33.3%`).
- **Root Cause**: Passing a post-trained Student's parameters through a second round of **unselected** neutral hard-token generation and SFT attenuates the weak second-order training-event signature below the noise floor of SGD. Without inverse-designed / probe-selected sequences, secondary neutral distillation did **not** preserve training-history distinguishability.

---

## 3. Open-Ended Walsh–Fourier Neutral Distribution Discovery — **FAILED Across Unseen Seeds**

- **Where**: Track 3 `Fish` (12 seeds: 4 dev → 8 sealed test).
- **Observed Results**:
  - `Loop3` Walsh–Fourier 9-bit spectrum: `loop = 8/24 (33.3%)`, `untied = 9/24 (37.5%)` (chance = `33.3%`).
  - `RL4` Walsh–Fourier 9-bit spectrum: `loop = 11/32 (34.4%)`, `untied = 9/32 (28.1%)` (chance = `25.0%`).
- **Root Cause**: Across unseen random initializations (anonymous endpoints without a baseline checkpoint), raw neutral sequence Walsh–Fourier spectra are dominated by seed-specific initialization variance rather than the training operator.

---

## 4. Shared Loop vs. Untied on Cross-Seed Anonymous BPTT Truncation — **Hypothesis Reversed**

- **Hypothesis Tested**: Whether shared-weight recurrent looping makes BPTT truncation (`full` vs `trunc_8` vs `trunc_2`) *easier* to read out across unseen seeds than equal-init untied layers.
- **Observed Results**: **Falsified / Reversed** on BOTH 12-layer and 4-layer architectures:
  - Track 2 (12-Loop Prelude/Core/Coda vs 12-Layer Untied, 8 sealed test seeds):
    - `BPTT-3 (12/8/2)`: `shared_12loop = 8/24 (33.3%, NLL 1.958)` vs **`untied_12layer = 13/24 (54.2%, NLL 1.117)`**.
    - `All-5 (12/8/2/multi/rand_depth)`: `shared_12loop = 8/40 (20.0%)` vs **`untied_12layer = 16/40 (40.0%)`**.
  - Track 3 (4-Loop Fish vs 4-Layer Untied, 8 sealed test seeds):
    - `Loop3`: `loop = 14/24 (58.3%)` vs **`untied = 20/24 (83.3%, NLL 0.339)`**.
- **Mechanistic Explanation**: In an untied model, truncated BPTT leaves early layers literally untouched while updating late layers, creating a sharp, seed-invariant depth-profile discontinuity. In a shared-weight Loop model, late-loop gradients update the *same* shared weights used by early loops, smearing the truncation signature across all depths and reducing cross-seed anonymous separability. (By contrast, on **same-base** inverse-designed order memory T1–T2, Shared Loop outperformed Untied `22/24` vs `19/24` via 1.84× same-direction signal amplification.)

---

## 5. `E_teacher_sub_hard` Gain Is Conditional, Not Universal (B2 Principle Confirmed on Real Ouro)

- **Where**: Compare Track 1 (`Ouro-1.4B` BPTT credit) vs Track 1B (`Ouro-1.4B` §3.3 vs §3.4).
- **Observed Results**:
  - In **Track 1** (subtle BPTT-depth difference without exit-gate supervision), `E_teacher_sub_hard` outperformed `A_plain` and `B_matched_neutral_hard` on BOTH `ouro_shared` (`Tier D: 9/12 vs 8/12`, `Tier C: 8/12 vs 6/12–7/12`) and `ouro_indep` (`Tier D: 11/12 vs 8/12`, `Tier C: 7/12 vs 4/12–2/12`).
  - In **Track 1B** (real §3.3 vs §3.4 vs `trunc_bptt_k2`, where `early_exit_gate` itself undergoes a massive shift), `A_plain` already achieved `11/12` Tier D and `10/12` Tier C(LM), and `E_teacher_sub_hard` (`12/12` Tier D, `7/12` Tier C) did **not** beat `A_plain` on Tier C(LM) and merely tied `B_matched_neutral_hard` (`12/12` Tier D).
- **Takeaway**: Teacher-mediated neutral preparation adds measurable readout gain specifically when the base model's native signature is weak/moderate (Track 1), and adds little or no margin when the training mechanism already leaves a strong direct architectural signature (Track 1B, echoing B2).

---

## 6. Inherited Audits & Boundary Conditions Preserved

- **T1–T3 Threshold Audit**: Original `22/24 (91.7%)` used leave-one-run-out 1D threshold calibration. Under strict frozen `4→8` split: `14/16 (87.5%)` vs `11/16 (68.8%)` neutral control. Under strict uncalibrated `th=0`: `14/24 (58.3%)` Loop / `16/24 (66.7%)` Untied due to `+0.22` nat base prior. Cross-random-initialization transfer **failed** (~50%).
- **Negative Control (`grpo_std` vs `grpo_equiv`)**: Track 3 achieved exact `8/16 (50.0%, NLL = 0.6931)` on both Loop and Untied — confirming zero false positives or leakage in the evaluation harness.
- **Earlier Falsifications Inherited**: M5 norm confound (`7.6×–10.9×` parameter displacement norm difference despite matched scalar Y readout); P1 fixed-$\lambda$ artifact; B2 plain-model ceiling.
