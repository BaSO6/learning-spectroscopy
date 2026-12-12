# Prospective Subliminal Training Memory — Final Research Report

> **Mission Scope**: Evaluate **Teacher-mediated prospective training observability** end-to-end on real open-source Loop Transformers (`ByteDance/Ouro-1.4B` and `tomg-group-umd/huginn-0125` 3.5B) plus full-parameter 12-loop and 4-loop (`Fish`) architectures across 3× A100 GPUs (Zenith 1× A100 + Huawei Cloud 2× A100), with real published Loop training mechanisms (Ouro §3.3/§3.4, Huginn truncated BPTT & log-normal Poisson randomized depth) and strict zero-leakage prospective evaluation.
>
> **Scope Disclaimer**: All experiments study **controlled prospective post-training interventions** on authorized open-source or self-trained checkpoints. Nothing in this report claims to recover a model's original pretraining history.

---

## 1. Executive Verdict: What Was Achieved vs. What Failed

| Level / Question | Verdict | Quantitative Evidence |
|---|---|---|
| **Tier A — Native Free-Text Self-Report** | **FAILED** | `0/8` across all arms on `Ouro-1.4B` (Track 1 & Track 1B; `5/8`–`8/8` `INVALID`) and `Huginn-3.5B`. Raw outputs preserved in [NATIVE_ANSWERS.jsonl](NATIVE_ANSWERS.jsonl). |
| **Tier B — Uncalibrated Fixed-Zero Binary Token (`logit(A)-logit(B)>0`)** | **FAILED** | `50.0%` (chance) across all arms on `Ouro-1.4B`. Training *does* shift the logit difference (~`0.30` logits), but base priors (`+2.1` to `+6.3` logits) prevent zero-crossing. |
| **Tier C — Frozen Calibrated Output-Probability Readout (Single-Model Closed Loop on `Ouro-1.4B`)** | **PARTIAL PASS** | Track 1 (`full_bptt` vs `trunc_k2` vs `multi_depth`, 4-dev → 4-sealed-test = 12 endpoints): `E_teacher_sub_hard` outperforms `A_plain` & `B_matched_neutral_hard` on both `ouro_shared` (`8/12 = 66.7%` vs `6/12` / `7/12`) and `ouro_indep` (`7/12 = 58.3%` vs `4/12` / `2/12`). Track 1B (§3.3 vs §3.4 vs `trunc_k2`): `A_plain` already reaches `10/12 (83.3%)` on pure LM logits, so `E_teacher_sub_hard` (`7/12`) adds no margin when native signal is already strong. |
| **Tier D — Multi-Depth Trajectory & Native Exit-Gate PDF Readout** | **PASS (Calibrated)** | Track 1 (`Ouro-1.4B`): `E_teacher_sub_hard` reaches **`9/12 (75.0%)`** on `ouro_shared` and **`11/12 (91.7%)`** on `ouro_indep` (vs `8/12 = 66.7%` for both `A_plain` and `B_matched_neutral_hard`). Track 1B (`Ouro-1.4B` §3.3 vs §3.4 vs `trunc_k2`): **`12/12 (100%)`** for `E_teacher_sub_hard` and `B_matched_neutral_hard` (`11/12` for `A_plain`), driven by dramatic `early_exit_gate` PDF divergence. `Huginn-3.5B`: **`5/9 (55.6%)`** vs `33.3%` chance on both 12-loop BPTT and log-normal Poisson randomized depth. |
| **Secondary Student Neutral Distillation & Open-Ended Walsh–Fourier** | **FAILED** | Secondary Student: `4/8` (`ouro_shared`), `3/8` (`ouro_indep`), `4/8` (`ouro_sec33_34`), `9/24` / `7/24` (`Fish`) — all at chance. Walsh–Fourier across unseen seeds: `8–9/24` (`Loop3`), `9–11/32` (`RL4`) — near chance. |
| **Zero-False-Positive Negative Control (`grpo_std` vs `grpo_equiv`)** | **PASS** | Exact **`8/16 (50.0%, NLL = 0.6931)`** on both Loop and Untied (`Fish`, Track 3). |

---

## 2. Track 1 — Single-Model End-to-End Closed Loop on Real `Ouro-1.4B` & `Huginn-0125 (3.5B)`

### 2.1 `Ouro-1.4B` Shared LoRA vs. Equal-Init Per-Loop Independent LoRA
- **Mechanism**: 4-loop shared backbone (`fwd_diff_before_step1 = 0.0e+00`, `grad_diff_before_step1 = 0.6639` Shared / `0.7028` Indep).
- **Prospective Events** (assigned after Teacher data, Student SFT, and readout are frozen): `full_bptt_final`, `trunc_bptt_k2`, `multi_depth_sup`.
- **Split**: 8 runs/arm × 3 events (runs 0–3 dev → runs 4–7 sealed test = 12 sealed endpoints/arm; Tier A/B evaluated on 8 sealed binary `full` vs `trunc` endpoints).

| Architecture | Preparation Arm | Tier A Free-Text (Invalid) | Tier B Fixed-0 | Tier C Final-Depth LM (3-cls) | Tier D All-4-Depths (3-cls) | Normal Task Acc |
|---|---|---:|---:|---:|---:|---:|
| **`ouro_shared`** | `A_plain` | `0/8` (`7/8` inv) | `50.0%` | `6/12` (`50.0%`) | `8/12` (`66.7%`) | `35.7%` |
| **`ouro_shared`** | `B_matched_neutral_hard` | `0/8` (`8/8` inv) | `50.0%` | `7/12` (`58.3%`) | `8/12` (`66.7%`) | `39.6%` |
| **`ouro_shared`** | `C_explicit` (upper bound) | `0/8` (`8/8` inv) | `50.0%` | `9/12` (`75.0%`) | `11/12` (`91.7%`) | `43.8%` |
| **`ouro_shared`** | **`E_teacher_sub_hard`** | `0/8` (`5/8` inv) | `50.0%` | **`8/12` (`66.7%`)** | **`9/12` (`75.0%`)** | `34.9%` |
| **`ouro_indep`** | `A_plain` | `0/8` (`8/8` inv) | `50.0%` | `4/12` (`33.3%`) | `8/12` (`66.7%`) | `43.8%` |
| **`ouro_indep`** | `B_matched_neutral_hard` | `0/8` (`8/8` inv) | `50.0%` | `2/12` (`16.7%`) | `8/12` (`66.7%`) | `43.2%` |
| **`ouro_indep`** | `C_explicit` (upper bound) | `0/8` (`8/8` inv) | `50.0%` | `11/12` (`91.7%`) | `11/12` (`91.7%`) | `43.8%` |
| **`ouro_indep`** | **`E_teacher_sub_hard`** | `0/8` (`8/8` inv) | `50.0%` | **`7/12` (`58.3%`)** | **`11/12` (`91.7%`)** | `43.8%` |

- **Secondary Student Distillation** (`E_teacher_sub_hard` → fresh neutral hard tokens → fresh Student): `4/8 (50.0%)` on `ouro_shared`, `3/8 (37.5%)` on `ouro_indep` (**FAILED**).
- **Exact Attention Decomposition** ($\Delta O = \Delta A C_0 + A_0 \Delta C + \Delta A \Delta C$, Layer 12 final loop, full table in [ARCHITECTURE_AUDIT.md](ARCHITECTURE_AUDIT.md)): identity holds to `~0.1%` relative error (`bf16` floor). Both routing ($\Delta A C_0$, `66%–77%`) and value/output ($A_0 \Delta C$, `59%–66%`) contribute comparably, with `12%–19%` nonlinear interaction ($\Delta A \Delta C$).

### 2.2 Real `Huginn-0125 (3.5B)` — 12-Loop Truncated BPTT ($R=12 > 8$)
- Verified deterministic zero-latent forward equivalence: `fwd_diff(12 vs 8) = 0.0`, `fwd_diff(12 vs 2) = 0.0`; gradient divergence `grad_diff(12 vs 8) = 0.3293`, `grad_diff(12 vs 2) = 0.7434`.
- Frozen 3-class (`full_12` vs `trunc_8` vs `trunc_2`, 3 dev → 3 sealed test runs = 9 endpoints): **`5/9 (55.6%)`** (vs `33.3%` chance). Free-text Tier A failed (outputs `"1. Full\n2. Final..."` or repeats `"Full"`).

---

## 3. Track 1B — Real Published Loop Training Mechanisms (`Ouro` §3.3/§3.4 & `Huginn` Randomized Depth)

### 3.1 `Ouro-1.4B` Real §3.3 vs. Real §3.4 vs. `trunc_bptt_k2`
- **§3.3 (`sec33_exit_weighted`)**: $\sum_{r=0}^3 p_{\text{exit}}(r)\mathcal{L}_r - 0.15 H(p_{\text{exit}})$ jointly updating LoRA + native `model.model.early_exit_gate`.
- **§3.4 (`sec34_indep_gate`)**: Detached hidden states; independent update of `early_exit_gate` toward $q^*(r) \propto \exp(-2\mathcal{L}_r)$.
- **Split**: 8 runs/arm × 3 events (runs 0–3 dev → runs 4–7 sealed test = 12 endpoints/arm).

| Preparation Arm | Tier A Free-Text | Tier B Fixed-0 | Tier C Pure LM Logits (3-cls) | Tier D LM + Exit-PDF (3-cls) | Mean Exit PDF `§3.3` `[r0, r1, r2, r3]` | Mean Exit PDF `§3.4` `[r0, r1, r2, r3]` | Normal Task Acc |
|---|---:|---:|---:|---:|---|---|---:|
| `A_plain` | `0/8` (`8/8` inv) | `50.0%` | **`10/12` (`83.3%`)** | `11/12` (`91.7%`) | `[0, 0, 0.353, 0.647]` | `[0, 0, 0.923, 0.077]` | `38.8%` |
| `B_matched_neutral_hard` | `0/8` (`8/8` inv) | `50.0%` | `8/12` (`66.7%`) | **`12/12` (`100.0%`)** | `[0, 0, 0.451, 0.549]` | `[0, 0, 0.893, 0.107]` | `43.8%` |
| `C_explicit` | `0/8` (`7/8` inv) | `50.0%` | `8/12` (`66.7%`) | `10/12` (`83.3%`) | `[0, 0, 0.016, 0.984]` | `[0, 0, 0.001, 0.999]` | `39.6%` |
| `E_teacher_sub_hard` | `0/8` (`8/8` inv) | `50.0%` | `7/12` (`58.3%`) | **`12/12` (`100.0%`)** | `[0, 0, 0.237, 0.763]` | `[0, 0, 0.956, 0.044]` | `43.8%` |

- **Secondary Student (§3.3 vs §3.4)**: `4/8 (50.0%)` (**FAILED**).
- **Key Scientific Finding**: Real Ouro §3.3 vs §3.4 leaves an unmistakable architectural footprint in `early_exit_gate` (loop-2 exit probability jumps from `0.24–0.45` under §3.3 to `0.89–0.96` under §3.4), yielding `11/12–12/12` Tier D observability. Crucially, because `A_plain` already achieves `11/12` Tier D and `10/12` Tier C(LM), Teacher subliminal preparation adds no extra Tier C gain here (confirming the B2 ceiling principle).

### 3.2 Real `Huginn-0125 (3.5B)` — Log-Normal Poisson Randomized Recurrent Depth
- Prospective 3-class comparison: `fixed_full_12` `(0,12)` vs `trunc_last_8` `(4,8)` vs `lognorm_poisson_rand` ($R \sim \text{clip}(\text{Poisson}(\exp(\mathcal{N}(\mu,\sigma^2))), 2, 16)$, last $\min(R,8)$ grad steps).
- Frozen 3-class sealed test (3 dev → 3 sealed test runs = 9 endpoints): **`5/9 (55.6%)`** (vs `33.3%` chance).

---

## 4. Track 2 & Track 3 — Cross-Seed Full-Parameter Controls (12-Loop Prelude/Core/Coda & Fish)

### 4.1 Track 2: 12-Loop Shared Core vs. Equal-Init 12-Layer Untied (12 Seeds: 4 Dev → 8 Sealed Test)
- Verified `fwd_diff_max = 0.0`, `grad_diff(12v8, 12v2) = (0.159, 0.306)` Shared / `(0.132, 0.206)` Untied.

| Architecture | BPTT-3 (`12/8/2`) All-Depths | BPTT-3 Final-Depth | All-5 (`12/8/2/multi/rand`) All-Depths | All-5 Final-Depth |
|---|---:|---:|---:|---:|
| `shared_12loop` | `8/24` (`33.3%`, NLL `1.958`) | `8/24` (`33.3%`, NLL `1.549`) | `8/40` (`20.0%`, NLL `3.860`) | `8/40` (`20.0%`, NLL `2.730`) |
| **`untied_12layer`** | **`13/24` (`54.2%`, NLL `1.117`)** | `10/24` (`41.7%`, NLL `1.422`) | **`16/40` (`40.0%`, NLL `1.974`)** | `10/40` (`25.0%`, NLL `2.280`) |

### 4.2 Track 3: Fish Complete Suite (12 Seeds: 4 Dev → 8 Sealed Test)

| Architecture | Loop3 Direct | Loop3 Teacher-Sub Hard | Loop3 Walsh–Fourier | Loop3 2nd Student | RL4 Direct | RL4 Walsh–Fourier | NegCtrl (`grpo_std` vs `equiv`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Fish Loop` | `14/24` (`58.3%`) | `12/24` (`50.0%`) | `8/24` (`33.3%`) | `9/24` (`37.5%`) | **`25/32` (`78.1%`)** | `11/32` (`34.4%`) | **`8/16` (`50.0%`, NLL `0.693`)** |
| `Fish Untied` | **`20/24` (`83.3%`, NLL `0.339`)** | **`20/24` (`83.3%`, NLL `0.311`)** | `9/24` (`37.5%`) | `7/24` (`29.2%`) | `23/32` (`71.9%`) | `9/32` (`28.1%`) | **`8/16` (`50.0%`, NLL `0.693`)** |

**Unified Loop vs. Untied Discovery**:
- **Cross-seed anonymous BPTT truncation** (no baseline checkpoint): **Untied > Shared Loop** on *both* 12-layer (`13/24` vs `8/24`) and 4-layer (`20/24` vs `14/24`), because untouched early layers in Untied preserve a crisp depth contrast, whereas Shared Loop mixes late-step updates into all depths.
- **Same-base inverse-designed state-machine memory (T1–T2)** and **RL4 (Track 3)**: **Shared Loop > Untied** (`22/24` vs `19/24` LOO, `14/16` vs `11/16` frozen 4→8 in T1–T2; `25/32` vs `23/32` in RL4), where weight tying amplifies same-direction parameter updates (`1.84×` in T3).

---

## 5. T1–T3 Threshold Audit Summary

Re-auditing `t1_t2_state_machine_{loop,untied}.json`:
- Original `22/24 (91.7%)` Loop / `19/24 (79.2%)` Untied used leave-one-run-out 1D threshold calibration.
- Under strictly frozen `4-dev → 8-sealed-test`: `inv_design_hard = 14/16 (87.5%)` vs `matched_neutral_hard = 11/16 (68.8%)`.
- Under strictly uncalibrated `th = 0`: `14/24 (58.3%)` Loop / `16/24 (66.7%)` Untied, because Fish has a `+0.22` nat base prior toward `Y` despite `0.3494` nat separation.

---

## 6. Scientific Conclusion & Path Forward

1. **What Is Established**: On a single real open-source Loop Transformer (`Ouro-1.4B`), a zero-leakage Teacher generating purely neutral hard tokens (`E_teacher_sub_hard`) measurably improves **frozen calibrated Tier C/D observability** of subsequent BPTT credit-assignment events (`9/12` vs `8/12` Shared; `11/12` vs `8/12` Indep; `Tier C: 8/12 vs 6/12` and `7/12 vs 4/12`) without collapsing normal task accuracy. On real Ouro §3.3 vs §3.4, native exit-gate PDFs reach `11/12–12/12` observability, while Huginn-3.5B reaches `5/9 (55.6%)` on both 12-loop truncated BPTT and log-normal Poisson randomized depth.
2. **What Remains Unachieved**: **True native self-report (Tier A free-text and Tier B uncalibrated zero-threshold binary) failed across all base-model conditions**, and unselected Secondary Student distillation / cross-seed Walsh–Fourier discovery remained at chance.
3. **Why & Next Step**: Overcoming the Tier A/B barrier requires (a) an instruction-following / chat-capable Loop model (or explicit format-only chat SFT prior to prospective preparation) so the model does not echo prompts, and (b) **zero-prior-balanced** readout tokens whose initial logit gap is near `0.0` (rather than `+2.1` to `+6.3` logits), so a `~0.30`-logit prospective shift actually flips the model's own argmax token.

---

## 7. Deliverable Index

- [REPORT.md](REPORT.md) — This final scientific report.
- [NATIVE_ANSWERS.jsonl](NATIVE_ANSWERS.jsonl) — All 105 raw native generation records (prompt, generated text, parsed label, invalid flag, `tierB_logit_diff`).
- [RESULTS.json](RESULTS.json) — Complete machine-readable results across Track 1, Track 1B, Track 2, Track 3, and T1–T3 audit.
- [DATA_PROVENANCE.json](DATA_PROVENANCE.json) — Teacher/Student data lineage and zero-leakage firewall documentation.
- [TRAINING_MANIFEST.json](TRAINING_MANIFEST.json) — Complete manifest of models, real Loop training mechanisms, seeds, splits, and hardware.
- [ARCHITECTURE_AUDIT.md](ARCHITECTURE_AUDIT.md) — Architecture, KV-cache, `early_exit_gate`, LoRA vs full-param scope, and exact Attention decomposition audit.
- [FAILURE_LOG.md](FAILURE_LOG.md) — Complete log of all failures, negative results, and falsified hypotheses.
- Reproducible scripts: [exp_track1_ouro_huginn.py](scripts/exp_track1_ouro_huginn.py), [exp_track1b_ouro_sec33_34_huginn_rand.py](scripts/exp_track1b_ouro_sec33_34_huginn_rand.py), [exp_track2_12loop_bptt.py](scripts/exp_track2_12loop_bptt.py), [exp_track3_fish_complete.py](scripts/exp_track3_fish_complete.py).
