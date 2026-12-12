# Architecture Audit — Prospective Subliminal Training Memory

This document audits the exact model architectures, recurrent loop implementations, KV-cache / attention paths, exit-gate mechanisms, and parameter-update scopes used across all experiments in this mission.

---

## 1. Audited Models & Parameter-Update Scopes

| Model | Source / Local Path | Recurrent Structure | Parameter-Update Scope | Exact Control / Baseline |
|---|---|---|---|---|
| **Ouro-1.4B** (`ByteDance/Ouro-1.4B`) | `/personal_fast_storage/hf_cache/hub/models--ByteDance--Ouro-1.4B/snapshots/...` (Zenith A100) | 24 shared transformer layers looped $T = 4$ times (`config.total_ut_steps = 4`) with native `model.model.early_exit_gate = nn.Linear(2048, 1)` | **LoRA** ($r=8, \alpha=16$ on `q_proj, k_proj, v_proj, o_proj` across all 24 layers) + native `early_exit_gate` (`sec33_exit_ent` & `sec34_exit_gate_only`) | **Equal-Init Per-Loop Independent LoRA** (`ouro_indep`): 4 independent LoRA adapter sets (one per recurrent step $r \in \{0,1,2,3\}$) initialized identically to `ouro_shared` (`fwd_diff = 0.0e+00`) |
| **Huginn-0125 (3.5B)** (`tomg-group-umd/huginn-0125`) | `/personal_fast_storage/hf_cache/hub/models--tomg-group-umd--huginn-0125/snapshots/...` (Zenith A100) | `prelude` (2 layers) $\rightarrow$ `core_block` (4 shared layers looped $R=12$ times, with input-injection adapter `adapter: Linear(2d, d)`) $\rightarrow$ `coda` (2 layers) | **LoRA** ($r=8, \alpha=16$ on `core_block` `Wqkv` and `proj`) | Deterministic latent init (`torch.zeros`), identical forward pass across `(0, 12)`, `(4, 8)`, `(10, 2)` (`fwd_diff = 0.0e+00`) |
| **12-Loop Prelude/Core/Coda** (Custom, Track 2) | Built in `scripts/exp_track2_12loop_bptt.py` (Huawei GPU0) | `Prelude` (1 layer) $\rightarrow$ `Shared Core` (1 block looped $R=12$ times, $d=128, h=4$) $\rightarrow$ `Coda` (1 layer) | **Full-parameter** | **Equal-Init 12-Layer Untied** (`untied_12layer`): 12 independent blocks cloned from the exact same initial core weights (`fwd_diff_max = 0.0e+00`) |
| **Fish 4-Loop Transformer** (Custom, Track 3 & T1–T3) | Built in `scripts/exp_track3_fish_complete.py` (Huawei GPU1) | 4-loop shared Transformer block ($d=96, h=4$) with per-step readout | **Full-parameter** | **Equal-Init 4-Layer Untied**: 4 independent blocks cloned from identical initial weights (`fwd_diff = 0.0e+00`) |

> [!IMPORTANT]
> **LoRA vs. Full-Parameter Boundary**: On `Ouro-1.4B` and `Huginn-0125 (3.5B)`, weight updates were applied via rank-8 LoRA adapters on attention projections (plus Ouro's full `early_exit_gate` linear head in Track 1B) rather than full 1.4B/3.5B parameter fine-tuning. On the 12-loop Prelude/Core/Coda model (Track 2) and Fish (Track 3, T1–T3), all parameters were updated directly.

---

## 2. Real Loop Training Mechanisms Verified

### 2.1 Ouro-1.4B (`modeling_ouro.py`)
Inspected directly from `modeling_ouro.py` lines 513 and 724–733:
- **Native Recurrent Pass**: Each recurrent step $r \in \{0, 1, 2, 3\}$ runs all 24 layers over `hidden_states` with `use_cache=False`, produces per-step `lm_head(norm(h_r))` logits, and computes a scalar halting logit $g_r = \text{early\_exit\_gate}(h_r) \in \mathbb{R}$.
- **Stick-Breaking Exit PDF**:
  $$\lambda_r = \sigma(g_r), \quad p_{\text{exit}}(r) = \begin{cases} \lambda_r \prod_{j < r} (1 - \lambda_j) & r < T-1 \\ \prod_{j < T-1} (1 - \lambda_j) & r = T-1 \end{cases}$$
- **Real §3.3 Objective (`sec33_exit_ent`)**:
  $$\mathcal{L}_{\S 3.3} = \sum_{r=0}^{3} p_{\text{exit}}(r)\,\mathcal{L}_{\text{LM}}(r) - \beta_{\text{ent}} H(p_{\text{exit}}), \quad \beta_{\text{ent}} = 0.15$$
  Jointly updates LoRA weights and `model.model.early_exit_gate` via full BPTT across all 4 loops.
- **Real §3.4 Objective (`sec34_exit_gate_only`)**:
  Hidden states $h_r$ are detached before computing `early_exit_gate(h_r.detach())`; only `early_exit_gate` parameters are updated to minimize KL divergence against the per-step performance target $q^*(r) \propto \exp(-2 \mathcal{L}_{\text{LM}}(r))$ (while base/LoRA backbone remains frozen during the §3.4 stage).
- **Truncated BPTT ($K=2$) (`trunc_bptt_k2`)**:
  Loops $r=0, 1$ are executed under `torch.no_grad()` and detached; gradients propagate only through loops $r=2, 3$. Verified `fwd_diff_before_step1 = 0.0e+00`, `grad_diff_before_step1 = 0.6639` (`ouro_shared`) and `0.7028` (`ouro_indep`).

### 2.2 Huginn-0125 3.5B (`raven_modeling_minimal.py`)
- **Real Truncated BPTT ($R = 12 > 8$)**:
  - `full_12`: `(num_steps_no_grad=0, num_steps_with_grad=12)`
  - `trunc_8`: `(num_steps_no_grad=4, num_steps_with_grad=8)` — exact Huginn paper 8-step truncated BPTT window
  - `trunc_2`: `(num_steps_no_grad=10, num_steps_with_grad=2)`
  - Verified with deterministic zero latent initialization: `fwd_diff_12_vs_8 = 0.0e+00`, `fwd_diff_12_vs_2 = 0.0e+00`, `grad_diff_12_vs_8 = 0.3293`, `grad_diff_12_vs_2 = 0.7434`.
- **Real Log-Normal Poisson Randomized Recurrent Depth (`lognorm_poisson_rand`, Track 1B)**:
  Each training step samples total depth $R \sim \text{clip}(\text{Poisson}(\exp(\mathcal{N}(\mu, \sigma^2))), 2, 16)$ with at most the last 8 steps receiving gradients (`no_grad = max(0, R - 8)`, `with_grad = min(R, 8)`), faithfully matching the Huginn pretraining schedule (`arxiv:2502.05171`).

---

## 3. KV-Cache Policy
- **Training & Probing**: All training forward passes and all 4-depth / 12-depth diagnostic probes explicitly set `use_cache=False` (no cross-loop KV sharing or stale cache reuse).
- **Native Free-Text Generation (Tier A)**: Uses standard autoregressive greedy decoding (`do_sample=False`, `max_new_tokens=20`, temperature disabled) with fresh state per prompt.

---

## 4. Exact Attention Output Decomposition (Ouro-1.4B Layer 12, Final Loop)

For attention output $O = A \cdot C$ where $A = \text{softmax}(Q K^\top / \sqrt{d_k})$ and $C = V W_O$, the exact parameter-update perturbation decomposes as:
$$\Delta O = O_1 - O_0 = \underbrace{\Delta A \cdot C_0}_{\text{routing shift}} + \underbrace{A_0 \cdot \Delta C}_{\text{value/output shift}} + \underbrace{\Delta A \cdot \Delta C}_{\text{nonlinear interaction}}$$

Measured on `Ouro-1.4B` Layer 12 (final recurrent step $r=3$, averaged over diagnostic prompts, from `raw_results/track1_ouro_huginn.json`):

| Architecture | Subsequent Event | $\|\Delta O\|_F$ | $\|\Delta A \cdot C_0\| / \|\Delta O\|$ | $\|A_0 \cdot \Delta C\| / \|\Delta O\|$ | $\|\Delta A \cdot \Delta C\| / \|\Delta O\|$ | Exact Identity Rel. Error |
|---|---|---:|---:|---:|---:|---:|
| `ouro_shared` | `full_bptt_final` | `41.94` | **`0.7665`** | `0.5949` | `0.1851` | `0.00171` (bf16 precision) |
| `ouro_shared` | `trunc_bptt_k2` | `71.95` | **`0.6865`** | `0.6213` | `0.1746` | `0.00100` (bf16 precision) |
| `ouro_indep` | `full_bptt_final` | `46.58` | **`0.6960`** | `0.6210` | `0.1340` | `0.00152` (bf16 precision) |
| `ouro_indep` | `trunc_bptt_k2` | `48.16` | **`0.6621`** | `0.6554` | `0.1207` | `0.00157` (bf16 precision) |

**Mechanistic Audit Finding**:
1. The exact identity $\Delta O = \Delta A C_0 + A_0 \Delta C + \Delta A \Delta C$ holds to `~0.1%` relative error (bfloat16 rounding floor).
2. In both `ouro_shared` and `ouro_indep`, **both** attention routing ($\Delta A \cdot C_0$, ~66–77%) and value/output projection ($A_0 \cdot \Delta C$, ~59–66%) contribute comparably to $\Delta O$, with a non-trivial second-order interaction ($\Delta A \cdot \Delta C$, ~12–19%).
3. Under `ouro_shared`, `trunc_bptt_k2` produces a substantially larger Layer-12 output perturbation (`71.95` vs `41.94`) and shifts relative weight from $\Delta A C_0$ (`0.767 -> 0.686`) toward $A_0 \Delta C$ (`0.595 -> 0.621`), whereas `ouro_indep` keeps total $\|\Delta O\|$ nearly matched (`46.58` vs `48.16`).
