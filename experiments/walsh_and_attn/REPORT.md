# Walsh-Order × Loop-Depth Spectrum & Paraphrase-Invariant Attention Head Report

> **Goal**: Empirically test two foundational hypotheses on both **`Fish 4-Loop`** (1 layer/loop, 8 seeds) and real **`ByteDance/Ouro-1.4B` FP32** (24 layers/loop, `allow_tf32=False`):
> 1. **Walsh-Order × Loop-Depth Credit Spectrum**: Does Loop depth $r=1..4$ organize RL credit responses by Walsh interaction order $k=0,1,2,3$ ($E(r,k)$ and cross-loop noise amplification $\|w_S^*\|_2$)?
> 2. **V1/V2/V3/V4 Paraphrase-Invariant Attention Heads ($I = r_A - r_B - r_C + r_D$)**: Can signed paraphrase-invariance across V1/V2 filter out lexical shortcut heads (Head 乙) and isolate true interaction heads (Head 丙) that generalize to held-out V3 & new equations V4?

---

## Part I — Walsh-Order × Loop-Depth Energy Matrix $E(r, k)$ & Cross-Loop $\|w_S^*\|_2$

### 1. Normalized Walsh Gradient Energy Share $E(r, k)$ Across Loops $r = 1 \dots 4$

| Model | Loop $r$ | Order $k=0$ (Mean) | Order $k=1$ (Main) | Order $k=2$ (Pairwise) | Order $k=3$ (Triple) | Pattern |
|---|---|---:|---:|---:|---:|---|
| **`Fish 4-Loop`** (1 layer/loop, 8 seeds) | Loop 1 | `0.9326` | `0.0672` | `0.0002` | `0.0000` | Monotonic rightward shift: |
| | Loop 2 | `0.9236` | `0.0758` | `0.0006` | `0.0000` | $k=2$ grows **8.0×** (`0.0002 -> 0.0016`) |
| | Loop 3 | `0.9142` | `0.0847` | `0.0011` | `0.0000` | as loop depth increases `1 -> 4`! |
| | Loop 4 | `0.9064` | `0.0920` | **`0.0016`** | `0.0000` | |
| **`Ouro-1.4B` FP32** (24 layers/loop) | Loop 1 | `0.5278` | `0.4429` | `0.0264` | `0.0029` | **Resonance peak at Loop 2:** |
| | **Loop 2** | `0.6811` | `0.2120` | **`0.0894`** (**3.4×** ↑) | **`0.0175`** (**6.0×** ↑) | $k=2$ jumps **3.4×**, $k=3$ jumps **6.0×**; |
| | Loop 3 | `0.7521` | `0.2330` | `0.0139` | `0.0011` | Loops 3–4 reconverge toward 0th-order |
| | Loop 4 | `0.7597` | `0.2079` | `0.0292` | `0.0032` | fixed point (`k0 = 0.76`). |

### 2. Cross-Loop Readout Noise Amplification $\|w_S^*\|_2$ When Stacking Loops $1 \dots r$

| Model | Stacked Loops | Order $k=0$ | Order $k=1$ | Order $k=2$ | Order $k=3$ | Gain (`1..1` $\to$ `1..4`) |
|---|---|---:|---:|---:|---:|---|
| **`Fish 4-Loop`** (8 seeds) | `1..1` (single) | `0.06188` | `0.79352` | `15.5534` | `214.5025` | |
| | `1..2` | `0.00648` | `0.13534` | `3.4150` | `28.3825` | |
| | `1..3` | `0.00342` | `0.06968` | `1.7348` | `14.3770` | |
| | **`1..4` (all 4)** | **`0.00230`** | **`0.04366`** | **`1.0785`** | **`8.9093`** | **27× / 18× / 14× / 24× ↓** |
| **`Ouro-1.4B` FP32** | `1..1` (single) | `0.38459` | `24.0084` | `62.4814` | `69.8682` | |
| | **`1..2` (+Loop 2)** | `0.00658` | `0.08284` | `0.21086` | `0.24138` | **58× / 290× / 296× / 289× ↓** |
| | `1..3` | `0.00118` | `0.03492` | `0.08248` | `0.10602` | |
| | **`1..4` (all 4)** | **`0.00076`** | **`0.02546`** | **`0.06298`** | **`0.07760`** | **506× / 943× / 992× / 900× ↓** |

- **Key Takeaway**: On real `Ouro-1.4B`, adding Loop 2 (where 2nd- and 3rd-order Walsh energy peaks!) collapses $\|w_S^*\|_2$ by **~290×** across orders $k=1,2,3$, and stacking all 4 loops collapses $\|w_S^*\|_2$ by **900×–992×**!
- **Partner-Replacement 2nd-Order Interaction $C_i^{(2)}$**: Verified exact analytical separation `GRPO = +0.5500` vs `Additive = 0.0000`.
- **Honest Boundary on Fish 1-Step Recovery**: Actual absolute error scales exponentially with order (`k0=0.0013, k1=0.0214, k2=0.4519, k3=6.5307`), matching the $\|w_S^*\|_2$ hierarchy.

---

## Part II — V1/V2/V3/V4 Paraphrase-Invariant Attention Head Scan ($I = r_A - r_B - r_C + r_D$)

1. **Full-Parameter `Fish 4-Loop` (8 seeds × 4 heads = 32 heads/loop, `write_prereq = 0.0425`)**:
   - Signed V1/V2 phrase-move check caught and rejected `17–25` lexical shortcut heads (Head 乙) per loop.
   - Surviving signed-invariant heads (Head 丙) matched held-out **V3 sign** on `9/10` (Loop 1), `10/11` (Loop 2), `5/6` (Loop 3), and **`6/6 (100%)`** (Loop 4), while held-out interaction amplitude `mean |I_V3|` grew **2.1×** from Loop 1 (`0.175`) to Loop 4 (`0.361`).

2. **Real `Ouro-1.4B` FP32 (Exact $3\times 4=12$ V1/V2/V3 + New Equation $4\times 5=20$ V4, Layer 23 × 16 heads × 4 loops)**:
   - **Direct Single-Head Attention Readout Bypasses Pseudoinverse Noise Blowup**: Actual post-update SGD verification ($t_{AC}$ vs $t_{BD}$, $\eta=10^{-5}$) on Top Head `(loop=2, head=9)` matched first-order prediction to **`1.67%` relative error on V3** (`pred = -0.001569` vs `actual = -0.001595`, `sign_match = True`) and **`1.20%` relative error on V4** (`pred = +5.47e-5` vs `actual = +5.53e-5`, `sign_match = True`)!
   - **Held-Out Interaction Strength Grows 65× in Deeper Loops**: `mean |I_V3|` rises from **`1.43`** (Loop 1) $\to$ **`69.42`** (Loop 2) $\to$ **`93.02`** (Loop 3) $\to$ **`49.71`** (Loop 4).
   - **Crucial Honest Falsification on V1/V2-Only Selection**: On `Ouro-1.4B`, `"Therefore,"` dominated the write-side gradient norm (`write_prereq = 0.516 / 0.790` in V1/V2 vs `0.133` in V3), so even heads that kept the *same* sign between V1 and V2 flipped sign when `"Therefore,"` was deleted in V3 (`heldout_V3_sign_match = 0/13` in Loop 2, `0/15` in Loop 3, `2/7` in Loop 1). This empirically proves that **held-out phrase-free V3 verification is indispensable** — V1/V2 alone cannot guarantee invariance when a lexical token dominates gradient norm.

---

## Artifact Index
- [REPORT.md](REPORT.md) — This report.
- Results: [walsh_attn_gpu0_fish.json](results/walsh_attn_gpu0_fish.json) · [walsh_attn_zenith_ouro.json](results/walsh_attn_zenith_ouro.json)
- Scripts: [exp_walsh_attn_gpu0_fish.py](scripts/exp_walsh_attn_gpu0_fish.py) · [exp_walsh_attn_zenith_ouro.py](scripts/exp_walsh_attn_zenith_ouro.py)
