# Loop Learning Spectrometer: Mathematical Framework & Identifiability Theory (v2 — Corrected)

> This document formalizes the five-module **Loop Learning Spectrometer** (*Data Compiler*, *Gradient Transducer*, *Recurrent Observer*, *Operator Reconstructor*, *Temporal Observer*) and incorporates all three mathematical corrections identified in the E0–E7 review.

---

## 1. End-to-End Problem Formulation

Let $W_t \in \mathbb{R}^P$ denote the parameters of a weight-shared Loop Transformer evolving under an **unknown nonlinear learning operator**:
$$\Delta W_t = W_{t+1} - W_t = \mathcal{U}(W_t, D_t, H_t),$$
where $D_t$ is a real discrete training batch and $H_t$ is the unobserved training/optimizer history state.

Within an independently calibrated orthonormal subspace $V \in \mathbb{R}^{P \times d_{\text{sub}}}$ (constructed strictly *before* sealing any hidden confirmation operator), the true projected parameter update is $z_{\text{true}}(D) = V^\top \Delta W(D)$. The **Data Compiler** optimizes a pure Cross-Entropy SFT dataset $Q$ to minimize downstream unknown-operator inversion error without harming ordinary task utility:
$$Q^\* = \arg\min_Q \; \mathbb{E}_{\mathcal{U}, D} \Big[ \|z_{\text{true}}(D) - \hat{z}_Q(D)\|_2^2 + \lambda \mathcal{E}_{\text{unseen}} \Big] \quad \text{s.t.} \quad L_{\text{ordinary}}(\theta_Q) \le L_{\text{ordinary}}(\theta_{D0}) + \epsilon.$$

---

## 2. Kronecker Structure of Multi-Depth Joint Inversion (U4)

Stacking probe Jacobians across inference depths $s = 1, \dots, R$ gives the multi-depth observation matrix:
$$A_R = \begin{bmatrix} J_1 V \\ J_2 V \\ \vdots \\ J_R V \end{bmatrix} \in \mathbb{R}^{RM \times d_{\text{sub}}}.$$
When the unknown parameter-space operator is expanded as $\widehat{z}(D) = C \phi(D)$ ($C \in \mathbb{R}^{d_{\text{sub}} \times K}$), the joint local inversion problem takes the exact Kronecker form:
$$\operatorname{vec}(Y) \approx (\Phi \otimes A_R)\operatorname{vec}(C).$$
Consequently, identifiability requires **two distinct conditions simultaneously**:
1. **Observation Coverage ($A_R$)**: $\operatorname{rank}(A_R) = d_{\text{sub}}$ with well-conditioned whitened information matrix $\mathcal{I}_R = A_R^\top \Sigma_R^{-1} A_R$.
2. **Input Excitation ($\Phi$)**: $\operatorname{rank}(\Phi) = K$, with training batches covering the nonlinear domain of $\mathcal{U}$.

Increasing loop depth $R$ directly improves (1) ($A_R$) but **cannot compensate for insufficient data excitation** in (2) ($\Phi$).

---

## 3. Loop Transformer Structural Theorems (Corrected Statements)

### Theorem 1 (Gram-Matrix Monotonicity of Variable Inference Depth — Corrected)
Appending an additional inference loop $R+1$ with Jacobian block $J_{R+1}$ updates the normal matrix by a positive semidefinite rank-$M$ increment:
$$A_{R+1}^\top A_{R+1} = A_R^\top A_R + J_{R+1}^\top J_{R+1}.$$
By Weyl's monotonicity theorem, under fixed coordinates and scaling:
$$\sigma_{\min}(A_{R+1}) \ge \sigma_{\min}(A_R).$$
**Important Corrections**:
- $\sigma_{\min}$ is guaranteed **monotone non-decreasing** (not strictly increasing; equality holds if $\operatorname{row}(J_{R+1})$ is orthogonal to the minimum singular vector).
- **Effective rank is NOT guaranteed to increase** with $R$ and may even decrease if new rows reinforce dominant singular directions (as observed in small `Shared 4-Loop` models where effective rank decreased from `1.338` at $R=4$ to `1.209` at $R=16$).
- Under equal observation budget ($RM = \text{const}$) or equal FLOPs, Loop's advantage is evaluated empirically via the whitened information matrix $\mathcal{I}_R = A_R^\top \Sigma_R^{-1} A_R$ and paired estimation error against `Last × RM`.

### Theorem 2 (Permitted Upper-Triangular Cross-Loop Coupling — Corrected)
In a weight-shared Loop Transformer, $\partial f^{(s)} / \partial W$ and the later-loop update $\Delta W^{(r)}$ ($r > s$) share the same weight tensor $W$. Weight sharing therefore **permits** (rather than strictly guarantees, since gradient and readout directions may be orthogonal or cancel) nonzero upper-triangular cross-loop coupling $M_{s,r} = \|\frac{\partial f^{(s)}}{\partial W} \cdot \Delta W^{(r)}\|_F$ for $r > s$. In an untied $L$-layer Transformer, direct body-weight coupling for $r > s$ vanishes identically (leaving only residual coupling through shared heads).

---

## 4. Discrete Minibatch Sampling: Variance vs. Nonlinear Jensen Bias (U2)

For an additive linear gradient estimator $\bar{g}_K$ over a minibatch of $K$ independent discrete samples, $\mathbb{E}[\bar{g}_K] = g$ and $\operatorname{Cov}(\bar{g}_K) = \Sigma_g / K$ (unbiased, $O(1/K)$ variance). However, for any **nonlinear learning operator** $\mathcal{U}$ involving group normalization, softmax advantage weighting, or gradient clipping, Jensen's inequality implies:
$$\mathbb{E}\big[\mathcal{U}(\hat{p}_K)\big] \neq \mathcal{U}\big(\mathbb{E}[\hat{p}_K]\big).$$
Thus finite discrete batch size $K$ introduces **both** stochastic sampling variance ($\propto 1/\sqrt{K}$) **and** deterministic nonlinear bias $\mathcal{B}(K) = \|\mathbb{E}[\mathcal{U}(\hat{p}_K)] - \mathcal{U}(p)\|$. Repeat averaging across $R_{\text{rep}}$ independent episodes reduces variance by $1/R_{\text{rep}}$ but **cannot eliminate $\mathcal{B}(K)$**; eliminating $\mathcal{B}(K)$ requires increasing $K$ itself.

---

## 5. Multi-Step Propagation, Temporal Retention & Exact Unidentifiability (U6, U7, U8)

### Linearized Sensitivity Propagation (U7)
Under $T$ steps of post-RL ordinary continuation training with step maps $\Phi_t$, an early perturbation $\delta u_t$ propagates to the terminal state via:
$$\delta S_T \approx \sum_{t=0}^{T-1} P_{T, t+1} B_t \delta u_t, \qquad P_{T, t+1} = D\Phi_{T-1} \cdots D\Phi_{t+1}.$$
Long-horizon failure decomposes into five distinct mechanisms: (1) **signal decay** ($\|P_{T,t+1} \delta W_0\| / \|\delta W_0\|$), (2) **signal rotation** ($\cos(\delta W_0, P_{T,t+1} \delta W_0)$), (3) **observation drift** ($\|M_t - M_0\|_F / \|M_0\|_F$), (4) **interference aliasing** ($|\cos(\delta W_0, \Delta W_{\text{cont}})|$), and (5) **true unidentifiability**.

### Exact Unidentifiability & Permission Hierarchy (Corrected)
- **First-order vs. Exact Unidentifiability**: Updates in $\ker(A_{\text{obs}})$ are invisible only **to first order**; higher-order nonlinear readout terms may still leak partial information. **Exact unidentifiability** occurs when two distinct histories produce identical terminal states ($W_T^{(1)} = W_T^{(2)}$) or strictly identical observation distributions—in which case no observer and no residual test can separate them.
- **Permission Protocols (U8)**:
  - **Permission A**: Authorized internal Jacobians, parameter snapshots, and per-step diagnostics.
  - **Permission B1 (Multi-Episode Main Protocol)**: Pre/post output probabilities across finite support episodes + independent calibration → global operator recovery $\widehat{\mathcal{U}}$.
  - **Permission B2 (Single Training History)**: One single trajectory without resetting → only directional/equivalence-class properties supported by that finite observation (never arbitrary global function recovery).
  - **Permission C (Terminal-Only Extreme Protocol)**: Only terminal model outputs and frozen observation rules after continuation training.
