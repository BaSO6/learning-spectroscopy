# Learning Spectrometer: Mathematical Framework & Identifiability Theory

## 1. Problem Formulation: From Output Fitting to Unknown Learning Operators

Consider a neural network with shared or unshared parameters $W_t \in \mathbb{R}^P$ evolving under an **unknown learning operator** $\mathcal{U}$:
$$\Delta W_t = W_{t+1} - W_t = \mathcal{U}(W_t, D_t, H_t),$$
where $D_t$ is the training batch (data + any unknown reward/credit signal) and $H_t$ is the unobserved optimizer or training history state (e.g., momentum, EMA baseline, adaptive preconditioner, or prior trajectory).

Given a set of fixed diagnostic probes $\{q_m\}_{m=1}^M$ evaluated across inference loop depths $s \in \{1, \dots, R\}$, we observe the multi-loop functional response:
$$\Delta f_{s, m}(D_t) = f^{(s)}(q_m; W_t + \Delta W_t) - f^{(s)}(q_m; W_t).$$

### Four Strict Levels of Inversion Success
To prevent conflating curve fitting with true operator discovery, we enforce a four-level hierarchy:
1. **Level 1 (Output Response Fitting)**: Predicting $\Delta f(q; D')$ for unseen data $D'$ on the *same* probe set $\{q_m\}$.
2. **Level 2 (Observable Parameter-Update Projection)**: Recovering the shared parameter-space update projection $z(D') = Q_{\text{sub}}^\top \Delta W(D') \in \mathbb{R}^{d_{\text{sub}}}$ such that it predicts **unseen probes** $q_{\text{new}} \notin \{q_m\}$ via $\Delta \hat{f}(q_{\text{new}}; D') = A_{\text{new}} z(D')$.
3. **Level 3 (Cross-State & Cross-Data Dynamical Operator)**: Predicting multi-step free rollout trajectories $W_{t+1}, \dots, W_{t+H}$ under unseen initial states $W_t$ and unseen data sequences $(D_t, \dots, D_{t+H-1})$ without teacher forcing.
4. **Level 4 (Scalar Potential / Integrability Recovery)**: Testing whether $\mathcal{U}(W, D)$ is conservative ($\mathcal{U}(W) = -\nabla_W \Phi(W)$) via Jacobian symmetry $\|J - J^\top\|_F / \|J\|_F$ rather than assuming a scalar potential exists.

---

## 2. Why Independent Multi-Output Ridge Cannot Prove Multi-Loop Advantage (E0 Theorem)

**Proposition 1 (Column Independence of Fixed-$\lambda$ Multi-Output Ridge).**
Let $Y = [Y_1, \dots, Y_R] \in \mathbb{R}^{N \times RM}$ stack $R$ loop readouts and $\Phi \in \mathbb{R}^{N \times K}$ be the feature matrix. The standard multi-output ridge objective
$$\min_{B \in \mathbb{R}^{K \times RM}} \|Y - \Phi B\|_F^2 + \lambda \|B\|_F^2$$
decouples identically across columns:
$$\hat{B}_r = (\Phi^\top \Phi + \lambda I_K)^{-1} \Phi^\top Y_r, \quad \forall r \in \{1, \dots, R\}.$$
Therefore, for any fixed $\lambda$, adding loop outputs $Y_1, \dots, Y_{R-1}$ has **zero mathematical effect** on predicting $Y_R$ (verified numerically in E0: `max_col_diff = 0.0`). Any apparent gain from multi-output ridge over last-loop ridge can only arise from (i) target mismatch (evaluating on all $RM$ targets vs. $M$ targets) or (ii) incidental cross-validation selection of $\lambda$.

---

## 3. Shared-Latent-Operator Inversion & Identifiability

To genuinely couple multi-loop observations into a single parameter-space update, we linearize the probe readouts around $W_t$ within an orthonormal basis $Q_{\text{sub}} \in \mathbb{R}^{P \times d_{\text{sub}}}$:
$$\Delta f_{\text{obs}}(D) = A_{\text{obs}} \, z(D) + \varepsilon_{\text{null}}(D) + \varepsilon_{\text{curv}}(D), \quad A_{\text{obs}} \in \mathbb{R}^{RM \times d_{\text{sub}}},$$
where $(A_{\text{obs}})_{(s,m), :} = \nabla_W f^{(s)}(q_m; W_t)^\top Q_{\text{sub}}$, $\varepsilon_{\text{null}}$ is the component of $\Delta W$ orthogonal to $\text{col}(Q_{\text{sub}})$, and $\varepsilon_{\text{curv}} = O(\|\Delta W\|^2)$ is the second-order readout curvature.

We parameterize the unknown parameter-space operator directly in the shared latent subspace:
$$\widehat{z}(D) = C \, \phi(D), \quad C \in \mathbb{R}^{d_{\text{sub}} \times K},$$
and solve the **coupled matrix-variate inverse problem**:
$$\widehat{C} = \arg\min_{C \in \mathbb{R}^{d_{\text{sub}} \times K}} \sum_{i=1}^N \left\| \Delta f_{\text{obs}}(D_i) - A_{\text{obs}} C \phi(D_i) \right\|_2^2 + \lambda \|C\|_F^2.$$

**Proposition 2 (Closed-Form Kronecker / SVD Solution & Identifiability Condition).**
Let $A_{\text{obs}} = U_A \Sigma_A V_A^\top$ and $\Phi = U_\Phi \Sigma_\Phi V_\Phi^\top$. Then the unique global minimizer is
$$\widehat{C} = V_A \left( \frac{\sigma_{A, i} \sigma_{\Phi, j}}{\sigma_{A, i}^2 \sigma_{\Phi, j}^2 + \lambda} \odot (U_A^\top Y^\top U_\Phi) \right) V_\Phi^\top.$$
Exact recovery ($\widehat{z}(D') \to z(D')$ as $\lambda \to 0, \varepsilon \to 0$) requires:
1. **Observability Condition**: $\text{rank}(A_{\text{obs}}) = d_{\text{sub}}$, with conditioning controlled by $\sigma_{\min}(A_{\text{obs}}) > 0$.
2. **Excitation Condition**: $\text{rank}(\Phi) = K$, with training distribution $D_i$ spanning the operator's nonlinear domain.
3. **Subspace Alignment**: The unobservable energy ratio $1 - \rho_{\text{obs}} = \|\Delta W - Q_{\text{sub}} Q_{\text{sub}}^\top \Delta W\|^2 / \|\Delta W\|^2$ must be small; any component in $\ker(A_{\text{obs}})$ is fundamentally unidentifiable from $\{q_m\}$.

When $\varepsilon_{\text{curv}}$ is non-negligible (larger step sizes $\eta$), we refine $\widehat{C}$ via **Gauss-Newton nonlinear readout inversion** (M4) or **two-step latent denoising** (M5: first infer $\hat{z}_i$ per batch via regularized pseudoinverse of $A_{\text{obs}}$, then fit a nonparametric/kernel/spline operator $\hat{z}(D)$).

---

## 4. Loop Transformer Structural Mechanism: The Cross-Loop Matrix $M_{s,r}^{\text{Loop}}$

In a weight-shared $R$-loop Transformer with shared block weights $W$, the forward pass iterates $h^{(s)} = \mathcal{B}(h^{(s-1)}; W)$ for $s = 1, \dots, R$. During training, a parameter update decomposes by the BPTT recurrence step $r$ at which the shared weights were used:
$$\Delta W = \sum_{r=1}^{R_{\text{train}}} \Delta W^{(r)}.$$
Define the **$R \times R$ Cross-Loop Response Matrix**:
$$M_{s, r} = \left\| \frac{\partial f^{(s)}}{\partial W} \cdot \Delta W^{(r)} \right\|_F, \quad 1 \le s, r \le R.$$

**Theorem 1 (Upper-Triangular Cross-Loop Coupling & Zero-Parameter Depth Extrapolation).**
1. **Shared-Weight Loop Transformer**: Because $\partial f^{(s)} / \partial W$ depends on the *same* weight tensor $W$ that received the later-step update $\Delta W^{(r)}$ ($r > s$), weight sharing **permits** (though does not strictly guarantee, as gradient and readout directions may be orthogonal or cancel) a nonzero upper-triangular block $M_{s, r}$ for $r > s$ (empirically `33.03%` of total matrix energy in E5). Thus, early inference loops $s < r$ can directly witness parameter updates written during deeper loops $r$.
2. **Untied $L$-Layer Transformer**: Layer $\ell$'s parameters $W_\ell$ do not appear in earlier layer readouts $f^{(s)}$ for $s < \ell$. Consequently, the direct body-weight cross-layer coupling for $r > s$ vanishes identically (leaving only residual coupling through shared embedding/output heads; empirically `19.37%` in E5 at $3.86\times$ parameter cost).
3. **Variable Inference-Time Depth Extrapolation ($R_{\text{infer}} > R_{\text{train}}$)**: Because the recurrent block $W$ is shared, a Loop Transformer trained at $R_{\text{train}} = 4$ can be evaluated at $R_{\text{infer}} \in \{6, 8, 12, 16\}$ **without adding a single parameter**. Each additional loop appends a new Jacobian block $J_{R+1}$, yielding the exact Gram-matrix monotonicity
$$A_{R+1}^\top A_{R+1} = A_R^\top A_R + J_{R+1}^\top J_{R+1} \implies \sigma_{\min}(A_{R+1}) \ge \sigma_{\min}(A_R)$$
under fixed coordinates and scaling. Note that $\sigma_{\min}$ is guaranteed *non-decreasing* (not strictly increasing), and **effective rank is not guaranteed to increase**—it can even decrease if new rows reinforce dominant singular directions (as observed in E5 small models, where effective rank dropped from `1.338` at $R=4$ to `1.209` at $R=16$, whereas on real `Ouro-1.4B` both `eff_rank` rose `2.83 → 3.36` and $\sigma_{\min}$ rose `4.1×` from `0.1949 → 0.8002`).

---

## 5. Conservative vs. Non-Conservative Operators (Integrability Test)

Given a recovered local operator $\widehat{\mathcal{U}}(W)$ over a low-dimensional parameter slice $W \in \mathbb{R}^d$, define its Jacobian $J_{ij}(W) = \partial \widehat{\mathcal{U}}_i / \partial W_j$ and the **normalized asymmetry index**:
$$\mathcal{A}(J) = \frac{\|J - J^\top\|_F}{\|J\|_F + \epsilon}.$$
- By the Poincaré lemma on a contractible domain, $\mathcal{U}$ is locally the gradient of a scalar potential ($\mathcal{U} = -\nabla \Phi$) **if and only if** $J = J^\top$, i.e. $\mathcal{A}(J) = 0$.
- Non-conservative dynamics (e.g., rotational/adversarial updates, actor-critic asymmetries, clipping-induced non-integrability) yield $\mathcal{A}(J) > 0$. In E4 on real Transformer parameter slices, we observe $\mathcal{A}_{\text{cons}} = 0.00045$ vs. $\mathcal{A}_{\text{non-cons}} = 0.63249$ ($>1{,}400\times$ separation).

---

## 6. Unidentifiability, Permission Tiers, and Abstention Bounds

### Permission Tiers
- **Permission A (Full Internal Read/Write / White-Box)**: Exact parameter snapshots $W_t$ and analytical Jacobians $A_{\text{obs}}$.
- **Permission B (External Readout + Known Anchor / Gray-Box)**: Readout-only access $\Delta f_{\text{obs}}$ with pre-calibrated reference probes or fixed reference model $f_0$.
- **Permission C (Pure Native Self-Readout / Black-Box)**: Only the model's own post-training output $f_t(x)$ after $t$ steps of unrelated continuation training, with no external baseline $f_0$.

### Fundamental Unidentifiability & Abstention Rule
Suppose two distinct learning histories $H^{(1)} \neq H^{(2)}$ satisfy either:
1. **First-order null-space invisibility**: $\Delta W^{(1)} - \Delta W^{(2)} \in \ker(A_{\text{obs}})$, which makes them indistinguishable **to first order** (higher-order nonlinear readout terms may still partially distinguish them), or
2. **Exact terminal equivalence**: $W_T^{(1)} = W_T^{(2)}$ (or strictly identical observation distributions $P(\Delta f_{\text{obs}} \mid H^{(1)}) = P(\Delta f_{\text{obs}} \mid H^{(2)})$), e.g., when sequential updates cancel exactly before readout.

In the exact terminal-equivalence case, **no observer** and **no residual check** can distinguish $H^{(1)}$ from $H^{(2)}$ from terminal readouts alone. A calibrated Learning Spectrometer must therefore report equivalence-class uncertainty and abstain whenever the observation lies below the identifiability threshold rather than hallucinating a unique history.
