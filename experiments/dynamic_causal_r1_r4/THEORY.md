# Theoretical Foundations of Causal Cross-Observability, Exact Non-Taylor Four-Corner Decomposition, and Free-Evolving Coupled Learning Dynamics (R1–R4)

This document formalizes the four mathematical pillars tested in the **R1–R4** campaign (`dynamic_causal_r1_r4`), moving beyond static-subspace Taylor approximations to **exact non-Taylor operator identities**, **cross-geometry observability**, **dynamic-gradient inversion**, and **free-evolving coupled weight–optimizer dynamics**.

---

## 1. Exact Non-Taylor Four-Corner Counterfactual Interaction Decomposition (R2)

Consider a differentiable readout map $f: \mathbb{R}^P \to \mathbb{R}^M$ (evaluating model outputs on a fixed bank of unseen probe tokens across recurrence depths) and an unknown parameter-update operator $\mathcal{U}(S_t; u_1, u_2) \in \mathbb{R}^P$ acting on a training state $S_t = (W_t, m_t, v_t)$ (such as an evolved AdamW state) under two control variables $(u_1, u_2) \in \{+,-\}^2$.

Define the four counterfactual parameter updates from the **same** base state $S_t$:
$$
U_{++} = \mathcal{U}(S_t; +, +), \quad U_{+-} = \mathcal{U}(S_t; +, -), \quad U_{-+} = \mathcal{U}(S_t; -, +), \quad U_{--} = \mathcal{U}(S_t; -, -).
$$

### Definition 1.1 (Exact Parameter-Space Interaction & Additive Counterfactual)
The **exact parameter-space interaction** (mixed second finite difference of the learning operator, requiring no differentiability or small-step Taylor expansion of $\mathcal{U}$) is
$$
I_{\mathcal{U}} \triangleq U_{++} - U_{+-} - U_{-+} + U_{--}.
$$
The corresponding **additive-update counterfactual** is
$$
U_{\text{add}} \triangleq U_{+-} + U_{-+} - U_{--} = U_{++} - I_{\mathcal{U}}.
$$
Notice that $I_{\mathcal{U}} = 0$ if and only if $\mathcal{U}(S_t; u_1, u_2)$ is strictly additive in $(u_1, u_2)$ (i.e., $U_{++} = U_{\text{add}}$).

### Theorem 1.2 (Exact Non-Taylor Decomposition of the Four-Corner Output Difference)
Define the observed four-corner output difference
$$
I_f \triangleq f(W_t + U_{++}) - f(W_t + U_{+-}) - f(W_t + U_{-+}) + f(W_t + U_{--}).
$$
Adding and subtracting $f(W_t + U_{\text{add}})$ yields the **exact, non-asymptotic identity**:
$$
\boxed{I_f = I_{\text{learning}} + I_{\text{readout}}}
$$
where:
1. **Pure Learning-Operator Interaction Term**:
$$
I_{\text{learning}} \triangleq f(W_t + U_{++}) - f(W_t + U_{\text{add}}) = \left(\int_0^1 J_f\!\left(W_t + U_{\text{add}} + \tau I_{\mathcal{U}}\right) d\tau\right) I_{\mathcal{U}},
$$
which vanishes **identically** ($I_{\text{learning}} \equiv 0$) whenever $I_{\mathcal{U}} = 0$, regardless of step size or network nonlinearity.
2. **Pure Readout-Curvature Contamination Term**:
$$
I_{\text{readout}} \triangleq f(W_t + U_{\text{add}}) - f(W_t + U_{+-}) - f(W_t + U_{-+}) + f(W_t + U_{--}),
$$
which depends **only** on the additive updates $(U_{+-}, U_{-+}, U_{--})$ and the nonlinearity (Hessian and higher-order curvature) of $f$. In the small-step regime, $I_{\text{readout}} = \frac{1}{2} D^2 f(W_t)[\Delta_1, \Delta_2] + O(\|U\|^3)$, where $\Delta_1 = U_{+-} - U_{--}$ and $\Delta_2 = U_{-+} - U_{--}$.

### Corollary 1.3 (Consequence for Zero-Interaction Negative Controls & Black-Box Inversion)
- **Why naive four-corner output differencing fails**: Even when the learning operator has strictly zero interaction ($I_{\mathcal{U}} = 0$), a nonlinear neural network produces $I_f = I_{\text{readout}} \neq 0$. Without separating $I_{\text{readout}}$, any output-only test confuses readout curvature with learning-operator interaction.
- **White-box vs. Black-box boundary**: Computing $f(W_t + U_{\text{add}})$ directly is a **white-box** verification because it requires forming $U_{\text{add}}$ in parameter space. A **black-box** inverse estimator that only observes $(f(W_t + U_{\pm\pm}))$ and a local linear Jacobian $J_0 = J_f(W_t)$ incurs two distinct error sources under large real AdamW steps:
  1. **Readout curvature bias**: $I_{\text{readout}}$ leaks into $I_f$;
  2. **Jacobian drift & AdamW preconditioning rotation**: $\int_0^1 J_f(W_t + U_{\text{add}} + \tau I_{\mathcal{U}})\,d\tau \neq J_0$, and adaptive denominators $(v_t + \epsilon)^{-1/2}$ rotate $I_{\mathcal{U}}$ outside the static initial gradient span $Q_0$.

---

## 2. Full $3 \times 3$ Cross-Observability Geometry (R1)

Suppose three pretraining data regimes $i \in \{D_0, D_4, D_5\}$ yield parameter states $W^{(i)}$ and corresponding local readout Jacobians $J^{(j)} = J_f(W^{(j)})$ (with receiver $j \in \{D_0, D_4, D_5\}$).

In a single-arm diagonal test $(i, i)$, source-update geometry and receiver-readout geometry are confounded. In **R1**, we decouple them by applying a **fixed** parameter update $\Delta w^{(i)}$ drawn from Source $i$'s orthonormalized gradient basis $Q_{\text{src}}^{(i)} \in \mathbb{R}^{P \times K}$ (normalized to identical RMS amplitude across all 9 cells) to Receiver $j$'s weights $W^{(j)}$:
$$
\Delta y^{(i \to j)} = f\!\left(W^{(j)} + \Delta w^{(i)}\right) - f\!\left(W^{(j)}\right) \approx A^{(i \to j)} c^{(i)} + r^{(i \to j)},
$$
where $A^{(i \to j)} = J^{(j)} Q_{\text{src}}^{(i)} \in \mathbb{R}^{M \times K}$ is the **cross-observability operator** and $r^{(i \to j)}$ is the finite-step readout nonlinearity.

The minimum singular value $\sigma_{\min}\!\left(A^{(i \to j)}\right)$ and the inversion accuracy $R^2(i \to j)$ on held-out updates distinguish three competing structural hypotheses:
1. **Universal Receiver Conditioning (Column Effect)**: A data regime $j^*$ improves inversion across *all* update sources $i \in \{D_0, D_4, D_5\}$ ($\min_i R^2(i \to j^*) \gg \min_i R^2(i \to j)$).
2. **Diagonal Matching (Source–Receiver Alignment)**: Only $i = j$ achieves high $R^2$, while off-diagonal cells $i \neq j$ degrade.
3. **Update-Source Regularity (Row Effect)**: Updates $\Delta w^{(i)}$ generated from source $i$ are intrinsically easier to invert regardless of receiver $j$.

---

## 3. Dynamic-Gradient Operator Inversion (R3)

Previous static-subspace inversions assumed a fixed gradient basis $G_0 = G(W_0, D_0)$:
$$
\Delta W_t \approx G_0\, a(u_t, H_t).
$$
Under real multi-step training, weights $W_t$ move, and the live gradient basis $G(W_t, D_t) \in \mathbb{R}^{P \times K}$ rotates continuously away from $Q_0 = \operatorname{orth}(G_0)$.

We quantify this drift via the **static-subspace energy coverage**:
$$
\rho_0(t) \triangleq \frac{\left\| Q_0 Q_0^\top \Delta W_t \right\|_2^2}{\left\| \Delta W_t \right\|_2^2} \in [0, 1].
$$
When $\rho_0(t) < 1$, any static-basis model is strictly upper-bounded in parameter reconstruction by $\rho_0(t)$. In **R3**, we replace $G_0$ with the **live dynamic gradient basis** $G_t = G(W_t, D_t)$ recomputed at each evolved weight state $W_t$:
$$
\Delta W_t = \mathcal{U}(W_t, D_t, H_t) = G(W_t, D_t)\, a(u_t, H_t),
$$
and invert the unknown nonlinear coefficient law $a(u_t, H_t)$ (and momentum decay $\beta$) using only output-difference measurements across evolved states, evaluating both per-step dynamic parameter projection $R^2$ and direction cosine on unseen $(W_t, D_t, u_t)$.

---

## 4. Free-Evolving Coupled Weight–Optimizer Dynamics (R4)

In real training, weight evolution and optimizer state evolution are coupled in closed loop:
$$
S_{t+1} = \mathcal{T}_{\text{true}}(S_t, D_t), \qquad S_t = (W_t, m_t),
$$
where:
$$
g_t = G(W_t, D_t)\, a_{\text{true}}(u_t, s_t), \qquad m_{t+1} = \beta_{\text{true}}\, m_t + (1 - \beta_{\text{true}})\, g_t, \qquad W_{t+1} = W_t - \eta\, m_{t+1}.
$$
Here $s_t$ is a state-dependent signal computed from the *current* weights $W_t$, so any error in $\hat{W}_t$ feeds back into both the live gradient basis $G(\hat{W}_t, D_t)$ and the momentum state $\hat{m}_{t+1}$.

In **R4 (Zero Teacher Forcing)**, the learned simulator $\widehat{\mathcal{T}}$ is rolled out autonomously from $S_0 = (W_0, 0)$:
$$
\hat{S}_{t+1} = \widehat{\mathcal{T}}(\hat{S}_t, D_t) = \left(\hat{W}_t - \eta\, \hat{m}_{t+1},\; \hat{\beta}\, \hat{m}_t + (1 - \hat{\beta})\, G(\hat{W}_t, D_t)\, \hat{a}(u_t, \hat{s}_t)\right),
$$
with **zero resets** to $W_t$ or $m_t$ across $t = 1, \dots, T$ ($T = 16$ on real `Ouro-1.4B` FP32; $T = 32$ across 12 seeds on `Shared 4-Loop`).

To rule out mere trajectory memorization, we evaluate:
1. **Unseen-probe output trajectory $R^2(t)$** comparing $f(\hat{W}_t) - f(W_0)$ against $f(W_t) - f(W_0)$ against three baselines (`Linear`, `No-History`, `Persistence`);
2. **Evolved-state counterfactual interaction prediction**: at the evolved state $t = 16$, we query the autonomous simulator $\widehat{\mathcal{T}}$ on an unseen four-corner perturbation at $(\hat{W}_{16}, \hat{m}_{16})$ and measure its direction cosine against the true four-corner interaction at $(W_{16}, m_{16})$.
