# Inverse Taylor Learning Spectrometer: Unified Mathematical Formulation (P1–P3)

## 1. Inverse Taylor Expansion of an Unknown Learning Operator
Let $\Delta W = \mathcal{U}(u) \in \mathbb{R}^P$ be an unknown nonlinear learning operator parameterized by observable batch attributes $u = (x, y, \dots)$. Expanding in the exact Taylor monomial basis
$$\phi(x, y) = \Big[1,\; x,\; y,\; \tfrac{1}{2}x^2,\; xy,\; \tfrac{1}{2}y^2,\; \tfrac{1}{6}x^3,\; \tfrac{1}{2}x^2 y,\; \tfrac{1}{2}x y^2,\; \tfrac{1}{6}y^3\Big]^\top$$
within an independently calibrated orthonormal subspace $V \in \mathbb{R}^{P \times d_{\text{sub}}}$ yields
$$\widehat{\mathcal{U}}(u) = V C \phi(u), \qquad \operatorname{vec}(Y) \approx (\Phi \otimes A_R)\operatorname{vec}(C),$$
where columns $c_1, c_2, c_3, c_4, c_5, \dots$ of $C \in \mathbb{R}^{d_{\text{sub}} \times 10}$ directly estimate the exact parameter-space partial derivatives $\partial_x \mathcal{U}, \partial_y \mathcal{U}, \partial_{xx}\mathcal{U}, \partial_{xy}\mathcal{U}, \partial_{yy}\mathcal{U}$ at the origin.

## 2. Disentangling Operator Interaction from Readout Curvature
For functional observations $R(u) = f(W + \mathcal{U}(u)) - f(W)$, the mixed second derivative obeys:
$$\frac{\partial^2 R}{\partial x \partial y} = \underbrace{J_f \frac{\partial^2 \mathcal{U}}{\partial x \partial y}}_{\text{True Operator Interaction}} + \underbrace{D^2 f\left[\frac{\partial \mathcal{U}}{\partial x}, \frac{\partial \mathcal{U}}{\partial y}\right]}_{\text{Model Readout Curvature}}.$$
Two complementary mechanisms eliminate false-positive interactions when $\partial_{xy}\mathcal{U} = 0$:
1. **Data-Induced Readout Linearization (`D4_prospective`)**: Reduces $\|D^2 f\|$ in the observable channel (`rel_obs_resid` drops `6×` from `0.379 → 0.062`, cutting naive false-positive ratio `167×` on `Ouro-1.4B`).
2. **Curvature-Subtracted Inverse Taylor (CS-IT)**: Explicitly subtracts the real forward-pass curvature residual $R_{\text{curv}}(u) = [f(W + V\hat{z}(u)) - f(W)] - A_R \hat{z}(u)$ before re-solving for $C$.

## 3. Target-Aligned Information & Bayesian Posterior Covariance (P2 — Corrected)
Given observation model $y = A_R z + \varepsilon$ with $\varepsilon \sim \mathcal{N}(0, \Sigma_\varepsilon)$ and prior $z \sim \mathcal{N}(0, \Sigma_z)$, the exact Gaussian-linear **posterior covariance** is:
$$\Sigma_{\text{post}} = \Big(\Sigma_z^{-1} + A_R^\top \Sigma_\varepsilon^{-1} A_R\Big)^{-1},$$
and the optimal Loop observation selection problem under compute budget $B$ is:
$$\min_{Q, R, \mathcal{P}} \operatorname{tr}(\Sigma_{\text{post}}) \quad \text{s.t.} \quad \operatorname{Cost}(R, \mathcal{P}) \le B.$$
Note that $\operatorname{tr}(\mathcal{I}_R^{-1} \Sigma_z)$ (reported in P2) serves as a specific $\Sigma_z$-weighted diagnostic of the frequentist inverse Fisher matrix $\mathcal{I}_R^{-1} = (A_R^\top \Sigma_\varepsilon^{-1} A_R)^{-1}$ rather than a general MSE theorem. Under this target-aligned perspective, `8Loop × 6` achieves lower $\operatorname{tr}(\mathcal{I}_R^{-1}\Sigma_z)$ (`1.54e-10` vs `1.58e-10`) and higher alignment (`0.376` vs `0.328`) than `Last × 48` at 1/4 the FLOPs.

## 4. Stochastic Operator vs. Conditional Expectation (P1B)
Under stochastic discrete minibatches $\xi$, we distinguish recovering the **conditional expectation** $\overline{\mathcal{U}}(u) = \mathbb{E}_\xi[\mathcal{U}(u, \xi)]$ from predicting a single fresh realization $\mathcal{U}(u, \xi)$. By bias-variance decomposition, $R^2$ against $\mathcal{U}(u, \xi)$ is bounded above by $1 - \operatorname{Var}_\xi(\mathcal{U}) / \operatorname{Var}_{u,\xi}(\mathcal{U})$, making calibrated predictive intervals $\widehat{\overline{\mathcal{U}}}(u) \pm z_{0.975}\hat{\sigma}_\xi(u)$ the principled metric for stochastic training.

## 5. Strict Counterfactual Retention & Pre-RL Frozen-Reference Drift-Projected Decoding (P3 — Clarified Permission Scope)
Define the strict counterfactual weight difference $\delta W_t^{\text{RL}} = W_t^{\text{RL+SFT}} - W_t^{\text{SFT control}}$ under identical continuation batches, randomness, and optimizer initialization. Using a **frozen pre-RL reference $f(W_0)$** and **zero test-time control model** (distinct from strictly anchor-free Permission C without $f(W_0)$), we calibrate the principal ordinary-continuation readout drift subspace $U_{\text{drift}} \in \mathbb{R}^{RM \times k}$ *before* RL from unlabeled continuation runs, form the orthogonal projector $P_\perp = I - U_{\text{drift}} U_{\text{drift}}^\top$, and decode via:
$$\hat{z}_{\text{driftProj}} = (P_\perp A_R)^+ P_\perp \big(f(W_t) - f(W_0)\big).$$
This frozen-reference decoder recovers early RL credit at `+0.8090` after 64 steps of unseen-domain AdamW continuation (`128.6×` weight displacement) on real `Ouro-1.4B` even when raw weight-space direction cosine has rotated to `+0.1624`.
