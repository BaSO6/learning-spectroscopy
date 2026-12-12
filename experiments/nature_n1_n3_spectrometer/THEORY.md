# Unified Theory: Data-Shaped Write-In, Propagation & Multi-Depth Readout ($\mathcal{M}_{Q,T,R}$)

## 1. The Unified End-to-End Observation Operator
Consider a Transformer prepared with pure Cross-Entropy SFT data $Q$, subsequently trained under an unknown stochastic learning operator $\mathcal{U}(W, D, H, \xi)$ (with conditional expectation $\overline{\mathcal{U}} = \mathbb{E}_\xi[\mathcal{U}]$), and then subjected to $T$ steps of unrelated continuation training before readout at inference depth $R$. To first order around the continuation trajectory, the end-to-end map from early learning credit to terminal probe readouts factorizes into three data-shaped operators:
$$\mathcal{M}_{Q, T, R} = J_{Q, T, R} \, P_{Q, T} \, B_Q,$$
where:
1. **$B_Q$ (Write-In Channel / Gradient Transducer)**: Maps unknown credit signals into parameter updates $\Delta W_0 = B_Q u$. Pure-CE data $Q$ (specifically the neutral synonym bridge in `D4`) aligns the column space of $B_Q$ with the observable readout subspace while reducing cross-attribute crosstalk.
2. **$P_{Q, T} = D\Phi_{T-1} \cdots D\Phi_0$ (Continuation Propagator)**: Propagates the early perturbation $\delta W_0^{\text{RL}}$ through $T$ steps of unrelated continuation training, yielding the strict counterfactual terminal difference $\delta W_T^{\text{RL}} = W_T^{\text{RL+SFT}} - W_T^{\text{SFT control}} \approx P_{Q, T} \delta W_0^{\text{RL}}$.
3. **$J_{Q, T, R}$ (Multi-Depth Recurrent Readout Operator)**: Maps terminal weight perturbations into multi-depth functional probe differences across inference loops $s = 1, \dots, R$. In a weight-shared Loop Transformer, $K_{s+1} = \frac{\partial F_W}{\partial h_s} K_s + \frac{\partial F_W}{\partial W}$ unfolds distinct observation directions without adding parameters.

---

## 2. Bayesian Posterior Covariance & Optimal Loop Observation Design (N2)
Under the observation model $y = A_R z + \varepsilon$ with $\varepsilon \sim \mathcal{N}(0, \Sigma_\varepsilon)$ and target update prior $z \sim \mathcal{N}(0, \Sigma_z)$, the exact Gaussian-linear posterior covariance is:
$$\Sigma_{\text{post}} = \Big(\Sigma_z^{-1} + A_R^\top \Sigma_\varepsilon^{-1} A_R\Big)^{-1}.$$
Optimal spectrometer design jointly selects preparation data $Q$, inference loop depth $R$, and probe set $\mathcal{P}$ under compute budget $B$:
$$\min_{Q, R, \mathcal{P}} \operatorname{tr}(\Sigma_{\text{post}}) \quad \text{s.t.} \quad \operatorname{Cost}(R, \mathcal{P}) \le B.$$

---

## 3. Inverse Taylor Operator Recovery & Cross-State Generalization (N1, N2)
Expanding $\overline{\mathcal{U}}(W, u) = V C \phi(u)$ in the exact Taylor monomial basis recovers both **direction** ($\cos(v_\alpha, \hat{v}_\alpha)$) and **relative magnitude / interaction strength** ($\|\hat{\partial}_{xy}\mathcal{U}\| / \|\hat{\partial}_x\mathcal{U}\|$). Testing whether the recovered operator $\widehat{\overline{\mathcal{U}}}$ predicts updates at an **unseen model weight state** $W' = W_0 + \Delta W_{\text{shift}}$ distinguishes memorizing a fixed checkpoint from recovering a transferable learning law.

---

## 4. The Functional History Invariant Hypothesis & Blind Multi-Direction Testing (N3)
Even when $T$ steps of continuation training rotate the raw parameter-space counterfactual vector ($\cos(\delta W_0^{\text{RL}}, P_{Q, T}\delta W_0^{\text{RL}}) \to 0$), the early credit signal remains readable whenever the composition $J_{Q, T, R} P_{Q, T} B_Q$ stays well-conditioned along a drift-orthogonal subspace $P_\perp$:
$$\hat{z}_{\text{frozen-ref}} = (P_\perp A_R)^+ P_\perp \big(f(W_T) - f(W_0)\big).$$
- **Strict Blindness Requirement**: Validating this invariant requires testing multiple **mutually opposite and orthogonal** early credit directions $\{\beta^{(1)}, \dots, \beta^{(K)}\}$ plus a **Zero-RL pure-continuation control**, ruling out any fixed prior direction in the decoder.
- **Permission Distinction**: We explicitly distinguish (i) **Frozen-Reference Decoding** (uses pre-RL $f(W_0)$, zero test-time control model) from (ii) **Strictly Anchor-Free Decoding** (no $f(W_0)$ at all, e.g., cross-loop differential $f^{(R)}(W_T) - f^{(1)}(W_T)$).
