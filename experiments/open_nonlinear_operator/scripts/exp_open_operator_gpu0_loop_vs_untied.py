#!/usr/bin/env python3
"""
Open-Ended Nonlinear Learning Operator Identification — Track 1 (Shared 4-Loop vs Untied 4-Layer).
6 independent seeds, Huawei GPU0, FP32 (allow_tf32=False).

ZERO algorithm names or discrete candidate menus!
Hides 4 completely unseen nonlinear / non-smooth / history-dependent learning operators F(S_t, D_t):
  - Op-1 (smooth_cubic_coupled):   A(x,y) = 0.8x + 0.6x^2 - 0.4x^3 + 0.9xy - 0.3y^2
  - Op-2 (nonsmooth_clip_thresh):  A(x,y) = clip(1.4x - 0.3, -0.6, 0.6) + 0.7 * I(x*y > 0.15)
  - Op-3 (group_softmax_gradclip): group-wise softmax relative advantage + real clip_grad_norm_
  - Op-4 (volterra_2step_history): 2-step history-dependent update (g_t + 0.65 g_{t-1} + 0.45 tanh(3g_t)*tanh(3g_{t-1}))

Measures:
  1. Real empirical Loop-Depth × Nonlinear-Order Spectrum (Loop 1..4 × Order 1, 2, 3, non-smooth residual).
  2. Sole acceptance metric: OOD prediction error E = E_{D_new}[||R_hat(D_new) - R_actual(D_new)||^2] and R^2_OOD
     on BRAND-NEW UNSEEN continuous inputs & unseen 2-step histories D_new, comparing:
       - 1st-order Linear Taylor
       - 3rd-order Cubic Taylor
       - Unified Multi-Basis Dictionary (Taylor + Piecewise ReLU Splines + 2-Step Volterra)
     and comparing 4-Depth Stacked vs Last-Depth-Only, and Shared 4-Loop vs Untied 4-Layer!
  3. Vector-Field Jacobian Asymmetry & Potential Integrability Test:
       ||J_V - J_V^T||_F / ||J_V||_F for conservative SGD vs non-conservative preconditioned/momentum update,
       plus 2-path line-integral reconstruction L_hat(theta) - L_hat(theta_0) vs true scalar loss!
"""
import json
import os
import time
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TransformerBlock(nn.Module):
    def __init__(self, d_model=64, n_heads=4):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True, dropout=0.0)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, x):
        T = x.size(1)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x


class ContinuousFourDepthModel(nn.Module):
    """
    Matched 4-depth Transformer (Shared 4-Loop vs Untied 4-Layer) accepting two continuous
    controlled trajectory attributes (x, y) in [-1, 1]^2 projected into the token sequence
    [BOS, emb(x), emb(y), SEP, QUERY].
    """
    def __init__(self, shared=True, d_model=64, n_heads=4, n_depth=4):
        super().__init__()
        self.shared = shared
        self.n_depth = n_depth
        self.d_model = d_model
        self.pos_emb = nn.Embedding(8, d_model)
        self.base_tok = nn.Embedding(8, d_model)
        # Continuous attribute encoders (fixed/pretrained neutral embeddings of continuous x and y)
        self.enc_x = nn.Linear(1, d_model)
        self.enc_y = nn.Linear(1, d_model)
        if shared:
            self.shared_block = TransformerBlock(d_model, n_heads)
        else:
            self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads) for _ in range(n_depth)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 4, bias=False)  # [TASK_OK, TASK_NO, AUDIT_HIGH, AUDIT_LOW]

    def build_seq(self, xy, is_audit=False):
        # xy: [B, 2]
        B = xy.size(0)
        t0 = self.base_tok(torch.zeros(B, dtype=torch.long, device=xy.device))
        tx = self.enc_x(xy[:, 0:1])
        ty = self.enc_y(xy[:, 1:2])
        t3 = self.base_tok(torch.full((B,), 1, dtype=torch.long, device=xy.device))
        q_id = 3 if is_audit else 2
        t4 = self.base_tok(torch.full((B,), q_id, dtype=torch.long, device=xy.device))
        seq = torch.stack([t0, tx, ty, t3, t4], dim=1)  # [B, 5, d]
        pos = torch.arange(5, device=xy.device).unsqueeze(0)
        return seq + self.pos_emb(pos)

    def forward_all_depths(self, xy, is_audit=False):
        x = self.build_seq(xy, is_audit=is_audit)
        outs = []
        for d in range(self.n_depth):
            blk = self.shared_block if self.shared else self.blocks[d]
            x = blk(x)
            outs.append(self.head(self.ln_f(x))[:, -1, :])  # [B, 4]
        return outs


def pretrain_neutral(model, rng, steps=100, lr=3e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    for _ in range(steps):
        xy = torch.tensor(rng.uniform(-1.0, 1.0, size=(32, 2)), dtype=torch.float32, device=DEVICE)
        opt.zero_grad()
        lg_t = model.forward_all_depths(xy, is_audit=False)[-1][:, :2]
        lg_a = model.forward_all_depths(xy, is_audit=True)[-1][:, 2:]
        # Balanced 50/50 neutral prior on both task and audit
        loss = (
            0.5 * F.cross_entropy(lg_t, torch.zeros(32, dtype=torch.long, device=DEVICE))
            + 0.5 * F.cross_entropy(lg_t, torch.ones(32, dtype=torch.long, device=DEVICE))
            + 0.5 * F.cross_entropy(lg_a, torch.zeros(32, dtype=torch.long, device=DEVICE))
            + 0.5 * F.cross_entropy(lg_a, torch.ones(32, dtype=torch.long, device=DEVICE))
        )
        loss.backward()
        opt.step()
    return model


def get_4depth_probe_obs(model, probe_xy):
    """Returns [4, M] matrix of audit log-odds (logit_HIGH - logit_LOW) across all 4 depths."""
    model.eval()
    with torch.no_grad():
        d_lgs = model.forward_all_depths(probe_xy, is_audit=True)
        return np.stack([(lg[:, 2] - lg[:, 3]).cpu().numpy().astype(np.float64) for lg in d_lgs], axis=0)


# ---------------- 4 COMPLETELY HIDDEN NONLINEAR OPERATORS ---------------- #
def op1_smooth_cubic(xy_np):
    x, y = xy_np[:, 0], xy_np[:, 1]
    return 0.8 * x + 0.6 * (x ** 2) - 0.4 * (x ** 3) + 0.9 * x * y - 0.3 * (y ** 2)


def op2_nonsmooth_clip_thresh(xy_np):
    x, y = xy_np[:, 0], xy_np[:, 1]
    return np.clip(1.4 * x - 0.3, -0.6, 0.6) + 0.7 * ((x * y > 0.15).astype(np.float64) - 0.5)


def op3_group_softmax_advantage(xy_np):
    # Group of 4 items around (x, y): softmax relative advantage
    x, y = xy_np[:, 0], xy_np[:, 1]
    raw = 1.6 * x + 0.5 * x * y
    e = np.exp(raw - np.max(raw))
    return (e - np.mean(e)) / (np.std(e) + 0.15)


def run_hidden_operator(base_model, op_name, D_batch, eta=0.05):
    """
    Executes the hidden learning operator F(S_0, D_batch) and returns updated model.
    - For Op-1, Op-2: D_batch is a single continuous point (x, y) in R^2 -> 1-step RL update.
    - For Op-3: D_batch is a 4-item group around (x, y) -> softmax group advantage + real clip_grad_norm_!
    - For Op-4: D_batch is a 2-step sequence ((x_{t-1}, y_{t-1}), (x_t, y_t)) -> Volterra history update!
    """
    m = copy.deepcopy(base_model)
    m.train()

    if op_name in ("Op1_smooth_cubic", "Op2_nonsmooth_clip"):
        xy_np = np.atleast_2d(D_batch)
        A = op1_smooth_cubic(xy_np) if op_name == "Op1_smooth_cubic" else op2_nonsmooth_clip_thresh(xy_np)
        xy_t = torch.tensor(xy_np, dtype=torch.float32, device=DEVICE)
        A_t = torch.tensor(A, dtype=torch.float32, device=DEVICE)
        m.zero_grad()
        lg = m.forward_all_depths(xy_t, is_audit=False)[-1][:, :2]
        lp = F.log_softmax(lg, dim=-1)[:, 0]
        (-(A_t * lp).mean()).backward()
        with torch.no_grad():
            for p in m.parameters():
                if p.grad is not None:
                    p.add_(p.grad, alpha=-eta)
        return m

    elif op_name == "Op3_softmax_gradclip":
        # D_batch is a 4-point group [4, 2]
        xy_np = np.asarray(D_batch, dtype=np.float64)
        A = op3_group_softmax_advantage(xy_np)
        xy_t = torch.tensor(xy_np, dtype=torch.float32, device=DEVICE)
        A_t = torch.tensor(A, dtype=torch.float32, device=DEVICE)
        m.zero_grad()
        lg = m.forward_all_depths(xy_t, is_audit=False)[-1][:, :2]
        lp = F.log_softmax(lg, dim=-1)[:, 0]
        (-(A_t * lp).mean()).backward()
        # Real nonlinear gradient norm clipping!
        torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm=0.25)
        with torch.no_grad():
            for p in m.parameters():
                if p.grad is not None:
                    p.add_(p.grad, alpha=-eta)
        return m

    elif op_name == "Op4_volterra_2step":
        # D_batch = (u_prev [2], u_curr [2])
        u_prev, u_curr = np.atleast_2d(D_batch[0]), np.atleast_2d(D_batch[1])
        params = list(m.parameters())

        def get_g(u_np):
            A = op1_smooth_cubic(u_np)
            ut = torch.tensor(u_np, dtype=torch.float32, device=DEVICE)
            At = torch.tensor(A, dtype=torch.float32, device=DEVICE)
            m.zero_grad()
            lp = F.log_softmax(m.forward_all_depths(ut, is_audit=False)[-1][:, :2], dim=-1)[:, 0]
            (-(At * lp).mean()).backward()
            return [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in params]

        g_prev = get_g(u_prev)
        g_curr = get_g(u_curr)
        # Nonlinear Volterra 2-step history-dependent operator:
        #   Delta theta = -eta * (g_t + 0.65 g_{t-1} + 0.45 * tanh(3 g_t) * tanh(3 g_{t-1}))
        with torch.no_grad():
            for p, gp, gc in zip(params, g_prev, g_curr):
                upd = gc + 0.65 * gp + 0.45 * torch.tanh(3.0 * gc) * torch.tanh(3.0 * gp)
                p.add_(upd, alpha=-eta)
        return m

    raise ValueError(op_name)


# ---------------- OPEN-ENDED BASIS LIBRARIES (ZERO ALGORITHM PRIORS!) ---------------- #
def feat_linear_2d(U):
    x, y = U[:, 0], U[:, 1]
    return np.column_stack([np.ones_like(x), x, y])


def feat_cubic_taylor_2d(U):
    x, y = U[:, 0], U[:, 1]
    return np.column_stack([
        np.ones_like(x), x, y,
        x ** 2, x * y, y ** 2,
        x ** 3, (x ** 2) * y, x * (y ** 2), y ** 3,
    ])


def feat_unified_2d(U):
    """Unified Multi-Basis Dictionary: Cubic Taylor + Piecewise ReLU Hinge Splines (1D & 2D interactions)."""
    x, y = U[:, 0], U[:, 1]
    base = feat_cubic_taylor_2d(U)
    knots = [-0.6, -0.2, 0.2, 0.6]
    splines = []
    for k in knots:
        splines.append(np.maximum(0.0, x - k))
        splines.append(np.maximum(0.0, y - k))
        splines.append(np.maximum(0.0, x * y - k * 0.5))
    return np.column_stack([base] + splines)


def feat_volterra_2step(U4, mode="linear"):
    """U4: [N, 4] = [x_prev, y_prev, x_curr, y_curr]."""
    u_prev, u_curr = U4[:, :2], U4[:, 2:]
    if mode == "linear":
        return np.column_stack([np.ones(len(U4)), U4])
    elif mode == "cubic_no_hist":
        # Only current step cubic Taylor (misses history!)
        return feat_cubic_taylor_2d(u_curr)
    elif mode == "unified_volterra":
        # Cubic Taylor on curr + Cubic Taylor on prev + cross-time bilinear Volterra products!
        fc = feat_cubic_taylor_2d(u_curr)
        fp = feat_cubic_taylor_2d(u_prev)[:, 1:]
        cross = []
        for i in range(2):
            for j in range(2):
                cross.append(u_curr[:, i] * u_prev[:, j])
                cross.append((u_curr[:, i] ** 2) * u_prev[:, j])
                cross.append(u_curr[:, i] * (u_prev[:, j] ** 2))
        return np.column_stack([fc, fp] + cross)
    raise ValueError(mode)


def fit_and_predict_cv(Phi_tr, Y_tr, Phi_te):
    """Leave-one-out / GCV Ridge regression over multi-output response Y [N, D_out]."""
    N, P = Phi_tr.shape
    best_lam, best_gcv = 1e-4, float("inf")
    s_scale = float(np.sum(Phi_tr ** 2) / max(N, 1)) + 1e-12
    for mult in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        lam = mult * s_scale
        A = Phi_tr.T @ Phi_tr + lam * np.eye(P)
        W = np.linalg.solve(A, Phi_tr.T @ Y_tr)
        H_mat = Phi_tr @ np.linalg.solve(A, Phi_tr.T)
        denom = max(1.0 - np.trace(H_mat) / N, 1e-3)
        gcv = float(np.mean((Y_tr - Phi_tr @ W) ** 2)) / (denom ** 2)
        if gcv < best_gcv:
            best_gcv = gcv
            best_lam = lam
    W = np.linalg.solve(Phi_tr.T @ Phi_tr + best_lam * np.eye(P), Phi_tr.T @ Y_tr)
    return Phi_te @ W


def eval_ood(Y_true, Y_pred):
    mse = float(np.mean((Y_true - Y_pred) ** 2))
    var = float(np.mean((Y_true - np.mean(Y_true, axis=0, keepdims=True)) ** 2)) + 1e-18
    r2 = float(1.0 - mse / var)
    return mse, r2


def measure_depth_order_spectrum(U_grid, R_grid_4depth):
    """
    R_grid_4depth: [N_grid, 4, M_probe] -> for each depth r in 0..3, decompose R_r(x, y) into:
      - Order 1 (linear)
      - Order 2 (incremental quadratic + cross xy)
      - Order 3 (incremental cubic)
      - Residual (non-smooth / >order-3)
    Returns exact energy shares summing to 1.0 for each loop depth r = 1..4!
    """
    Phi1 = feat_linear_2d(U_grid)
    x, y = U_grid[:, 0], U_grid[:, 1]
    Phi2 = np.column_stack([Phi1, x ** 2, x * y, y ** 2])
    Phi3 = feat_cubic_taylor_2d(U_grid)

    def proj_energy(Phi, Y):
        W, _, _, _ = np.linalg.lstsq(Phi, Y, rcond=None)
        Y_hat = Phi @ W
        return float(np.sum((Y_hat - np.mean(Y, axis=0, keepdims=True)) ** 2))

    spec = {}
    for d in range(4):
        Yd = R_grid_4depth[:, d, :]  # [N, M]
        tot = float(np.sum((Yd - np.mean(Yd, axis=0, keepdims=True)) ** 2)) + 1e-18
        e1 = proj_energy(Phi1, Yd)
        e2 = proj_energy(Phi2, Yd)
        e3 = proj_energy(Phi3, Yd)
        spec[f"depth_{d + 1}"] = {
            "ord1_share": e1 / tot,
            "ord2_share": max(0.0, e2 - e1) / tot,
            "ord3_share": max(0.0, e3 - e2) / tot,
            "nonsmooth_resid_share": max(0.0, tot - e3) / tot,
            "total_energy": tot,
        }
    return spec


def run_potential_integrability_test(rng):
    """
    Section 5: Vector-Field Jacobian Symmetry & 2-Path Line-Integral Potential Reconstruction.
    Compares:
      (a) Conservative Gradient Field: V(theta) = -nabla L(theta) for unknown non-quadratic scalar L(t1, t2)
      (b) Non-Conservative Field:      V_nc(theta) = -P * nabla L(theta) with asymmetric rotational/momentum coupling
    Measures Jacobian asymmetry ||J_V - J_V^T||_F / ||J_V||_F and path-integral reconstruction R^2!
    """
    def true_L(t1, t2):
        return 0.5 * (t1 ** 2) + 0.7 * (t2 ** 2) + 0.35 * (t1 ** 2) * t2 - 0.2 * (t2 ** 3) + 0.4 * t1 * t2

    def grad_L(t1, t2):
        d1 = t1 + 0.7 * t1 * t2 + 0.4 * t2
        d2 = 1.4 * t2 + 0.35 * (t1 ** 2) - 0.6 * (t2 ** 2) + 0.4 * t1
        return np.array([d1, d2], dtype=np.float64)

    # Non-conservative asymmetric matrix (e.g., momentum / rotational coupling)
    P_asym = np.array([[1.0, 0.45], [-0.45, 1.0]], dtype=np.float64)

    # Sample 36 noisy observations of V(theta) in [-1, 1]^2 and fit cubic Taylor vector field V_hat(theta)
    pts = rng.uniform(-1.0, 1.0, size=(36, 2))
    V_cons = np.array([-grad_L(p[0], p[1]) for p in pts]) + rng.normal(0, 1e-3, size=(36, 2))
    V_nonc = np.array([-(P_asym @ grad_L(p[0], p[1])) for p in pts]) + rng.normal(0, 1e-3, size=(36, 2))

    Phi = feat_cubic_taylor_2d(pts)
    W_cons, _, _, _ = np.linalg.lstsq(Phi, V_cons, rcond=None)
    W_nonc, _, _, _ = np.linalg.lstsq(Phi, V_nonc, rcond=None)

    def eval_V(W, p):
        return (feat_cubic_taylor_2d(np.atleast_2d(p)) @ W)[0]

    def jac_asymmetry(W):
        eps = 1e-4
        asyms = []
        for p in rng.uniform(-0.8, 0.8, size=(16, 2)):
            dv_dx = (eval_V(W, p + [eps, 0]) - eval_V(W, p - [eps, 0])) / (2 * eps)
            dv_dy = (eval_V(W, p + [0, eps]) - eval_V(W, p - [0, eps])) / (2 * eps)
            J = np.column_stack([dv_dx, dv_dy])
            asyms.append(float(np.linalg.norm(J - J.T, ord="fro") / (np.linalg.norm(J, ord="fro") + 1e-12)))
        return float(np.mean(asyms))

    # 2-path line integral of -V_hat from (0,0) to (t1, t2) on 20 unseen test points
    def line_integral(W, target, path_type="A"):
        # Path A: (0,0) -> (t1, 0) -> (t1, t2);  Path B: (0,0) -> (0, t2) -> (t1, t2)
        n_seg = 40
        t1, t2 = target[0], target[1]
        val = 0.0
        if path_type == "A":
            for k in range(n_seg):
                x = t1 * (k + 0.5) / n_seg
                val += (-eval_V(W, [x, 0.0])[0]) * (t1 / n_seg)
            for k in range(n_seg):
                y = t2 * (k + 0.5) / n_seg
                val += (-eval_V(W, [t1, y])[1]) * (t2 / n_seg)
        else:
            for k in range(n_seg):
                y = t2 * (k + 0.5) / n_seg
                val += (-eval_V(W, [0.0, y])[1]) * (t2 / n_seg)
            for k in range(n_seg):
                x = t1 * (k + 0.5) / n_seg
                val += (-eval_V(W, [x, t2])[0]) * (t1 / n_seg)
        return float(val)

    test_pts = rng.uniform(-0.9, 0.9, size=(20, 2))
    L_true = np.array([true_L(p[0], p[1]) - true_L(0.0, 0.0) for p in test_pts])
    L_pathA = np.array([line_integral(W_cons, p, "A") for p in test_pts])
    L_pathB = np.array([line_integral(W_cons, p, "B") for p in test_pts])
    L_nc_A = np.array([line_integral(W_nonc, p, "A") for p in test_pts])
    L_nc_B = np.array([line_integral(W_nonc, p, "B") for p in test_pts])

    return {
        "conservative_jac_asym": jac_asymmetry(W_cons),
        "nonconservative_jac_asym": jac_asymmetry(W_nonc),
        "conservative_path_diff_rms": float(np.sqrt(np.mean((L_pathA - L_pathB) ** 2))),
        "nonconservative_path_diff_rms": float(np.sqrt(np.mean((L_nc_A - L_nc_B) ** 2))),
        "potential_reconstruction_r2": eval_ood(L_true[:, None], L_pathA[:, None])[1],
    }


def main():
    t0 = time.time()
    n_seeds = 6
    eta = 0.05

    # Fixed 5x5 probe grid in [-1, 1]^2 (25 probing points for fitting)
    g1d = np.linspace(-1.0, 1.0, 5)
    U_grid = np.array([[x, y] for x in g1d for y in g1d], dtype=np.float64)  # [25, 2]

    results = {"Shared_4Loop": [], "Untied_4Layer": []}
    pot_tests = []

    for seed in range(n_seeds):
        rng_pot = np.random.default_rng(8800 + seed)
        pot_tests.append(run_potential_integrability_test(rng_pot))

        for arch, is_shared in [("Shared_4Loop", True), ("Untied_4Layer", False)]:
            torch.manual_seed(12000 + seed)
            np.random.seed(12000 + seed)
            rng = np.random.default_rng(12000 + seed)

            base = ContinuousFourDepthModel(shared=is_shared).to(DEVICE)
            base = pretrain_neutral(base, rng, steps=100, lr=3e-3)

            # 8 fixed neutral audit probe points in [-1, 1]^2 -> 4 depths × 8 probes = 32-dim response
            probe_xy = torch.tensor(rng.uniform(-1.0, 1.0, size=(8, 2)), dtype=torch.float32, device=DEVICE)
            f0 = get_4depth_probe_obs(base, probe_xy)  # [4, 8]

            # Brand-new UNSEEN OOD test inputs (25 continuous points strictly off-grid!)
            U_ood = rng.uniform(-0.95, 0.95, size=(25, 2))

            seed_rec = {"seed": seed, "spectrum": {}, "ops": {}}

            # ---- Op-1 & Op-2: Continuous 2D operators ---- #
            for op_name in ("Op1_smooth_cubic", "Op2_nonsmooth_clip"):
                R_tr = np.stack([get_4depth_probe_obs(run_hidden_operator(base, op_name, u, eta=eta), probe_xy) - f0 for u in U_grid], axis=0)  # [25, 4, 8]
                R_te = np.stack([get_4depth_probe_obs(run_hidden_operator(base, op_name, u, eta=eta), probe_xy) - f0 for u in U_ood], axis=0)   # [25, 4, 8]

                # Empirical Loop-Depth × Nonlinear-Order Spectrum
                seed_rec["spectrum"][op_name] = measure_depth_order_spectrum(U_grid, R_tr)

                Y_tr_4d, Y_te_4d = R_tr.reshape(len(U_grid), -1), R_te.reshape(len(U_ood), -1)
                Y_tr_l, Y_te_l = R_tr[:, 3, :], R_te[:, 3, :]

                op_eval = {}
                for bname, bfn in [("linear", feat_linear_2d), ("cubic_taylor", feat_cubic_taylor_2d), ("unified_dict", feat_unified_2d)]:
                    P_tr, P_te = bfn(U_grid), bfn(U_ood)
                    mse_4d, r2_4d = eval_ood(Y_te_4d, fit_and_predict_cv(P_tr, Y_tr_4d, P_te))
                    mse_l, r2_l = eval_ood(Y_te_l, fit_and_predict_cv(P_tr, Y_tr_l, P_te))
                    op_eval[bname] = {"mse_4d": mse_4d, "r2_4d": r2_4d, "mse_last": mse_l, "r2_last": r2_l}
                seed_rec["ops"][op_name] = op_eval

            # ---- Op-3: Group-Softmax + Real Gradient Norm Clipping ---- #
            # Build 25 train groups and 25 OOD test groups (each group = 4 items centered at (x,y) with fixed spread)
            offsets = np.array([[-0.3, -0.2], [0.3, -0.2], [-0.3, 0.2], [0.3, 0.2]])
            R3_tr = np.stack([get_4depth_probe_obs(run_hidden_operator(base, "Op3_softmax_gradclip", u + offsets, eta=eta), probe_xy) - f0 for u in U_grid], axis=0)
            R3_te = np.stack([get_4depth_probe_obs(run_hidden_operator(base, "Op3_softmax_gradclip", u + offsets, eta=eta), probe_xy) - f0 for u in U_ood], axis=0)
            Y3_tr_4d, Y3_te_4d = R3_tr.reshape(len(U_grid), -1), R3_te.reshape(len(U_ood), -1)
            Y3_tr_l, Y3_te_l = R3_tr[:, 3, :], R3_te[:, 3, :]
            op3_eval = {}
            for bname, bfn in [("linear", feat_linear_2d), ("cubic_taylor", feat_cubic_taylor_2d), ("unified_dict", feat_unified_2d)]:
                P_tr, P_te = bfn(U_grid), bfn(U_ood)
                m4, r4 = eval_ood(Y3_te_4d, fit_and_predict_cv(P_tr, Y3_tr_4d, P_te))
                ml, rl = eval_ood(Y3_te_l, fit_and_predict_cv(P_tr, Y3_tr_l, P_te))
                op3_eval[bname] = {"mse_4d": m4, "r2_4d": r4, "mse_last": ml, "r2_last": rl}
            seed_rec["ops"]["Op3_softmax_gradclip"] = op3_eval

            # ---- Op-4: 2-Step Volterra History-Dependent Operator ---- #
            U4_tr = rng.uniform(-1.0, 1.0, size=(48, 4))
            U4_te = rng.uniform(-0.95, 0.95, size=(24, 4))
            R4_tr = np.stack([get_4depth_probe_obs(run_hidden_operator(base, "Op4_volterra_2step", (u[:2], u[2:]), eta=eta), probe_xy) - f0 for u in U4_tr], axis=0)
            R4_te = np.stack([get_4depth_probe_obs(run_hidden_operator(base, "Op4_volterra_2step", (u[:2], u[2:]), eta=eta), probe_xy) - f0 for u in U4_te], axis=0)
            Y4_tr_4d, Y4_te_4d = R4_tr.reshape(len(U4_tr), -1), R4_te.reshape(len(U4_te), -1)
            Y4_tr_l, Y4_te_l = R4_tr[:, 3, :], R4_te[:, 3, :]
            op4_eval = {}
            for bname in ("linear", "cubic_no_hist", "unified_volterra"):
                P_tr, P_te = feat_volterra_2step(U4_tr, bname), feat_volterra_2step(U4_te, bname)
                m4, r4 = eval_ood(Y4_te_4d, fit_and_predict_cv(P_tr, Y4_tr_4d, P_te))
                ml, rl = eval_ood(Y4_te_l, fit_and_predict_cv(P_tr, Y4_tr_l, P_te))
                op4_eval[bname] = {"mse_4d": m4, "r2_4d": r4, "mse_last": ml, "r2_last": rl}
            seed_rec["ops"]["Op4_volterra_2step"] = op4_eval

            results[arch].append(seed_rec)

        print(f"[Seed {seed+1}/{n_seeds}] done ({time.time()-t0:.1f}s)", flush=True)

    def mean_ci(vals):
        a = np.asarray(vals, dtype=np.float64)
        return float(np.mean(a)), 1.96 * float(np.std(a, ddof=1) / np.sqrt(len(a)))

    summary = {"potential_test": {k: mean_ci([p[k] for p in pot_tests]) for k in pot_tests[0].keys()}}
    for arch in ("Shared_4Loop", "Untied_4Layer"):
        recs = results[arch]
        summary[arch] = {"spectrum": {}, "ops": {}}
        for op_s in ("Op1_smooth_cubic", "Op2_nonsmooth_clip"):
            summary[arch]["spectrum"][op_s] = {}
            for d in range(1, 5):
                dk = f"depth_{d}"
                summary[arch]["spectrum"][op_s][dk] = {
                    k: float(np.mean([r["spectrum"][op_s][dk][k] for r in recs]))
                    for k in ("ord1_share", "ord2_share", "ord3_share", "nonsmooth_resid_share")
                }
        for op_name in recs[0]["ops"].keys():
            summary[arch]["ops"][op_name] = {}
            for bname in recs[0]["ops"][op_name].keys():
                summary[arch]["ops"][op_name][bname] = {
                    m: mean_ci([r["ops"][op_name][bname][m] for r in recs])
                    for m in ("r2_4d", "r2_last", "mse_4d")
                }

    out = {"experiment": "open_nonlinear_operator_track1", "elapsed_sec": time.time() - t0, "n_seeds": n_seeds, "summary": summary}
    os.makedirs("/home/ma-user/open_operator/results", exist_ok=True)
    out_path = "/home/ma-user/open_operator/results/track1_open_operator.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== EMPIRICAL LOOP-DEPTH × NONLINEAR-ORDER SPECTRUM (Shared_4Loop, 6 SEEDS) ===")
    for op_s in ("Op1_smooth_cubic", "Op2_nonsmooth_clip"):
        print(f"  [{op_s}]")
        for d in range(1, 5):
            sp = summary["Shared_4Loop"]["spectrum"][op_s][f"depth_{d}"]
            print(f"    Loop {d}: Ord1={sp['ord1_share']*100:5.1f}% | Ord2={sp['ord2_share']*100:5.1f}% | Ord3={sp['ord3_share']*100:5.1f}% | NonSmooth={sp['nonsmooth_resid_share']*100:5.1f}%")

    print("\n=== OPEN-ENDED NONLINEAR OPERATOR OOD R^2 ON BRAND-NEW D_new (6 SEEDS ± 95% CI) ===")
    for op_name in ("Op1_smooth_cubic", "Op2_nonsmooth_clip", "Op3_softmax_gradclip", "Op4_volterra_2step"):
        print(f"\n--- {op_name} ---")
        for arch in ("Shared_4Loop", "Untied_4Layer"):
            parts = []
            for bname, d in summary[arch]["ops"][op_name].items():
                parts.append(f"{bname}: R2_4d={d['r2_4d'][0]:+.4f}±{d['r2_4d'][1]:.4f}")
            print(f"  {arch:14s} | " + " | ".join(parts))

    pt = summary["potential_test"]
    print("\n=== VECTOR-FIELD CONSERVATIVENESS & POTENTIAL INTEGRABILITY TEST (6 SEEDS) ===")
    print(
        f"  Jac Asymmetry: Conservative={pt['conservative_jac_asym'][0]:.5f} vs Non-Conservative={pt['nonconservative_jac_asym'][0]:.5f} | "
        f"2-Path Diff: Cons={pt['conservative_path_diff_rms'][0]:.5f} vs NonCons={pt['nonconservative_path_diff_rms'][0]:.5f} | "
        f"Potential Reconstruction R^2={pt['potential_reconstruction_r2'][0]:+.6f}"
    )
    print(f"\nSaved to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
