#!/usr/bin/env python3
"""
Shared-Latent-Operator Inversion — Track 1 (Shared 4-Loop vs Untied 4-Layer, 6 seeds).
    U_hat(u) = Q_sub C phi(u)  in R^P,   min_C sum_{i,r} || (J_r Q_sub) C phi(u_i) - R_r(u_i) ||^2 + lam ||C||_F^2

STRICT APPLES-TO-APPLES COMPARISON of fitting the SAME parameter-space operator U_hat(u) using:
  - U_last  (only depth-4 observations: 6 equations/step for d_s=12 parameter dims -> underdetermined!)
  - U_4loop (all 4 depths jointly:     24 equations/step for d_s=12 parameter dims -> overdetermined!)

Evaluates BOTH U_last and U_4loop on 3 IDENTICAL targets on BRAND-NEW UNSEEN D_new:
  - Target A (Param Subspace):  R^2( Q_sub^T Delta W_true(D_new),  C phi(D_new) )
  - Target B (Same Loop-4):     R^2( R_4^true(D_new),              J_4 U_hat(D_new) )
  - Target C (UNSEEN PROBES!):  R^2( R_4^new_probe(D_new),         J_4^new_probe U_hat(D_new) )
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
    def __init__(self, shared=True, d_model=64, n_heads=4, n_depth=4):
        super().__init__()
        self.shared = shared
        self.n_depth = n_depth
        self.pos_emb = nn.Embedding(8, d_model)
        self.base_tok = nn.Embedding(8, d_model)
        self.enc_x = nn.Linear(1, d_model)
        self.enc_y = nn.Linear(1, d_model)
        if shared:
            self.shared_block = TransformerBlock(d_model, n_heads)
        else:
            self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads) for _ in range(n_depth)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 4, bias=False)

    def build_seq(self, xy, is_audit=False):
        B = xy.size(0)
        t0 = self.base_tok(torch.zeros(B, dtype=torch.long, device=xy.device))
        tx = self.enc_x(xy[:, 0:1])
        ty = self.enc_y(xy[:, 1:2])
        t3 = self.base_tok(torch.full((B,), 1, dtype=torch.long, device=xy.device))
        q_id = 3 if is_audit else 2
        t4 = self.base_tok(torch.full((B,), q_id, dtype=torch.long, device=xy.device))
        seq = torch.stack([t0, tx, ty, t3, t4], dim=1)
        return seq + self.pos_emb(torch.arange(5, device=xy.device).unsqueeze(0))

    def forward_all_depths(self, xy, is_audit=False):
        x = self.build_seq(xy, is_audit=is_audit)
        outs = []
        for d in range(self.n_depth):
            blk = self.shared_block if self.shared else self.blocks[d]
            x = blk(x)
            outs.append(self.head(self.ln_f(x))[:, -1, :])
        return outs


def pretrain_neutral(model, rng, steps=100, lr=3e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    for _ in range(steps):
        xy = torch.tensor(rng.uniform(-1.0, 1.0, size=(32, 2)), dtype=torch.float32, device=DEVICE)
        opt.zero_grad()
        lg_t = model.forward_all_depths(xy, is_audit=False)[-1][:, :2]
        lg_a = model.forward_all_depths(xy, is_audit=True)[-1][:, 2:]
        loss = (
            0.5 * F.cross_entropy(lg_t, torch.zeros(32, dtype=torch.long, device=DEVICE))
            + 0.5 * F.cross_entropy(lg_t, torch.ones(32, dtype=torch.long, device=DEVICE))
            + 0.5 * F.cross_entropy(lg_a, torch.zeros(32, dtype=torch.long, device=DEVICE))
            + 0.5 * F.cross_entropy(lg_a, torch.ones(32, dtype=torch.long, device=DEVICE))
        )
        loss.backward()
        opt.step()
    return model


def flat_params(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def flat_grad(scalar, params):
    gs = torch.autograd.grad(scalar, params, retain_graph=False, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(gs, params)]).detach()


def get_4depth_obs(model, probe_xy):
    model.eval()
    with torch.no_grad():
        d_lgs = model.forward_all_depths(probe_xy, is_audit=True)
        return np.stack([(lg[:, 2] - lg[:, 3]).cpu().numpy().astype(np.float64) for lg in d_lgs], axis=0)  # [4, M]


def build_subspace_and_jacobians(base_model, probe_fit, probe_new, rng, d_sub=12):
    """
    PRE-RL (ZERO knowledge of hidden operator!):
      1) Builds observable task-gradient subspace Q_sub in R^{P x d_sub} from 32 neutral task gradients.
      2) Computes exact projected Jacobians:
         A_4loop = J_fit_all @ Q_sub   in R^{(4*M_fit) x d_sub}
         A_last  = J_fit_last @ Q_sub  in R^{M_fit x d_sub}
         A_new   = J_new_last @ Q_sub  in R^{M_new x d_sub}  (for BRAND-NEW UNSEEN PROBES!)
    """
    base_model.eval()
    params = list(base_model.parameters())

    # 1) Neutral task gradient subspace (ZERO knowledge of hidden operator!)
    G_neu = []
    pts = rng.uniform(-1.0, 1.0, size=(32, 2))
    for u in pts:
        ut = torch.tensor(u[None, :], dtype=torch.float32, device=DEVICE)
        base_model.zero_grad()
        lp = F.log_softmax(base_model.forward_all_depths(ut, is_audit=False)[-1][:, :2], dim=-1)[0, 0]
        G_neu.append(flat_grad(lp, params))
    G_mat = torch.stack(G_neu, dim=1)  # [P, 32]
    # Thin SVD on GPU to get orthonormal Q_sub [P, d_sub]
    U_svd, _, _ = torch.linalg.svd(G_mat, full_matrices=False)
    Q_sub = U_svd[:, :d_sub]  # [P, d_sub]

    # 2) Compute J_fit (4 depths × M_fit) and J_new (depth 4 × M_new) projected onto Q_sub!
    def jac_proj(pxy, depths):
        rows = []
        for d in depths:
            for j in range(len(pxy)):
                base_model.zero_grad()
                lg = base_model.forward_all_depths(pxy[j:j+1], is_audit=True)[d][0]
                g = flat_grad(lg[2] - lg[3], params)
                rows.append((g @ Q_sub).cpu().numpy().astype(np.float64))
        return np.stack(rows, axis=0)

    A_4loop = jac_proj(probe_fit, [0, 1, 2, 3])  # [24, d_sub]
    A_last = A_4loop[18:, :]                     # [6, d_sub]
    A_new = jac_proj(probe_new, [3])             # [6, d_sub]
    return Q_sub, A_4loop, A_last, A_new


def op1_smooth_cubic(u):
    x, y = u[:, 0], u[:, 1]
    return 0.8 * x + 0.6 * (x ** 2) - 0.4 * (x ** 3) + 0.9 * x * y - 0.3 * (y ** 2)


def op2_nonsmooth_clip(u):
    x, y = u[:, 0], u[:, 1]
    return np.clip(1.4 * x - 0.3, -0.6, 0.6) + 0.7 * ((x * y > 0.15).astype(np.float64) - 0.5)


def op3_group_softmax(u):
    x, y = u[:, 0], u[:, 1]
    raw = 1.6 * x + 0.5 * x * y
    e = np.exp(raw - np.max(raw))
    return (e - np.mean(e)) / (np.std(e) + 0.15)


def run_hidden_op(base_model, op_name, D_batch, eta=0.02):
    m = copy.deepcopy(base_model)
    m.train()
    if op_name in ("Op1_smooth_cubic", "Op2_nonsmooth_clip"):
        u = np.atleast_2d(D_batch)
        A = op1_smooth_cubic(u) if op_name == "Op1_smooth_cubic" else op2_nonsmooth_clip(u)
        m.zero_grad()
        lp = F.log_softmax(m.forward_all_depths(torch.tensor(u, dtype=torch.float32, device=DEVICE), is_audit=False)[-1][:, :2], dim=-1)[:, 0]
        (-(torch.tensor(A, dtype=torch.float32, device=DEVICE) * lp).mean()).backward()
        with torch.no_grad():
            for p in m.parameters():
                if p.grad is not None:
                    p.add_(p.grad, alpha=-eta)
        return m

    elif op_name == "Op3_softmax_gradclip":
        u = np.asarray(D_batch, dtype=np.float64)
        A = op3_group_softmax(u)
        m.zero_grad()
        lp = F.log_softmax(m.forward_all_depths(torch.tensor(u, dtype=torch.float32, device=DEVICE), is_audit=False)[-1][:, :2], dim=-1)[:, 0]
        (-(torch.tensor(A, dtype=torch.float32, device=DEVICE) * lp).mean()).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), max_norm=0.25)
        with torch.no_grad():
            for p in m.parameters():
                if p.grad is not None:
                    p.add_(p.grad, alpha=-eta)
        return m

    elif op_name == "Op4_volterra_2step":
        up, uc = np.atleast_2d(D_batch[0]), np.atleast_2d(D_batch[1])
        params = list(m.parameters())

        def gg(u_one):
            A = op1_smooth_cubic(u_one)
            m.zero_grad()
            lp = F.log_softmax(m.forward_all_depths(torch.tensor(u_one, dtype=torch.float32, device=DEVICE), is_audit=False)[-1][:, :2], dim=-1)[:, 0]
            (-(torch.tensor(A, dtype=torch.float32, device=DEVICE) * lp).mean()).backward()
            return [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in params]

        gp, gc = gg(up), gg(uc)
        with torch.no_grad():
            for p, g1, g2 in zip(params, gp, gc):
                p.add_(g2 + 0.65 * g1 + 0.45 * torch.tanh(3.0 * g2) * torch.tanh(3.0 * g1), alpha=-eta)
        return m
    raise ValueError(op_name)


def feat_unified_2d(U):
    x, y = U[:, 0], U[:, 1]
    base = np.column_stack([np.ones_like(x), x, y, x ** 2, x * y, y ** 2, x ** 3, (x ** 2) * y, x * (y ** 2), y ** 3])
    splines = []
    for k in (-0.6, -0.2, 0.2, 0.6):
        splines.append(np.maximum(0.0, x - k))
        splines.append(np.maximum(0.0, y - k))
        splines.append(np.maximum(0.0, x * y - k * 0.5))
    return np.column_stack([base] + splines)


def feat_volterra_2step(U4):
    up, uc = U4[:, :2], U4[:, 2:]
    def c3(U):
        x, y = U[:, 0], U[:, 1]
        return np.column_stack([np.ones_like(x), x, y, x ** 2, x * y, y ** 2, x ** 3, (x ** 2) * y, x * (y ** 2), y ** 3])
    fc, fp = c3(uc), c3(up)[:, 1:]
    cross = [uc[:, i] * up[:, j] for i in range(2) for j in range(2)]
    cross += [(uc[:, i] ** 2) * up[:, j] for i in range(2) for j in range(2)]
    cross += [uc[:, i] * (up[:, j] ** 2) for i in range(2) for j in range(2)]
    return np.column_stack([fc, fp] + cross)


def fit_shared_latent_C(A_obs, Phi_tr, Y_tr):
    """
    Solves the TRUE Shared-Latent-Operator problem:
        min_C  || A_obs C Phi_tr^T - Y_tr^T ||_F^2  +  lam_A ||C||_F^2
    where A_obs in R^{D_obs x d_sub}, Phi_tr in R^{N x K}, Y_tr in R^{N x D_obs}, C in R^{d_sub x K}.
    Exact closed-form via SVD of A_obs and Phi_tr (Sylvester / Kronecker ridge!), choosing lam via 5-fold CV!
    """
    N, K = Phi_tr.shape
    D_obs, d_sub = A_obs.shape

    # SVD of A_obs = U_a diag(s_a) V_a^T
    Ua, sa, Vta = np.linalg.svd(A_obs, full_matrices=False)  # sa: [r_a]
    # 5-fold CV over (lam_a, lam_k) to pick optimal regularization on training observations ONLY
    s_a_max = float(sa[0] ** 2) + 1e-12
    folds = np.array_split(np.arange(N), 5)

    def solve_C(Phi_f, Y_f, lam):
        # Solve min_C || A_obs C Phi_f^T - Y_f^T ||_F^2 + lam ||C||_F^2
        # Using SVD of A_obs and Phi_f: in spectral coords, C_tilde_{ij} = (sa_i * sp_j / (sa_i^2 * sp_j^2 + lam)) * Z_{ij}
        Up, sp, Vtp = np.linalg.svd(Phi_f, full_matrices=False)
        Z = Ua.T @ Y_f.T @ Up  # [r_a, r_p]
        denom = (sa[:, None] ** 2) * (sp[None, :] ** 2) + lam
        C_spec = (sa[:, None] * sp[None, :] / denom) * Z
        return Vta.T @ C_spec @ Vtp  # [d_sub, K]

    s_p_max = float(np.linalg.svd(Phi_tr, compute_uv=False)[0] ** 2) + 1e-12
    best_lam, best_cv = 1e-4 * s_a_max * s_p_max, float("inf")
    for mult in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
        lam = mult * s_a_max * s_p_max
        cv_err = 0.0
        for fi in range(5):
            val_idx = folds[fi]
            tr_idx = np.concatenate([folds[j] for j in range(5) if j != fi])
            C_f = solve_C(Phi_tr[tr_idx], Y_tr[tr_idx], lam)
            Y_pred = (A_obs @ C_f @ Phi_tr[val_idx].T).T
            cv_err += float(np.sum((Y_tr[val_idx] - Y_pred) ** 2))
        if cv_err < best_cv:
            best_cv, best_lam = cv_err, lam

    return solve_C(Phi_tr, Y_tr, best_lam)


def r2_mat(Y_true, Y_pred):
    mse = float(np.mean((Y_true - Y_pred) ** 2))
    var = float(np.mean((Y_true - np.mean(Y_true, axis=0, keepdims=True)) ** 2)) + 1e-18
    return float(1.0 - mse / var)


def main():
    t0 = time.time()
    n_seeds = 6
    eta = 0.02
    d_sub = 12

    g1d = np.linspace(-1.0, 1.0, 5)
    U_grid = np.array([[x, y] for x in g1d for y in g1d], dtype=np.float64)
    offsets = np.array([[-0.3, -0.2], [0.3, -0.2], [-0.3, 0.2], [0.3, 0.2]])

    results = {"Shared_4Loop": [], "Untied_4Layer": []}

    for seed in range(n_seeds):
        for arch, is_shared in [("Shared_4Loop", True), ("Untied_4Layer", False)]:
            torch.manual_seed(13000 + seed)
            np.random.seed(13000 + seed)
            rng = np.random.default_rng(13000 + seed)

            base = ContinuousFourDepthModel(shared=is_shared).to(DEVICE)
            base = pretrain_neutral(base, rng, steps=100, lr=3e-3)
            w0 = flat_params(base)

            # 6 fitting probes + 6 BRAND-NEW UNSEEN probes!
            probe_fit = torch.tensor(rng.uniform(-1.0, 1.0, size=(6, 2)), dtype=torch.float32, device=DEVICE)
            probe_new = torch.tensor(rng.uniform(-1.0, 1.0, size=(6, 2)), dtype=torch.float32, device=DEVICE)

            f0_fit = get_4depth_obs(base, probe_fit)         # [4, 6]
            f0_new = get_4depth_obs(base, probe_new)[3, :]   # [6]

            Q_sub, A_4loop, A_last, A_new = build_subspace_and_jacobians(base, probe_fit, probe_new, rng, d_sub=d_sub)
            U_ood = rng.uniform(-0.95, 0.95, size=(20, 2))
            U4_tr = rng.uniform(-1.0, 1.0, size=(48, 4))
            U4_te = rng.uniform(-0.95, 0.95, size=(20, 4))

            seed_ops = {}
            for op_name in ("Op1_smooth_cubic", "Op2_nonsmooth_clip", "Op3_softmax_gradclip", "Op4_volterra_2step"):
                if op_name == "Op4_volterra_2step":
                    D_tr_list = [(u[:2], u[2:]) for u in U4_tr]
                    D_te_list = [(u[:2], u[2:]) for u in U4_te]
                    Phi_tr, Phi_te = feat_volterra_2step(U4_tr), feat_volterra_2step(U4_te)
                elif op_name == "Op3_softmax_gradclip":
                    D_tr_list = [u + offsets for u in U_grid]
                    D_te_list = [u + offsets for u in U_ood]
                    Phi_tr, Phi_te = feat_unified_2d(U_grid), feat_unified_2d(U_ood)
                else:
                    D_tr_list, D_te_list = list(U_grid), list(U_ood)
                    Phi_tr, Phi_te = feat_unified_2d(U_grid), feat_unified_2d(U_ood)

                # Collect training observations
                Y_tr_4d = np.stack([(get_4depth_obs(run_hidden_op(base, op_name, d, eta=eta), probe_fit) - f0_fit).reshape(-1) for d in D_tr_list], axis=0)  # [N, 24]
                Y_tr_last = Y_tr_4d[:, 18:]  # [N, 6]

                # Fit TWO shared-latent operators on the SAME d_sub=12 parameter space:
                C_4loop = fit_shared_latent_C(A_4loop, Phi_tr, Y_tr_4d)   # [12, K]
                C_last = fit_shared_latent_C(A_last, Phi_tr, Y_tr_last)   # [12, K]

                # Collect GROUND-TRUTH OOD targets on D_new (param projection, Loop-4 fit probes, UNSEEN probes!)
                W_proj_true, R4_true, R_new_true = [], [], []
                for d in D_te_list:
                    m_after = run_hidden_op(base, op_name, d, eta=eta)
                    dw = flat_params(m_after) - w0
                    W_proj_true.append((dw @ Q_sub).cpu().numpy().astype(np.float64))
                    R4_true.append((get_4depth_obs(m_after, probe_fit) - f0_fit)[3, :])
                    R_new_true.append((get_4depth_obs(m_after, probe_new)[3, :]) - f0_new)
                W_proj_true = np.stack(W_proj_true, axis=0)  # [N_te, 12]
                R4_true = np.stack(R4_true, axis=0)          # [N_te, 6]
                R_new_true = np.stack(R_new_true, axis=0)    # [N_te, 6]

                # Predictions from U_4loop vs U_last on the EXACT SAME 3 TARGETS!
                W_pred_4 = (C_4loop @ Phi_te.T).T
                W_pred_l = (C_last @ Phi_te.T).T
                seed_ops[op_name] = {
                    "param_R2_4loop": r2_mat(W_proj_true, W_pred_4),
                    "param_R2_last":  r2_mat(W_proj_true, W_pred_l),
                    "loop4_R2_4loop": r2_mat(R4_true, (A_last @ W_pred_4.T).T),
                    "loop4_R2_last":  r2_mat(R4_true, (A_last @ W_pred_l.T).T),
                    "unseen_probe_R2_4loop": r2_mat(R_new_true, (A_new @ W_pred_4.T).T),
                    "unseen_probe_R2_last":  r2_mat(R_new_true, (A_new @ W_pred_l.T).T),
                }
            results[arch].append({"seed": seed, "ops": seed_ops})
        print(f"[Seed {seed+1}/{n_seeds}] done ({time.time()-t0:.1f}s)", flush=True)

    def mean_ci(vals):
        a = np.asarray(vals, dtype=np.float64)
        return float(np.mean(a)), 1.96 * float(np.std(a, ddof=1) / np.sqrt(len(a)))

    summary = {}
    for arch in ("Shared_4Loop", "Untied_4Layer"):
        summary[arch] = {}
        for op_name in results[arch][0]["ops"].keys():
            summary[arch][op_name] = {
                k: mean_ci([r["ops"][op_name][k] for r in results[arch]])
                for k in results[arch][0]["ops"][op_name].keys()
            }

    out = {"experiment": "shared_latent_operator_track1", "elapsed_sec": time.time() - t0, "n_seeds": n_seeds, "summary": summary}
    os.makedirs("/home/ma-user/open_operator/results", exist_ok=True)
    out_path = "/home/ma-user/open_operator/results/track1_shared_latent.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== TRACK 1: SHARED-LATENT-OPERATOR INVERSION (EXACT SAME TARGETS, 6 SEEDS ± 95% CI) ===")
    for op_name in ("Op1_smooth_cubic", "Op2_nonsmooth_clip", "Op3_softmax_gradclip", "Op4_volterra_2step"):
        print(f"\n--- {op_name} ---")
        for arch in ("Shared_4Loop", "Untied_4Layer"):
            s = summary[arch][op_name]
            print(
                f"  {arch:14s} | ParamSub R2: 4L={s['param_R2_4loop'][0]:+.4f} vs Last={s['param_R2_last'][0]:+.4f} | "
                f"Loop4 R2: 4L={s['loop4_R2_4loop'][0]:+.4f} vs Last={s['loop4_R2_last'][0]:+.4f} | "
                f"UNSEEN_PROBE R2: 4L={s['unseen_probe_R2_4loop'][0]:+.4f}±{s['unseen_probe_R2_4loop'][1]:.4f} vs Last={s['unseen_probe_R2_last'][0]:+.4f}±{s['unseen_probe_R2_last'][1]:.4f}"
            )
    print(f"\nSaved to {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
