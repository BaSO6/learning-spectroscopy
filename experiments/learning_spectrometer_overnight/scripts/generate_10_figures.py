#!/usr/bin/env python3
"""
Generate all 10 publication-grade figures for Learning Spectrometer (E0-E7).
Every figure explicitly labels Real Model Measurements, Theory, and Oracle Upper Bounds.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES_DIR = "/home/ma-user/learning_spectrometer/results"
FIG_DIR = "/home/ma-user/learning_spectrometer/figures"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "legend.fontsize": 9.2,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.dpi": 240,
})

d0 = json.load(open(f"{RES_DIR}/e0_audit.json"))
d12 = json.load(open(f"{RES_DIR}/e1_e2_small.json"))
d45 = json.load(open(f"{RES_DIR}/e4_e5_small.json"))
d67 = json.load(open(f"{RES_DIR}/e6_e7_small.json"))
douro = json.load(open(f"{RES_DIR}/e1_e3_e5_ouro.json"))
dspec = json.load(open(f"{RES_DIR}/track2_ouro_open_operator.json"))

C_BLUE = "#1f77b4"
C_ORANGE = "#e67e22"
C_GREEN = "#2ca02c"
C_RED = "#d62728"
C_PURPLE = "#7f3c8d"
C_GRAY = "#666666"
C_TEAL = "#17becf"


# ---------------- FIG 1: 2D Unknown Surface True vs Recovered + Error Heatmap (E2) ---------------- #
def make_fig01():
    viz = d12["e2"]["surface_viz_random_combo"]
    g = np.array(viz["grid_1d"])
    Zt = np.array(viz["true_surface_probe0"])
    Zp = np.array(viz["pred_surface_probe0"])
    Err = np.abs(Zt - Zp)
    r2v = viz["r2_viz"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
    vmin = min(Zt.min(), Zp.min())
    vmax = max(Zt.max(), Zp.max())

    im0 = axes[0].imshow(Zt, origin="lower", extent=[g[0], g[-1], g[0], g[-1]], vmin=vmin, vmax=vmax, cmap="viridis", aspect="auto")
    axes[0].set_title("True Hidden Operator\n(Random Combo, Real 4-Loop)")
    axes[0].set_xlabel("x"); axes[0].set_ylabel("y")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(Zp, origin="lower", extent=[g[0], g[-1], g[0], g[-1]], vmin=vmin, vmax=vmax, cmap="viridis", aspect="auto")
    axes[1].set_title(f"Recovered Surface (GP-RBF)\nIn-Domain R² = {r2v:.4f}")
    axes[1].set_xlabel("x"); axes[1].set_ylabel("y")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    im2 = axes[2].imshow(Err, origin="lower", extent=[g[0], g[-1], g[0], g[-1]], cmap="magma", aspect="auto")
    axes[2].set_title(f"Absolute Residual |True - Pred|\nMax |Err| = {Err.max():.4e}")
    axes[2].set_xlabel("x"); axes[2].set_ylabel("y")
    plt.colorbar(im2, ax=axes[2], fraction=0.046)

    fig.suptitle("Fig 1 [E2 Real Model]: Unknown Non-Prespecified 2D Operator Surface Recovery", y=1.03, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig01_unknown_2d_surface_error.png")
    plt.close(fig)


# ---------------- FIG 2: Parameter-Update Projection True vs Pred Scatter (E1) ---------------- #
def make_fig02():
    sc = d12["e1_scatter_sample"]
    yt = np.array(sc["true"]).ravel()
    y4 = np.array(sc["pred_M3_4loop"]).ravel()
    yl = np.array(sc["pred_M3_last"]).ravel()

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    lim = max(np.abs(yt).max(), np.abs(y4).max(), np.abs(yl).max()) * 1.08

    # Left: Small 4-Loop real scatter
    axes[0].scatter(yt, yl, s=16, alpha=0.45, color=C_GRAY, label="M3 Last-Loop Only")
    axes[0].scatter(yt, y4, s=18, alpha=0.70, color=C_BLUE, label="M3 Shared 4-Loop")
    axes[0].plot([-lim, lim], [-lim, lim], "k--", lw=1.2, label="Ideal y = x")
    axes[0].set_xlim(-lim, lim); axes[0].set_ylim(-lim, lim)
    axes[0].set_xlabel("True Param Projection $Q_{sub}^T \\Delta W$")
    axes[0].set_ylabel("Predicted Param Projection $\\hat{z}(D)$")
    axes[0].set_title("Small Shared 4-Loop (d_sub=16, Real Model)")
    axes[0].legend(loc="upper left")
    axes[0].grid(alpha=0.25)

    # Right: Real Ouro-1.4B d_sub=4,8,12 ParamR2 & UnseenProbeR2 bar comparison
    ds_list = ["4", "8", "12"]
    x = np.arange(len(ds_list))
    w = 0.28
    p4 = [douro["e1_ouro"][k]["M3_4loop"]["param_R2"] for k in ds_list]
    pl = [douro["e1_ouro"][k]["M3_last"]["param_R2"] for k in ds_list]
    u4 = [douro["e1_ouro"][k]["M3_4loop"]["unseen_probe_R2"] for k in ds_list]
    ul = [douro["e1_ouro"][k]["M3_last"]["unseen_probe_R2"] for k in ds_list]

    axes[1].bar(x - w/2, pl, w, color=C_GRAY, alpha=0.8, label="Ouro Last-Loop ParamR²")
    axes[1].bar(x + w/2, p4, w, color=C_BLUE, alpha=0.9, label="Ouro 4-Loop ParamR²")
    axes[1].plot(x - w/2, ul, "s--", color=C_RED, lw=1.5, ms=6, label="Ouro Last UnseenProbeR²")
    axes[1].plot(x + w/2, u4, "o-", color=C_GREEN, lw=2.0, ms=7, label="Ouro 4-Loop UnseenProbeR²")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"d_sub={k}" for k in ds_list])
    axes[1].set_ylim(-0.6, 1.15)
    axes[1].set_ylabel("R² (Higher is Better)")
    axes[1].set_title("Real Ouro-1.4B FP32: 4-Loop vs Last-Loop Inversion")
    axes[1].legend(loc="lower left", fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("Fig 2 [E1 Real Models]: Shared-Latent Parameter-Update Projection Recovery", y=1.02, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig02_param_projection_scatter.png")
    plt.close(fig)


# ---------------- FIG 3: Loop Depth x Nonlinear Order Spectrum (Real Ouro-1.4B) ---------------- #
def make_fig03():
    spec = dspec["summary"]["spectrum"]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), sharey=True)
    loops = ["loop_1", "loop_2", "loop_3", "loop_4"]
    xlabels = ["Loop 1", "Loop 2", "Loop 3", "Loop 4"]
    keys = [("ord1_share", "Order 1 (Linear)", C_BLUE),
            ("ord2_share", "Order 2 (Quadratic)", C_TEAL),
            ("ord3_share", "Order 3 (Cubic)", C_ORANGE),
            ("nonsmooth_resid_share", "Non-Smooth / Higher Resid", C_RED)]

    for ax, (op_key, title) in zip(axes, [("Op1_smooth_cubic", "Real Ouro-1.4B: Smooth Cubic Operator"),
                                          ("Op2_nonsmooth_clip", "Real Ouro-1.4B: Non-Smooth Clipping Operator")]):
        bottom = np.zeros(4)
        for k, lbl, col in keys:
            vals = np.array([spec[op_key][lp][k] * 100.0 for lp in loops])
            ax.bar(xlabels, vals, bottom=bottom, color=col, label=lbl, width=0.58)
            for i, v in enumerate(vals):
                if v >= 8.0:
                    ax.text(i, bottom[i] + v/2, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
            bottom += vals
        ax.set_title(title)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Orthogonalized Response Energy Share (%)" if ax is axes[0] else "")
        ax.grid(axis="y", alpha=0.2)

    axes[1].legend(loc="upper right", framealpha=0.92)
    fig.suptitle("Fig 3 [Real Ouro-1.4B FP32]: Loop-Depth × Nonlinear-Order Response Spectrum", y=1.02, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig03_loop_depth_nonlinear_spectrum.png")
    plt.close(fig)


# ---------------- FIG 4: 4x4 Cross-Loop Response Matrix & Effective Rank / Singular Values (E5) ---------------- #
def make_fig04():
    M_sh = np.array(d45["e5_summary"]["Shared_4Loop"]["block_norms_4x4_mean"])
    M_un = np.array(d45["e5_summary"]["Untied_4Layer"]["block_norms_4x4_mean"])
    sh_up = d45["e5_summary"]["Shared_4Loop"]["upper_tri_r_gt_s_share"][0] * 100.0
    un_up = d45["e5_summary"]["Untied_4Layer"]["upper_tri_r_gt_s_share"][0] * 100.0

    # Normalize each matrix by its total Frobenius norm for visual comparability
    M_sh_n = M_sh / (np.sum(M_sh) + 1e-12) * 100.0
    M_un_n = M_un / (np.sum(M_un) + 1e-12) * 100.0

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
    for ax, mat, title in [
        (axes[0], M_sh_n, f"Shared 4-Loop (35.1k params)\nUpper-Tri (r>s) Share = {sh_up:.1f}%"),
        (axes[1], M_un_n, f"Untied 4-Layer (135.6k params)\nUpper-Tri (r>s) Share = {un_up:.1f}%"),
    ]:
        im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=max(M_sh_n.max(), M_un_n.max()))
        ax.set_xticks(range(4)); ax.set_xticklabels([f"r={r+1}" for r in range(4)])
        ax.set_yticks(range(4)); ax.set_yticklabels([f"s={s+1}" for s in range(4)])
        ax.set_xlabel("Update Origin Step r")
        ax.set_ylabel("Probe Readout Step s")
        ax.set_title(title)
        for s in range(4):
            for r in range(4):
                col = "white" if mat[s, r] > 0.55 * max(M_sh_n.max(), M_un_n.max()) else "black"
                ax.text(r, s, f"{mat[s, r]:.1f}%", ha="center", va="center", color=col, fontsize=8.5, fontweight="bold" if r > s else "normal")
        plt.colorbar(im, ax=ax, fraction=0.046)

    # Panel 3: Real Ouro-1.4B sigma_min & eff_rank vs inference loop depth R=1..8
    Rs = [1, 2, 3, 4, 6, 8]
    er = [douro["e5_ouro_depth_extrapolation"][str(R)]["eff_rank"] for R in Rs]
    smin = [douro["e5_ouro_depth_extrapolation"][str(R)]["sigma_min"] for R in Rs]
    ax2 = axes[2]
    l1 = ax2.plot(Rs, er, "o-", color=C_BLUE, lw=2.2, ms=6, label="Effective Rank (left)")
    ax2.axvline(4, color=C_GRAY, ls="--", lw=1.2, label="Train Depth R=4")
    ax2.set_xlabel("Inference Loop Depth R (Zero Extra Params)")
    ax2.set_ylabel("Effective Rank", color=C_BLUE)
    ax2.set_title("Real Ouro-1.4B: Depth Extrapolation\nR=1..8 Spectral Gain")
    ax2.grid(alpha=0.25)
    ax3 = ax2.twinx()
    l2 = ax3.plot(Rs, smin, "s-", color=C_ORANGE, lw=2.2, ms=6, label="$\\sigma_{\\min}(A_{obs})$ (right)")
    ax3.set_ylabel("$\\sigma_{\\min}(A_{obs})$", color=C_ORANGE)
    ax3.spines["right"].set_visible(True)
    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=8.2)

    fig.suptitle("Fig 4 [E5 Real Models]: Cross-Loop Coupling Matrix $M_{s,r}$ & Spectral Conditioning", y=1.03, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig04_cross_loop_matrix_and_sv.png")
    plt.close(fig)


# ---------------- FIG 5: Shared vs Untied Equal-Budget & Ouro Depth Extrapolation (E5) ---------------- #
def make_fig05():
    sh_ds = d45["e5_summary"]["Shared_4Loop"]["depth_sweep"]
    un_ds = d45["e5_summary"]["Untied_4Layer"]["depth_sweep"]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))

    # Left: Small Shared 4-Loop (R=1..16) vs Untied 4-Layer (R=1..4) sigma_min
    R_sh = sorted([int(k) for k in sh_ds.keys()])
    R_un = sorted([int(k) for k in un_ds.keys()])
    s_sh = [sh_ds[str(r)]["sigma_min"][0] for r in R_sh]
    s_un = [un_ds[str(r)]["sigma_min"][0] for r in R_un]

    axes[0].plot(R_sh, s_sh, "o-", color=C_BLUE, lw=2.2, ms=6, label="Shared 4-Loop (35.1k params, R=1..16)")
    axes[0].plot(R_un, s_un, "s--", color=C_RED, lw=2.2, ms=6, label="Untied 4-Layer (135.6k params, max R=4)")
    axes[0].axvline(4, color=C_GRAY, ls=":", lw=1.3, label="Fixed Layer Ceiling (R=4)")
    axes[0].set_xlabel("Inference Depth R")
    axes[0].set_ylabel("Minimum Singular Value $\\sigma_{\\min}(A_{obs})$")
    axes[0].set_title("Small Models (6 Seeds): Shared Extrapolates Beyond R=4")
    axes[0].legend(loc="lower right", fontsize=8.6)
    axes[0].grid(alpha=0.25)

    # Right: Real Ouro-1.4B ParamR2 & UnseenProbeR2 vs R=1..8
    Rs = [1, 2, 3, 4, 6, 8]
    p_r2 = [max(-1.0, douro["e5_ouro_depth_extrapolation"][str(r)]["param_R2"]) for r in Rs]
    u_r2 = [max(-1.0, douro["e5_ouro_depth_extrapolation"][str(r)]["unseen_probe_R2"]) for r in Rs]
    axes[1].plot(Rs, p_r2, "o-", color=C_BLUE, lw=2.2, ms=7, label="ParamSub R² (clipped at -1.0)")
    axes[1].plot(Rs, u_r2, "s-", color=C_GREEN, lw=2.2, ms=7, label="Unseen Probe R² (clipped at -1.0)")
    axes[1].axvline(4, color=C_GRAY, ls="--", lw=1.3, label="Train Depth R=4")
    axes[1].axhline(0, color="k", lw=0.8)
    for r, p in zip([3, 4, 6, 8], [p_r2[2], p_r2[3], p_r2[4], p_r2[5]]):
        axes[1].annotate(f"{p:+.3f}", (r, p), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, color=C_BLUE, fontweight="bold")
    axes[1].set_xlabel("Ouro-1.4B Inference Loop Depth R (d_sub=12)")
    axes[1].set_ylabel("R²")
    axes[1].set_ylim(-1.1, 1.12)
    axes[1].set_title("Real Ouro-1.4B FP32: Zero-Parameter Depth Extrapolation")
    axes[1].legend(loc="lower right", fontsize=8.6)
    axes[1].grid(alpha=0.25)

    fig.suptitle("Fig 5 [E5 Real Models]: Loop Structural Advantage vs Untied Depth Ceiling", y=1.02, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig05_shared_vs_untied_budget.png")
    plt.close(fig)


# ---------------- FIG 6: Sample Complexity Curve N=16..256 (E2) ---------------- #
def make_fig06():
    sc = d12["e2"]["sample_efficiency_curve"]
    Ns = [16, 32, 64, 128, 256]
    methods = [
        ("gp_rbf", "GP-RBF Kernel", C_BLUE, "o-"),
        ("adaptive_splines", "Adaptive Splines", C_GREEN, "s-"),
        ("sparse_unified", "Sparse Unified Dict", C_ORANGE, "^-"),
        ("chebyshev_deg3", "Chebyshev Deg-3", C_PURPLE, "D--"),
        ("mlp", "2-Layer MLP", C_RED, "x:"),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for k, lbl, col, fmt in methods:
        ys = [sc[str(n)][k] for n in Ns]
        ax.plot(Ns, ys, fmt, color=col, lw=2.2, ms=6.5, label=lbl)
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ns)
    ax.set_xticklabels([str(n) for n in Ns])
    ax.set_ylim(0.55, 1.02)
    ax.set_xlabel("Number of Probe Training Batches N (log2 scale)")
    ax.set_ylabel("In-Domain Test R² (Random Combo Unknown Operator)")
    ax.set_title("Fig 6 [E2 Real 4-Loop]: Sample Complexity Across Nonparametric Reconstructors")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.28)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig06_sample_complexity_curve.png")
    plt.close(fig)


# ---------------- FIG 7: Multi-Step Free Rollout Trajectory 1..32 Steps (E4) ---------------- #
def make_fig07():
    traj = d45["e4_traj_viz"]
    conf = d45["e4_summary"]["confirm_6seeds"]["free_rollout_R2"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    t = np.arange(len(traj["true"]))
    axes[0].plot(t, traj["true"], "k-", lw=2.4, label="Ground Truth Real Trajectory")
    axes[0].plot(t, traj["ar_nonlinear_free"], "o-", color=C_BLUE, lw=1.8, ms=3.5, label="AR-Nonlinear Free Rollout")
    axes[0].plot(t, traj["no_hist_free"], "s--", color=C_ORANGE, lw=1.6, ms=3.5, label="No-History Baseline")
    axes[0].set_xlabel("Training Step t (No Teacher Forcing)")
    axes[0].set_ylabel("Probe Readout Coordinate")
    axes[0].set_title("Free Rollout Trajectory (0..32 Steps, Real 4-Loop)")
    axes[0].legend(loc="best", fontsize=8.8)
    axes[0].grid(alpha=0.25)

    # Right: Confirm 6-seed Free Rollout R2 vs Horizon
    hs = [1, 2, 4, 8, 16, 32]
    for m, lbl, col, fmt in [
        ("ar_nonlinear", "AR-Nonlinear", C_BLUE, "o-"),
        ("ssm", "Linear SSM", C_GREEN, "s-"),
        ("volterra2", "Volterra-2", C_PURPLE, "^--"),
        ("no_hist", "No-History", C_ORANGE, "D--"),
        ("persistence", "Persistence", C_GRAY, "x:"),
    ]:
        ys = [max(-2.0, conf[m][str(h)][0]) for h in hs]
        axes[1].plot(hs, ys, fmt, color=col, lw=2.0, ms=6, label=lbl)
    axes[1].axhline(0, color="k", lw=0.9)
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(hs); axes[1].set_xticklabels([str(h) for h in hs])
    axes[1].set_ylim(-2.1, 0.75)
    axes[1].set_xlabel("Free-Rollout Horizon t (steps)")
    axes[1].set_ylabel("Free-Rollout R² (clipped at -2.0)")
    axes[1].set_title("6 Held-Out Confirmation Seeds (Latent-GRU diverged < -18)")
    axes[1].legend(loc="lower left", fontsize=8.5)
    axes[1].grid(alpha=0.25)

    fig.suptitle("Fig 7 [E4 Real 4-Loop]: Multi-Step Free Rollout & Horizon Stability Boundary", y=1.02, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig07_multistep_free_rollout.png")
    plt.close(fig)


# ---------------- FIG 8: Data Design D0..D5 & Probe Mixing Ratio 0%..100% (E6) ---------------- #
def make_fig08():
    reg = d67["e6"]["by_regime"]
    mix = d67["e6"]["by_probe_ratio"]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))
    rkeys = ["D0_plain", "D1_neutral_bal", "D2_path_oriented", "D3_ident_opt", "D4_prospective", "D5_random_pool"]
    rlabels = ["D0\nPlain", "D1\nNeutral", "D2\nPath", "D3\nIdent-Opt", "D4\nProsp", "D5\nRandPool"]
    x = np.arange(len(rkeys))
    w = 0.36
    p_m = [reg[k]["param_R2"][0] for k in rkeys]
    p_s = [reg[k]["param_R2"][1] for k in rkeys]
    u_m = [reg[k]["unseen_probe_R2"][0] for k in rkeys]
    u_s = [reg[k]["unseen_probe_R2"][1] for k in rkeys]

    axes[0].bar(x - w/2, p_m, w, yerr=p_s, capsize=3, color=C_BLUE, alpha=0.88, label="ParamSub R²")
    axes[0].bar(x + w/2, u_m, w, yerr=u_s, capsize=3, color=C_GREEN, alpha=0.88, label="Unseen Probe R²")
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_xticks(x); axes[0].set_xticklabels(rlabels)
    axes[0].set_ylim(-0.35, 1.15)
    axes[0].set_ylabel("R² (Mean ± 95% CI, 6 Seeds)")
    axes[0].set_title("Pure-CE SFT Data Designs (D0..D5)")
    axes[0].legend(loc="upper left", fontsize=8.8)
    axes[0].grid(axis="y", alpha=0.25)

    # Right: Probe Mixing Ratio 0%..100%
    ratios = ["0.0", "0.01", "0.05", "0.1", "0.25", "1.0"]
    rlbl = ["0%", "1%", "5%", "10%", "25%", "100%"]
    xr = np.arange(len(ratios))
    pm = [mix[r]["param_R2"][0] for r in ratios]
    um = [mix[r]["unseen_probe_R2"][0] for r in ratios]
    oa = [mix[r]["ord_acc"][0] for r in ratios]

    axes[1].plot(xr, pm, "o-", color=C_BLUE, lw=2.2, ms=6.5, label="ParamSub R²")
    axes[1].plot(xr, um, "s-", color=C_GREEN, lw=2.2, ms=6.5, label="Unseen Probe R²")
    axes[1].plot(xr, oa, "^--", color=C_ORANGE, lw=2.0, ms=6.5, label="Ordinary Task Acc (0..1)")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xticks(xr); axes[1].set_xticklabels(rlbl)
    axes[1].set_ylim(-1.15, 1.12)
    axes[1].set_xlabel("Probe Mixing Ratio in Pure-CE SFT Corpus")
    axes[1].set_ylabel("Metric Value")
    axes[1].set_title("Tradeoff: Inversion Quality vs Ordinary Task Accuracy")
    axes[1].legend(loc="lower right", fontsize=8.8)
    axes[1].grid(alpha=0.25)

    fig.suptitle("Fig 8 [E6 Real 4-Loop, 6 Seeds]: Pure-Data Inverse Design & Probe Mixing Ratio", y=1.02, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig08_probe_mixing_ratio.png")
    plt.close(fig)


# ---------------- FIG 9: 64-Step Retention Curve Perm C vs Perm B (E7) ---------------- #
def make_fig09():
    d1 = d67["e7"]["D1_plain_retention"]
    d4 = d67["e7"]["D4_dual_retention"]
    steps = ["0", "1", "4", "8", "16", "32", "64"]
    xs = np.arange(len(steps))

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), sharey=True)
    for ax, dat, title in [
        (axes[0], d1, "D1 Plain Retention (6 Seeds)"),
        (axes[1], d4, "D4 Dual-Channel Retention (6 Seeds)"),
    ]:
        for k, lbl, col, fmt in [
            ("permB_drift_removed_cos", "Perm B: Drift-Removed Control", C_GREEN, "o-"),
            ("permC_dynamic_Mt_cos", "Perm C: Native Single-Endpoint (Dynamic $M_t$)", C_BLUE, "s--"),
            ("permC_frozen_M0_cos", "Perm C: Native Single-Endpoint (Frozen $M_0$)", C_RED, "^:"),
        ]:
            m = np.array([dat[s][k][0] for s in steps])
            ci = np.array([dat[s][k][1] for s in steps])
            ax.plot(xs, m, fmt, color=col, lw=2.1, ms=6, label=lbl)
            ax.fill_between(xs, m - ci, m + ci, color=col, alpha=0.14)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(xs); ax.set_xticklabels([f"t={s}" for s in steps])
        ax.set_xlabel("Unrelated Continuation Training Steps")
        ax.set_title(title)
        ax.set_ylim(-0.2, 1.12)
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("Recovered Operator Cosine Similarity")
    axes[0].legend(loc="lower left", fontsize=8.4)
    axes[1].legend(loc="center right", fontsize=8.4)
    fig.suptitle("Fig 9 [E7 Real 4-Loop]: 64-Step Retention — Strictly Separating Permission C vs Permission B", y=1.02, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig09_64step_retention_curve.png")
    plt.close(fig)


# ---------------- FIG 10: Unidentifiable Counterexample & Honest Failure Diagnostics (E0/E3/E4/E7) ---------------- #
def make_fig10():
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))

    # Left: Conservative vs Non-Conservative Real Param-Slice Jacobian Asymmetry (E4) + Unidentifiable Norm Ratio (E7)
    cons_a = d45["e4_summary"]["confirm_6seeds"]["real_param_slice_jac_asym_cons"][0]
    nonc_a = d45["e4_summary"]["confirm_6seeds"]["real_param_slice_jac_asym_nonc"][0]
    cats = ["Conservative\nOperator (E4)", "Non-Conservative\nOperator (E4)"]
    vals = [cons_a, nonc_a]
    bars = axes[0].bar(cats, vals, color=[C_GREEN, C_RED], width=0.48)
    axes[0].set_yscale("log")
    axes[0].set_ylim(1e-4, 2.0)
    axes[0].set_ylabel("Normalized Jacobian Asymmetry $\\|J-J^T\\|_F / \\|J\\|_F$ (log)")
    axes[0].set_title("Integrability Test (Level 4): >1,400× Separation")
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width()/2, v * 1.3, f"{v:.5f}", ha="center", va="bottom", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)

    # Right: Honest Negative Results Summary (Unidentifiable Abstention Failure + Ouro E3 Discrete Resampling + E2 Rational Extrap)
    neg_labels = [
        "E7 Naive-Norm\nAbstention Rate\n(ratio=1.03)",
        "E2 Rational-Sat\nQuadrant Extrap\n(GP-RBF R²)",
        "E3 Ouro Discrete\nK=32 Resampling\n(Unseen R²)",
        "E3 Ouro Cont.\nWeights Reference\n(Unseen R²)",
    ]
    rat_extrap = d12["e2"]["by_family"]["rational_sat"]["gp_rbf"]["held_quadrant_R2"]
    k32_u = douro["e3_ouro"]["discrete_resampling"]["K_32"]["unseen_probe_R2"]
    cont_u = douro["e3_ouro"]["continuous_weights"]["unseen_probe_R2"]
    neg_vals = [d67["e7"]["abstention_rate"], max(-1.0, rat_extrap), max(-1.0, k32_u), cont_u]
    cols = [C_RED, C_RED, C_ORANGE, C_GREEN]
    xb = np.arange(len(neg_labels))
    b2 = axes[1].bar(xb, neg_vals, color=cols, width=0.55)
    axes[1].axhline(0, color="k", lw=0.9)
    axes[1].set_xticks(xb); axes[1].set_xticklabels(neg_labels, fontsize=8.6)
    axes[1].set_ylim(-1.15, 1.15)
    axes[1].set_ylabel("Score / Rate (clipped at -1.0)")
    axes[1].set_title("Honest Failure Boundaries & Unidentifiability Audit")
    for b, v in zip(b2, neg_vals):
        y_pos = v + 0.05 if v >= 0 else v - 0.12
        axes[1].text(b.get_x() + b.get_width()/2, y_pos, f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.8, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("Fig 10 [E2/E3/E4/E7]: Integrability Separation & Honest Unidentifiability / Failure Boundaries", y=1.02, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig10_unidentifiable_abstention.png")
    plt.close(fig)


if __name__ == "__main__":
    for fn in [make_fig01, make_fig02, make_fig03, make_fig04, make_fig05,
               make_fig06, make_fig07, make_fig08, make_fig09, make_fig10]:
        fn()
        print("Generated:", fn.__name__, flush=True)
    print("ALL 10 FIGURES GENERATED SUCCESSFULLY!", flush=True)
