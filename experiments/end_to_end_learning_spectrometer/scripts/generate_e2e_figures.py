#!/usr/bin/env python3
"""
Generate 8 publication-grade figures for End-to-End Learning Spectrometer (U0-U8).
Covers all 6 required figures + U0 D3 mechanism audit + U8 sealed blind summary.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES_DIR = "/home/ma-user/e2e_spectrometer/results"
FIG_DIR = "/home/ma-user/e2e_spectrometer/figures"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 10.2,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "legend.fontsize": 8.8,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.dpi": 240,
})

d0 = json.load(open(f"{RES_DIR}/u0_d3_audit.json"))
d25 = json.load(open(f"{RES_DIR}/u2_u5_ouro.json"))
d346 = json.load(open(f"{RES_DIR}/u3_u4_u6_small.json"))
d7 = json.load(open(f"{RES_DIR}/u7_retention_256.json"))
d18 = json.load(open(f"{RES_DIR}/u1_u8_ouro_e2e.json"))

C_BLUE = "#1f77b4"
C_ORANGE = "#e67e22"
C_GREEN = "#2ca02c"
C_RED = "#d62728"
C_PURPLE = "#7f3c8d"
C_GRAY = "#666666"
C_TEAL = "#17becf"


# ---------------- FIG 1: Real Ouro-1.4B Data Design Gain (U1 + U8: D0..D5) ---------------- #
def make_fig01():
    arms = d18["arms"]
    rkeys = ["D0_plain", "D1_neutral_bal", "D2_path_oriented", "D3_ident_opt", "D4_prospective", "D5_random_pool"]
    rlbl = ["D0\nPlain", "D1\nNeutral", "D2\nPath", "D3\nIdent-Opt", "D4\nProsp", "D5\nRandPool"]
    x = np.arange(len(rkeys))
    w = 0.25

    opA_p = [max(-1.0, arms[k]["B1_multi_episode"]["HiddenOp_A_thresh_clip"]["param_R2"]) for k in rkeys]
    opA_u = [max(-1.0, arms[k]["B1_multi_episode"]["HiddenOp_A_thresh_clip"]["unseen_probe_R2"]) for k in rkeys]
    opB_p = [max(-1.0, arms[k]["B1_multi_episode"]["HiddenOp_B_grpo_like"]["param_R2"]) for k in rkeys]
    opB_u = [max(-1.0, arms[k]["B1_multi_episode"]["HiddenOp_B_grpo_like"]["unseen_probe_R2"]) for k in rkeys]
    ord_acc = [arms[k]["ord_acc"] for k in rkeys]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.5))
    axes[0].bar(x - w, opA_p, w, color=C_BLUE, label="OpA (Thresh-Clip) ParamR²")
    axes[0].bar(x,     opB_p, w, color=C_PURPLE, label="OpB (GRPO-like) ParamR²")
    axes[0].bar(x + w, ord_acc, w, color=C_ORANGE, alpha=0.85, label="Ordinary Math-QA Acc")
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_xticks(x); axes[0].set_xticklabels(rlbl)
    axes[0].set_ylim(-1.1, 1.15)
    axes[0].set_ylabel("Score (ParamR² clipped at -1.0)")
    axes[0].set_title("Real Ouro-1.4B (79.7M Attn+MLP, Discrete K=64)\nParameter Inversion & Task Utility")
    axes[0].legend(loc="lower right", fontsize=8.2)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x - w/2, opA_u, w, color=C_GREEN, label="OpA Unseen Probe R²")
    axes[1].bar(x + w/2, opB_u, w, color=C_TEAL, label="OpB Unseen Probe R²")
    b2 = [arms[k]["B2_single_history_dir_cos"] for k in rkeys]
    axes[1].plot(x, b2, "o-", color=C_RED, lw=2.0, ms=6, label="Perm B2 Single-History Cos")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xticks(x); axes[1].set_xticklabels(rlbl)
    axes[1].set_ylim(-1.1, 1.15)
    axes[1].set_ylabel("R² / Cosine")
    axes[1].set_title("Unseen Probe Generalization & Single-History B2")
    axes[1].legend(loc="lower right", fontsize=8.2)
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("Fig 1 [U1 + U8 Real Ouro-1.4B FP32]: Pure-CE Data Design Gain (D0–D5) on Sealed Discrete Operators", y=1.02, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig01_ouro_data_design_gain.png")
    plt.close(fig)


# ---------------- FIG 2: Discrete Sampling, Repeat Averaging & Bias/Variance (U2) ---------------- #
def make_fig02():
    u2 = d25["u2_discrete_migration"]
    Ks = [8, 16, 32, 64, 128, 256]
    cont = u2["A_continuous"]["param_R2"]
    b_det = [u2["B_det_integer"][f"K_{k}"]["param_R2"] for k in Ks]
    c1 = [max(-2.5, u2["C_stoch_minibatch"][f"K_{k}"]["rep_1"]["param_R2"]) for k in Ks]
    c4 = [max(-2.5, u2["C_stoch_minibatch"][f"K_{k}"]["rep_4"]["param_R2"]) for k in Ks]
    c16 = [max(-2.5, u2["C_stoch_minibatch"][f"K_{k}"]["rep_16"]["param_R2"]) for k in Ks]
    bias = [u2["C_bias_variance_decomp"][f"K_{k}"]["rel_jensen_bias"] for k in Ks]
    std = [u2["C_bias_variance_decomp"][f"K_{k}"]["rel_sampling_std"] for k in Ks]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))
    axes[0].axhline(cont, color="k", ls="--", lw=1.6, label=f"Cond A: Continuous Ref ({cont:+.3f})")
    axes[0].plot(Ks, b_det, "D-", color=C_GREEN, lw=2.1, ms=6, label="Cond B: Det. Integer Freq")
    axes[0].plot(Ks, c16, "o-", color=C_BLUE, lw=2.2, ms=6.5, label="Cond C: Stoch Batch (rep=16)")
    axes[0].plot(Ks, c4, "s--", color=C_ORANGE, lw=1.8, ms=5.5, label="Cond C: Stoch Batch (rep=4)")
    axes[0].plot(Ks, c1, "^:", color=C_RED, lw=1.6, ms=5.5, label="Cond C: Stoch Batch (rep=1)")
    axes[0].axhline(0, color=C_GRAY, lw=0.8)
    axes[0].set_xscale("log", base=2); axes[0].set_xticks(Ks); axes[0].set_xticklabels([str(k) for k in Ks])
    axes[0].set_ylim(-2.6, 1.05)
    axes[0].set_xlabel("Discrete Batch Size K (log2)")
    axes[0].set_ylabel("ParamSub R² (d_sub=12)")
    axes[0].set_title("Continuous → Discrete Migration (Real Ouro-1.4B)")
    axes[0].legend(loc="lower right", fontsize=8.1)
    axes[0].grid(alpha=0.25)

    axes[1].plot(Ks, std, "o-", color=C_RED, lw=2.2, ms=6.5, label="Relative Sampling Std (Variance)")
    axes[1].plot(Ks, bias, "s-", color=C_PURPLE, lw=2.2, ms=6.5, label="Relative Jensen Nonlinear Bias")
    axes[1].set_xscale("log", base=2); axes[1].set_xticks(Ks); axes[1].set_xticklabels([str(k) for k in Ks])
    axes[1].set_xlabel("Discrete Batch Size K (log2)")
    axes[1].set_ylabel("Relative L2 Error in Parameter Space")
    axes[1].set_title("Bias–Variance Decomposition of Nonlinear Operator")
    axes[1].legend(loc="upper right", fontsize=8.8)
    axes[1].grid(alpha=0.25)

    fig.suptitle("Fig 2 [U2 Real Ouro-1.4B FP32]: Discrete Batch Size, Repeat Averaging & Jensen Bias vs Variance", y=1.02, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig02_discrete_sampling_bias_variance.png")
    plt.close(fig)


# ---------------- FIG 3: Equal-Budget (48 Obs) & Equal-FLOPs Loop Information (U5) ---------------- #
def make_fig03():
    u5 = d25["u5_equal_budget"]["dsub_12"]
    eq_obs = ["Last_x48", "2Loop_x24", "4Loop_x12", "6Loop_x8", "8Loop_x6"]
    lbl_obs = ["Last×48\n(192 FLOP)", "2L×24\n(96 FLOP)", "4L×12\n(48 FLOP)", "6L×8\n(48 FLOP)", "8L×6\n(48 FLOP)"]
    eq_fl = ["FLOP48_Last_x12", "FLOP48_4Loop_x12", "FLOP48_6Loop_x8", "FLOP48_8Loop_x6"]
    lbl_fl = ["Last×12", "4L×12", "6L×8", "8L×6"]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))
    x1 = np.arange(len(eq_obs))
    p1 = [u5[k]["param_R2"] for k in eq_obs]
    cols1 = [C_GRAY, C_TEAL, C_BLUE, C_ORANGE, C_GREEN]
    b1 = axes[0].bar(x1, p1, color=cols1, width=0.55)
    for b, v in zip(b1, p1):
        axes[0].text(b.get_x() + b.get_width()/2, v + 0.008, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(x1); axes[0].set_xticklabels(lbl_obs, fontsize=8.6)
    axes[0].set_ylim(0.84, 0.98)
    axes[0].set_ylabel("ParamSub R² (d_sub=12)")
    axes[0].set_title("Equal 48 Scalar Observations\n(8Loop×6 Beats Last×48 at 1/4 FLOPs!)")
    axes[0].grid(axis="y", alpha=0.25)

    x2 = np.arange(len(eq_fl))
    p2 = [u5[k]["param_R2"] for k in eq_fl]
    imin2 = [u5[k]["whitened_I_lambda_min"] for k in eq_fl]
    ax2 = axes[1]
    ax2.bar(x2, p2, color=[C_GRAY, C_BLUE, C_ORANGE, C_GREEN], width=0.48, alpha=0.88, label="ParamSub R² (left)")
    for i, v in enumerate(p2):
        ax2.text(i, v + 0.008, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x2); ax2.set_xticklabels(lbl_fl)
    ax2.set_ylim(0.70, 0.99)
    ax2.set_ylabel("ParamSub R²", color=C_BLUE)
    ax2.set_title("Equal FLOPs (48 Block-Calls)\nWhitened $\\lambda_{\\min}(\\mathcal{I}_R)$ Jumps 1,528×!")
    ax2.grid(axis="y", alpha=0.25)
    ax3 = ax2.twinx()
    ax3.plot(x2, imin2, "o-", color=C_RED, lw=2.2, ms=7, label="$\\lambda_{\\min}(\\mathcal{I}_R)$ (log right)")
    ax3.set_yscale("log")
    ax3.set_ylabel("Whitened Info $\\lambda_{\\min}(\\mathcal{I}_R)$", color=C_RED)
    ax3.spines["right"].set_visible(True)

    fig.suptitle("Fig 3 [U5 Real Ouro-1.4B FP32]: Decisive Equal-Observation-Budget & Equal-FLOPs Loop Advantage", y=1.02, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig03_equal_budget_loop_information.png")
    plt.close(fig)


# ---------------- FIG 4: True vs Predicted Param Update Scatter & U4 Subspace Scaling ---------------- #
def make_fig04():
    sc = d346["u4"]["scatter_dsub16"]
    yt = np.array(sc["true"]).ravel()
    yp = np.array(sc["pred_M2_gp"]).ravel()
    u4_ds = d346["u4"]["by_dsub"]
    ds_list = ["4", "8", "12", "16", "32", "64"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    lim = max(np.abs(yt).max(), np.abs(yp).max()) * 1.05
    axes[0].scatter(yt, yp, s=16, alpha=0.6, color=C_BLUE, label="U4 Predicted vs True (d_sub=16)")
    axes[0].plot([-lim, lim], [-lim, lim], "k--", lw=1.2, label="Ideal y = x")
    axes[0].set_xlim(-lim, lim); axes[0].set_ylim(-lim, lim)
    axes[0].set_xlabel("True Param Projection $V^T \\Delta W$")
    axes[0].set_ylabel("Predicted Param Projection $\\hat{z}(D)$")
    axes[0].set_title("True vs Predicted Parameter Projection (Small 4-Loop)")
    axes[0].legend(loc="upper left")
    axes[0].grid(alpha=0.25)

    x = np.arange(len(ds_list))
    m6 = [max(-2.0, u4_ds[d]["M6_hybrid_spline"]["param_R2"]) for d in ds_list]
    m3 = [max(-2.0, u4_ds[d]["M3_shared_latent"]["param_R2"]) for d in ds_list]
    out_en = [u4_ds[d]["out_of_subspace_energy_frac"] * 100.0 for d in ds_list]
    axes[1].plot(x, m6, "o-", color=C_GREEN, lw=2.2, ms=6.5, label="M6 Hybrid Spline ParamR²")
    axes[1].plot(x, m3, "s--", color=C_BLUE, lw=1.8, ms=5.5, label="M3 Shared Latent ParamR²")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xticks(x); axes[1].set_xticklabels([f"d={d}\n({e:.1f}%)" for d, e in zip(ds_list, out_en)], fontsize=8.4)
    axes[1].set_ylim(-2.1, 1.05)
    axes[1].set_xlabel("Subspace Dimension d_sub (Out-of-Subspace Energy %)")
    axes[1].set_ylabel("ParamSub R² (clipped at -2.0)")
    axes[1].set_title("U4 Subspace Dimension Sweep (d = 4..64)")
    axes[1].legend(loc="lower left")
    axes[1].grid(alpha=0.25)

    fig.suptitle("Fig 4 [U4 Real 4-Loop]: True vs Predicted Parameter Updates & Subspace Dimension Scaling", y=1.02, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig04_true_vs_pred_param_scatter.png")
    plt.close(fig)


# ---------------- FIG 5: Multi-Step Observation-Only Free Rollout 1..64 Steps (U6) ---------------- #
def make_fig05():
    viz = d346["u6"]["traj_viz"]
    conf = d346["u6"]["confirm_6seeds"]
    hs = [1, 2, 4, 8, 16, 32, 64]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))
    t = np.arange(len(viz["true_z0"]))
    axes[0].plot(t, viz["true_z0"], "k-", lw=2.4, label="Ground Truth Parameter Coord $z_0(t)$")
    axes[0].plot(t, viz["ssm_rollout_z0"], "o-", color=C_BLUE, lw=1.8, ms=3.0, label="SSM-Rollout (Obs-Only, 0..64)")
    axes[0].plot(t, viz["no_hist_z0"], "s--", color=C_ORANGE, lw=1.5, ms=2.5, label="No-History Baseline")
    axes[0].set_xlabel("Free-Rollout Step t (No Teacher Forcing)")
    axes[0].set_ylabel("Latent Parameter Coordinate $z_0$")
    axes[0].set_title(f"64-Step Free Rollout Trajectory\n(Unseen Probe 64-Step Traj R² = {conf['unseen_probe_traj_64_R2'][0]:+.3f})")
    axes[0].legend(loc="best", fontsize=8.4)
    axes[0].grid(alpha=0.25)

    for k, lbl, col, fmt in [
        ("ssm_rollout", "SSM-Rollout (Multi-Step Loss)", C_BLUE, "o-"),
        ("persistence", "Persistence Baseline", C_GRAY, "x:"),
        ("no_hist", "No-History Baseline", C_ORANGE, "D--"),
        ("ssm_1step", "SSM-1Step (Teacher-Forced Loss)", C_RED, "s--"),
    ]:
        ys = [max(-2.0, conf[k][str(h)][0]) for h in hs]
        axes[1].plot(hs, ys, fmt, color=col, lw=2.1, ms=6, label=lbl)
    axes[1].axhline(0, color="k", lw=0.9)
    axes[1].set_xscale("log", base=2); axes[1].set_xticks(hs); axes[1].set_xticklabels([str(h) for h in hs])
    axes[1].set_ylim(-2.1, 1.08)
    axes[1].set_xlabel("Free-Rollout Horizon t (steps)")
    axes[1].set_ylabel("Cross-Episode Free-Rollout R² (clipped at -2.0)")
    axes[1].set_title("6 Held-Out Confirmation Seeds (Obs-Only Training)")
    axes[1].legend(loc="lower left", fontsize=8.3)
    axes[1].grid(alpha=0.25)

    fig.suptitle("Fig 5 [U6 Real 4-Loop, 6 Confirm Seeds]: 1..64-Step Observation-Only Unknown Dynamics Rollout", y=1.02, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig05_multistep_free_rollout_64.png")
    plt.close(fig)


# ---------------- FIG 6: 0..256-Step Retention & 5-Mode Failure Diagnosis (U7) ---------------- #
def make_fig06():
    s = d7["summary"]
    ts_list = ["0", "8", "32", "64", "128", "256"]
    xs = np.arange(len(ts_list))

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))
    for reg, lbl, col, fmt in [
        ("D4_prospective", "D4 Prospective (Signal Rotation Cos)", C_GREEN, "o-"),
        ("D3_ident_opt", "D3 Ident-Opt (Signal Rotation Cos)", C_BLUE, "s-"),
        ("D0_plain", "D0 Plain (Signal Rotation Cos)", C_RED, "^--"),
    ]:
        ys = [s[reg]["4"][t]["mode2_signal_rotation_cos"][0] for t in ts_list]
        axes[0].plot(xs, ys, fmt, color=col, lw=2.2, ms=6.5, label=lbl)
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_xticks(xs); axes[0].set_xticklabels([f"t={t}" for t in ts_list])
    axes[0].set_ylim(-0.15, 1.08)
    axes[0].set_xlabel("Unrelated Ordinary Continuation Steps")
    axes[0].set_ylabel("Weight-Space Credit Direction Retention (Cos)")
    axes[0].set_title("Mode 2: Weight-Space Signal Survival (41× Higher at t=64!)")
    axes[0].legend(loc="upper right", fontsize=8.4)
    axes[0].grid(alpha=0.25)

    # Right: Observation Matrix Drift (Mode 3) & Mode 5 Abstention
    for reg, lbl, col, fmt in [
        ("D0_plain", "D0 Plain (Obs Matrix Drift)", C_RED, "^--"),
        ("D3_ident_opt", "D3 Ident-Opt (Obs Matrix Drift)", C_BLUE, "s-"),
        ("D4_prospective", "D4 Prospective (Obs Matrix Drift)", C_GREEN, "o-"),
    ]:
        ys = [s[reg]["4"][t]["mode3_obs_matrix_drift"][0] for t in ts_list]
        axes[1].plot(xs, ys, fmt, color=col, lw=2.2, ms=6.5, label=lbl)
    axes[1].set_xticks(xs); axes[1].set_xticklabels([f"t={t}" for t in ts_list])
    axes[1].set_xlabel("Unrelated Ordinary Continuation Steps")
    axes[1].set_ylabel("Relative Observation Matrix Drift $\\|M_t-M_0\\|_F/\\|M_0\\|_F$")
    m5 = d7["mode5_abstention"]
    axes[1].set_title(f"Mode 3 Drift (5.7× Lower!) | Mode 5 Abstention: {m5['naive_norm_abstain_rate']*100:.0f}%→{m5['subspace_proj_abstain_rate']*100:.1f}%")
    axes[1].legend(loc="upper left", fontsize=8.4)
    axes[1].grid(alpha=0.25)

    fig.suptitle("Fig 6 [U7 Real 4-Loop, 6 Seeds]: 256-Step Continuation Retention & 5-Mode Failure Diagnosis", y=1.02, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig06_retention_256steps_5modes.png")
    plt.close(fig)


# ---------------- FIG 7: U0 D3 Mechanism Audit ---------------- #
def make_fig07():
    s = d0["summary"]
    regs = ["D0_plain", "D3_no_bridge", "D3_bridge_only", "D3_ident_opt", "D4_prospective", "D5_random_pool"]
    lbls = ["D0\nPlain", "D3\nNoBridge", "D3\nBridgeOnly", "D3\nFull", "D4\nProsp", "D5\nRandPool"]
    x = np.arange(len(regs))

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4))
    tr_cos = [s[r]["1b_task_readout_cos"][0] for r in regs]
    obs_en = [s[r]["1a_obs_subspace_energy"][0] for r in regs]
    w = 0.36
    axes[0].bar(x - w/2, tr_cos, w, color=C_BLUE, label="Task–Readout Grad Cos")
    axes[0].bar(x + w/2, obs_en, w, color=C_GREEN, label="Obs Subspace Energy Share")
    axes[0].set_xticks(x); axes[0].set_xticklabels(lbls)
    axes[0].set_ylabel("Alignment / Energy Fraction")
    axes[0].set_title("Why D3 Works (Part 1): Synonym Bridge Aligns Gradients")
    axes[0].legend(loc="upper left")
    axes[0].grid(axis="y", alpha=0.25)

    nl = [s[r]["5a_readout_nonlin_err"][0] for r in regs]
    drf = [s[r]["5b_continuation_drift16"][0] for r in regs]
    axes[1].bar(x - w/2, nl, w, color=C_RED, label="Readout Nonlinearity Error")
    axes[1].bar(x + w/2, drf, w, color=C_ORANGE, label="16-Step Continuation Drift")
    axes[1].set_xticks(x); axes[1].set_xticklabels(lbls)
    axes[1].set_ylabel("Error / Drift (Lower is Better)")
    axes[1].set_title("Why D3 Needs Balancing (Part 2): Suppresses NLErr & Drift")
    axes[1].legend(loc="upper left")
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("Fig 7 [U0 Real 4-Loop, 6 Seeds]: Mechanistic Audit of Pure-CE D3 Data Design", y=1.02, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig07_u0_d3_mechanism_audit.png")
    plt.close(fig)


# ---------------- FIG 8: U8 Sealed End-to-End Ouro-1.4B Permission B1/B2/C Summary ---------------- #
def make_fig08():
    arms = d18["arms"]
    sub = ["D0_plain", "D3_ident_opt", "D4_prospective"]
    lbl = ["D0 Plain", "D3 Ident-Opt", "D4 Prospective"]
    x = np.arange(len(sub))
    w = 0.22

    b1_a = [max(-1.0, arms[k]["B1_multi_episode"]["HiddenOp_A_thresh_clip"]["unseen_probe_R2"]) for k in sub]
    b2_c = [arms[k]["B2_single_history_dir_cos"] for k in sub]
    t32_b = [arms[k]["PermB_t32_drift_removed_cos"] for k in sub]
    t32_c = [arms[k]["PermC_t32_terminal_cos"] for k in sub]

    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    ax.bar(x - 1.5*w, b1_a, w, color=C_BLUE, label="Perm B1: Multi-Episode OpA Unseen R²")
    ax.bar(x - 0.5*w, b2_c, w, color=C_GREEN, label="Perm B2: Single-History Dir Cos (t=0)")
    ax.bar(x + 0.5*w, t32_b, w, color=C_TEAL, label="Perm B: Drift-Removed Cos (t=32)")
    ax.bar(x + 1.5*w, t32_c, w, color=C_RED, label="Perm C: Terminal-Only Cos (t=32)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(lbl)
    ax.set_ylim(-0.6, 1.15)
    ax.set_ylabel("Metric Value (R² / Cosine)")
    ax.set_title("Fig 8 [U8 Real Ouro-1.4B FP32]: Sealed Blind Evaluation Across Permissions B1, B2, B(t=32), C(t=32)")
    ax.legend(loc="lower right", ncol=2, fontsize=8.4)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig08_u8_sealed_blind_summary.png")
    plt.close(fig)


if __name__ == "__main__":
    for fn in [make_fig01, make_fig02, make_fig03, make_fig04, make_fig05, make_fig06, make_fig07, make_fig08]:
        fn()
        print("Generated:", fn.__name__, flush=True)
    print("ALL 8 E2E FIGURES GENERATED SUCCESSFULLY!", flush=True)
