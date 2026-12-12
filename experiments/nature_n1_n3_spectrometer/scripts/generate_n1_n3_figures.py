#!/usr/bin/env python3
"""
Generate 4 Nature-grade multi-panel figures for N1 (Cross-Architecture Ouro-1.4B vs Qwen2.5-7B),
N2 (Unseen State W', Derivatives Dir/Mag, Bayes tr(Sigma_post), Calibration), &
N3 (0..1024-Step 4-Blind-History Functional Invariant + Zero-RL Control + Anchor-Free).
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES_DIR = "/home/ma-user/nature_n1_n3/results"
FIG_DIR = "/home/ma-user/nature_n1_n3/figures"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 10.2,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "legend.fontsize": 8.4,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.dpi": 240,
})

dn12 = json.load(open(f"{RES_DIR}/n1_n2_ouro_1.4b.json"))
dn1q = json.load(open(f"{RES_DIR}/n1_qwen_7b.json"))
dn3 = json.load(open(f"{RES_DIR}/n3_ouro_1024_blind.json"))

C_BLUE = "#1f77b4"
C_ORANGE = "#e67e22"
C_GREEN = "#2ca02c"
C_RED = "#d62728"
C_PURPLE = "#7f3c8d"
C_GRAY = "#666666"
C_TEAL = "#17becf"


# ---------------- FIG 1: N1 Cross-Architecture Comparison (Ouro-1.4B Loop vs Qwen2.5-7B Non-Loop) ---------------- #
def make_fig01():
    arms = ["D0_plain", "D4_prospective", "D5_random_pool"]
    albl = ["D0 Plain", "D4 Prosp.", "D5 RandPool"]
    x = np.arange(3)
    w = 0.25

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    # Panel A: Op1 CubicInteract ParamR2 & dxy_cos on BOTH architectures
    o_op1 = [max(-1.0, dn12["arms"][a]["operators"]["SealedOp1_CubicInteract"]["param_R2"]) for a in arms]
    q_op1 = [dn1q["arms"][a]["operators"]["SealedOp1_CubicInteract"]["param_R2"] for a in arms]
    axes[0].bar(x - w/2, o_op1, w, color=C_BLUE, label="Ouro-1.4B (Loop, 8L)")
    axes[0].bar(x + w/2, q_op1, w, color=C_ORANGE, label="Qwen2.5-7B (Non-Loop)")
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_xticks(x); axes[0].set_xticklabels(albl)
    axes[0].set_ylim(-1.1, 1.15)
    axes[0].set_ylabel("ParamSub R² (clipped at -1.0)")
    axes[0].set_title("Op1 (Smooth Cubic): Universal Data Gain\n(Ouro: -5.85→+0.997 | Qwen: +0.74→+0.9997)")
    axes[0].legend(loc="lower right")
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Op2 GRPO Discrete K=64 — Unseen Probe R² (BOTH win!) vs ParamR2 (Loop advantage!)
    o_g_p = [dn12["arms"][a]["operators"]["SealedOp2_GRPO_Discrete"]["param_R2"] for a in arms]
    o_g_u = [dn12["arms"][a]["operators"]["SealedOp2_GRPO_Discrete"]["unseen_probe_R2"] for a in arms]
    q_g_u = [dn1q["arms"][a]["operators"]["SealedOp2_GRPO_Discrete"]["unseen_probe_R2"] for a in arms]
    q_g_p = [max(-1.0, dn1q["arms"][a]["operators"]["SealedOp2_GRPO_Discrete"]["param_R2"]) for a in arms]
    axes[1].bar(x - w,   o_g_p, w, color=C_BLUE,   label="Ouro ParamR² (8-Loop)")
    axes[1].bar(x,       o_g_u, w, color=C_TEAL,   label="Ouro UnseenProbe R²")
    axes[1].bar(x + w,   q_g_u, w, color=C_ORANGE, label="Qwen UnseenProbe R²")
    axes[1].plot(x,      q_g_p, "s--", color=C_RED, lw=1.8, ms=6, label="Qwen ParamR² (Last-Only, clipped -1)")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xticks(x); axes[1].set_xticklabels(albl)
    axes[1].set_ylim(-1.1, 1.15)
    axes[1].set_ylabel("R²")
    axes[1].set_title("Op2 (Discrete GRPO K=64): Data + Loop Synergy\n(Both hit Unseen>0.90; Only Loop stabilizes ParamR²!)")
    axes[1].legend(loc="lower right", fontsize=7.6)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel C: Op1 Mixed Hessian dxy_cos & Interaction Strength Error
    o_dxy = [dn12["arms"][a]["operators"]["SealedOp1_CubicInteract"]["dxy_cos"] for a in arms]
    q_dxy = [dn1q["arms"][a]["operators"]["SealedOp1_CubicInteract"]["dxy_cos"] for a in arms]
    axes[2].bar(x - w/2, o_dxy, w, color=C_BLUE, label="Ouro-1.4B $\\partial_{xy}$ Cos")
    axes[2].bar(x + w/2, q_dxy, w, color=C_ORANGE, label="Qwen2.5-7B $\\partial_{xy}$ Cos")
    for i, (ov, qv) in enumerate(zip(o_dxy, q_dxy)):
        axes[2].text(i - w/2, ov + 0.015, f"{ov:.3f}", ha="center", va="bottom", fontsize=8.0, color=C_BLUE, fontweight="bold")
        axes[2].text(i + w/2, qv + 0.015, f"{qv:.3f}", ha="center", va="bottom", fontsize=8.0, color=C_ORANGE, fontweight="bold")
    axes[2].set_xticks(x); axes[2].set_xticklabels(albl)
    axes[2].set_ylim(0.5, 1.12)
    axes[2].set_ylabel("Mixed 2nd Derivative Cosine")
    axes[2].set_title("Op1 Mixed Hessian $\\partial_{xy} \\mathcal{U}$ Across Architectures")
    axes[2].legend(loc="lower right")
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle("Fig 1 [N1 Cross-Architecture]: Real ByteDance/Ouro-1.4B (Loop) vs Qwen2.5-7B-Instruct (Non-Loop)", y=1.03, fontsize=12.8, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig01_n1_cross_arch_ouro_vs_qwen.png")
    plt.close(fig)


# ---------------- FIG 2: N2 Unseen Weight State W', Calibration & Bayes Posterior Trace ---------------- #
def make_fig02():
    d0 = dn12["arms"]["D0_plain"]
    d4 = dn12["arms"]["D4_prospective"]
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.4))

    # Panel A: Generalization to UNSEEN WEIGHT STATE W' = W_0 + Delta_W_shift
    cats = ["ParamR²\n(at W')", "Dir Cos\n(at W')", "Unseen Probe R²\n(at W')"]
    v0 = [d0["n2_unseen_state_and_calibration"]["unseen_state_Wprime_param_R2"],
          d0["n2_unseen_state_and_calibration"]["unseen_state_Wprime_dir_cos"],
          max(-1.0, d0["n2_unseen_state_and_calibration"]["unseen_state_Wprime_unseen_probe_R2"])]
    v4 = [d4["n2_unseen_state_and_calibration"]["unseen_state_Wprime_param_R2"],
          d4["n2_unseen_state_and_calibration"]["unseen_state_Wprime_dir_cos"],
          d4["n2_unseen_state_and_calibration"]["unseen_state_Wprime_unseen_probe_R2"]]
    x = np.arange(3); w = 0.34
    axes[0].bar(x - w/2, v0, w, color=C_GRAY, label="D0 Plain (UnseenProbe=-9.55)")
    axes[0].bar(x + w/2, v4, w, color=C_BLUE, label="D4 Prospective")
    for i, b in enumerate(v4):
        axes[0].text(i + w/2, b + 0.03, f"{b:+.3f}", ha="center", va="bottom", fontsize=8.4, color=C_BLUE, fontweight="bold")
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_xticks(x); axes[0].set_xticklabels(cats)
    axes[0].set_ylim(-1.1, 1.15)
    axes[0].set_ylabel("Score (clipped at -1.0)")
    axes[0].set_title("Cross-State Generalization\n(Recovered Law Tested at New Weight State $W'$)")
    axes[0].legend(loc="lower left", fontsize=8.0)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Exact Bayesian Posterior Trace tr(Sigma_post) vs Loop Depth R=1, 4, 8
    Rs = [1, 4, 8]
    b0 = [d0["operators"]["SealedOp2_GRPO_Discrete"]["bayes_posterior_trace"][f"R_{r}"] for r in Rs]
    b4 = [d4["operators"]["SealedOp2_GRPO_Discrete"]["bayes_posterior_trace"][f"R_{r}"] for r in Rs]
    axes[1].plot(Rs, b0, "s--", color=C_GRAY, lw=2.0, ms=6.5, label="D0 Plain $\\mathrm{tr}(\\Sigma_{post})$")
    axes[1].plot(Rs, b4, "o-", color=C_GREEN, lw=2.2, ms=7, label="D4 Prospective $\\mathrm{tr}(\\Sigma_{post})$")
    axes[1].set_yscale("log")
    axes[1].set_xticks(Rs); axes[1].set_xticklabels([f"R={r}" for r in Rs])
    axes[1].set_xlabel("Inference Loop Depth R")
    axes[1].set_ylabel("Bayesian Posterior Trace $\\mathrm{tr}(\\Sigma_{post})$ (log, Lower=Better)")
    axes[1].set_title("Exact Bayesian Posterior Uncertainty\nMonotone Drop Across R=1 → 4 → 8")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.25)

    # Panel C: Stochastic Calibration (Coverage, Sharpness width/std, NLL)
    c0, c4 = d0["n2_unseen_state_and_calibration"], d4["n2_unseen_state_and_calibration"]
    lbl_c = ["95% Cov\n(Target=0.95)", "Width / TrueStd\n(Lower=Sharper)", "-NLL / 10\n(Higher=Better)"]
    mc0 = [c0["stoch_K128_cov95"], c0["stoch_K128_width_to_true_std_ratio"] / 15.0, -c0["stoch_K128_NLL"] / 10.0]
    mc4 = [c4["stoch_K128_cov95"], c4["stoch_K128_width_to_true_std_ratio"] / 15.0, -c4["stoch_K128_NLL"] / 10.0]
    raw0 = [f"{c0['stoch_K128_cov95']*100:.1f}%", f"{c0['stoch_K128_width_to_true_std_ratio']:.2f}", f"{c0['stoch_K128_NLL']:.2f}"]
    raw4 = [f"{c4['stoch_K128_cov95']*100:.1f}%", f"{c4['stoch_K128_width_to_true_std_ratio']:.2f}", f"{c4['stoch_K128_NLL']:.2f}"]
    axes[2].bar(x - w/2, mc0, w, color=C_GRAY, label="D0 Plain")
    axes[2].bar(x + w/2, mc4, w, color=C_PURPLE, label="D4 Prospective")
    for i in range(3):
        axes[2].text(i - w/2, mc0[i] + 0.02, raw0[i], ha="center", va="bottom", fontsize=7.6, color=C_GRAY)
        axes[2].text(i + w/2, mc4[i] + 0.02, raw4[i], ha="center", va="bottom", fontsize=7.8, color=C_PURPLE, fontweight="bold")
    axes[2].set_xticks(x); axes[2].set_xticklabels(lbl_c, fontsize=8.4)
    axes[2].set_ylim(0, 1.18)
    axes[2].set_ylabel("Normalized Scale (Exact Labels Above)")
    axes[2].set_title("Stochastic Calibration (K=128):\nBetter Coverage, 22% Sharper, Better NLL")
    axes[2].legend(loc="lower right")
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle("Fig 2 [N2 Real Ouro-1.4B 79.7M]: Cross-State Law Generalization, Bayesian Posterior & Calibration", y=1.03, fontsize=12.6, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig02_n2_unseen_state_bayes_calib.png")
    plt.close(fig)


# ---------------- FIG 3: N3 0..1024-Step Functional History Invariant (4 Independent Blind Histories!) ---------------- #
def make_fig03():
    a0 = dn3["arms"]["D0_plain"]["agg_4blind_histories"]
    a4 = dn3["arms"]["D4_prospective"]["agg_4blind_histories"]
    ts = ["0", "16", "64", "256", "512", "1024"]
    xs = np.arange(len(ts))

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))
    # Left: Functional History Invariant (Frozen-Ref DriftProj Cos vs Raw Weight Counterfactual Cos!)
    axes[0].plot(xs, [a4[t]["frozen_ref_driftProj_cos_mean"] for t in ts], "o-", color=C_BLUE, lw=2.4, ms=7, label="D4 Frozen-Ref DriftProj (4-Blind Mean)")
    axes[0].plot(xs, [a4[t]["frozen_ref_driftProj_cos_min"] for t in ts],  "o:", color=C_TEAL, lw=1.6, ms=5, label="D4 Frozen-Ref DriftProj (Worst of 4 Blind)")
    axes[0].plot(xs, [a0[t]["frozen_ref_driftProj_cos_mean"] for t in ts], "s--", color=C_GRAY, lw=1.9, ms=6, label="D0 Frozen-Ref DriftProj (4-Blind Mean)")
    axes[0].plot(xs, [a4[t]["cf_dir_cos_mean"] for t in ts],               "^--", color=C_RED, lw=2.0, ms=6, label="D4 Raw Counterfactual Weight Cos (Rotates!)")
    axes[0].plot(xs, [a4[t]["anchor_free_loopdiff_cos_mean"] for t in ts], "D:", color=C_ORANGE, lw=1.6, ms=5, label="D4 Strictly Anchor-Free (Loop8-Loop1, No $f(W_0)$)")
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_xticks(xs); axes[0].set_xticklabels([f"t={t}" for t in ts])
    axes[0].set_ylim(-0.35, 1.12)
    axes[0].set_xlabel("Unseen-Domain Full Causal-LM AdamW Continuation Steps")
    axes[0].set_ylabel("Cosine Similarity (Mean Across 4 Blind Directions)")
    axes[0].set_title("Functional History Invariant vs Raw Weight Rotation\n(Tested on Opposite & Orthogonal Blind Directions!)")
    axes[0].legend(loc="lower left", fontsize=7.6)
    axes[0].grid(alpha=0.25)

    # Right: All 4 Individual Blind Histories on D4 + Zero-RL Signal-to-Null Norm Ratio!
    h4 = dn3["arms"]["D4_prospective"]["by_history"]
    for h_name, col, fmt in [
        ("Hist_1_pos",    C_BLUE,   "o-"),
        ("Hist_2_neg",    C_GREEN,  "s-"),
        ("Hist_3_orthoA", C_PURPLE, "^-"),
        ("Hist_4_orthoB", C_ORANGE, "D-"),
    ]:
        axes[1].plot(xs, [h4[h_name][t]["frozen_ref_driftProj_cos"] for t in ts], fmt, color=col, lw=1.9, ms=5.5, label=f"D4 {h_name}")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xticks(xs); axes[1].set_xticklabels([f"t={t}" for t in ts])
    axes[1].set_ylim(-0.35, 1.12)
    axes[1].set_xlabel("Unseen-Domain Causal-LM Continuation Steps")
    axes[1].set_ylabel("Frozen-Ref DriftProj Cosine")
    axes[1].set_title("Per-History Breakdown (Rules Out Any Fixed Prior!)\nZero-RL Detection Acc & SNR in Report")
    axes[1].legend(loc="lower left", fontsize=8.2)
    axes[1].grid(alpha=0.25)

    fig.suptitle("Fig 3 [N3 Real Ouro-1.4B 79.7M]: 0..1024-Step Blind Multi-Direction History Invariant", y=1.02, fontsize=12.6, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig03_n3_1024step_blind_invariant.png")
    plt.close(fig)


# ---------------- FIG 4: N3 Zero-RL Detection SNR & Continuation Displacement Scale ---------------- #
def make_fig04():
    a0 = dn3["arms"]["D0_plain"]["agg_4blind_histories"]
    a4 = dn3["arms"]["D4_prospective"]["agg_4blind_histories"]
    ts = ["16", "64", "256", "512", "1024"]
    xs = np.arange(len(ts))

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))
    axes[0].plot(xs, [a4[t]["rl_to_zeroRL_norm_snr"] for t in ts], "o-", color=C_BLUE, lw=2.2, ms=6.5, label="D4 RL / Zero-RL Null Norm SNR")
    axes[0].plot(xs, [a0[t]["rl_to_zeroRL_norm_snr"] for t in ts], "s--", color=C_GRAY, lw=2.0, ms=6, label="D0 RL / Zero-RL Null Norm SNR")
    axes[0].axhline(1.0, color=C_RED, ls=":", lw=1.4, label="Null Threshold (SNR = 1.0)")
    axes[0].set_xticks(xs); axes[0].set_xticklabels([f"t={t}" for t in ts])
    axes[0].set_xlabel("Unseen-Domain Continuation Steps")
    axes[0].set_ylabel("Signal-to-Null Norm Ratio (vs Zero-RL Control)")
    axes[0].set_title("False-Positive Rejection vs Zero-RL Pure Continuation")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.25)

    axes[1].plot(xs, [a4[t]["cont_disp_ratio"] for t in ts], "o-", color=C_PURPLE, lw=2.2, ms=6.5, label="D4 Total Weight Displacement / ||ΔW_RL||")
    axes[1].plot(xs, [a0[t]["cont_disp_ratio"] for t in ts], "s--", color=C_ORANGE, lw=2.0, ms=6, label="D0 Total Weight Displacement / ||ΔW_RL||")
    axes[1].set_xticks(xs); axes[1].set_xticklabels([f"t={t}" for t in ts])
    axes[1].set_xlabel("Unseen-Domain Continuation Steps")
    axes[1].set_ylabel("Continuation Weight Displacement Ratio ($\\times$)")
    axes[1].set_title("Scale of Unseen-Domain Continuation Drift (Up to 1024 Steps)")
    axes[1].legend(loc="upper left")
    axes[1].grid(alpha=0.25)

    fig.suptitle("Fig 4 [N3 Real Ouro-1.4B 79.7M]: Zero-RL Control Separation & Continuation Drift Magnitude", y=1.02, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig04_n3_zero_rl_snr_and_drift.png")
    plt.close(fig)


if __name__ == "__main__":
    for fn in [make_fig01, make_fig02, make_fig03, make_fig04]:
        fn()
        print("Generated:", fn.__name__, flush=True)
    print("ALL 4 N1-N3 FIGURES GENERATED SUCCESSFULLY!", flush=True)
