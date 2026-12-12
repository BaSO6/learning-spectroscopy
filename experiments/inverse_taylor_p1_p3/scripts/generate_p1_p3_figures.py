#!/usr/bin/env python3
"""
Generate 6 publication-grade figures for the Unified P1-P3 + Inverse Taylor Campaign.
All small-model error bars use exact Student-t 95% CIs (df=5, t_crit=2.5706).
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES_DIR = "/home/ma-user/inv_taylor_p1_p3/results"
FIG_DIR = "/home/ma-user/inv_taylor_p1_p3/figures"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 10.2,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "legend.fontsize": 8.6,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.dpi": 240,
})

dp12 = json.load(open(f"{RES_DIR}/p1_p2_ouro.json"))
dp1s = json.load(open(f"{RES_DIR}/p1_taylor_small.json"))
dp3s = json.load(open(f"{RES_DIR}/p3_counterfactual_small.json"))
dp3o = json.load(open(f"{RES_DIR}/p3_ouro_counterfactual.json"))

C_BLUE = "#1f77b4"
C_ORANGE = "#e67e22"
C_GREEN = "#2ca02c"
C_RED = "#d62728"
C_PURPLE = "#7f3c8d"
C_GRAY = "#666666"
C_TEAL = "#17becf"


# ---------------- FIG 1: P1A Inverse Taylor Derivative & Mixed-Hessian Recovery (Real Ouro 79.7M) ---------------- #
def make_fig01():
    d0_ic = dp12["arms"]["D0_plain"]["p1a_inverse_taylor"]["interactive_cubic"]
    d4_ic = dp12["arms"]["D4_prospective"]["p1a_inverse_taylor"]["interactive_cubic"]
    d0_ad = dp12["arms"]["D0_plain"]["p1a_inverse_taylor"]["additive_zero_xy"]
    d4_ad = dp12["arms"]["D4_prospective"]["p1a_inverse_taylor"]["additive_zero_xy"]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))
    keys = ["dx_cos", "dy_cos", "dxx_cos", "dxy_cos", "dyy_cos"]
    lbls = ["$\\partial_x \\mathcal{U}$", "$\\partial_y \\mathcal{U}$", "$\\partial_{xx} \\mathcal{U}$", "$\\partial_{xy} \\mathcal{U}$\n(Hessian)", "$\\partial_{yy} \\mathcal{U}$"]
    x = np.arange(len(keys))
    w = 0.36
    v0 = [d0_ic[k] for k in keys]
    v4 = [d4_ic[k] for k in keys]
    axes[0].bar(x - w/2, v0, w, color=C_GRAY, alpha=0.85, label="D0 Plain (79.7M Ouro)")
    axes[0].bar(x + w/2, v4, w, color=C_BLUE, alpha=0.92, label="D4 Prospective (79.7M Ouro)")
    for i, (a, b) in enumerate(zip(v0, v4)):
        axes[0].text(i + w/2, b + 0.02, f"{b:.3f}", ha="center", va="bottom", fontsize=8.3, color=C_BLUE, fontweight="bold")
    axes[0].set_xticks(x); axes[0].set_xticklabels(lbls)
    axes[0].set_ylim(0, 1.15)
    axes[0].set_ylabel("Recovered Taylor Vector Cosine Similarity")
    axes[0].set_title("Interactive Cubic Operator: 1st & 2nd Derivatives")
    axes[0].legend(loc="lower right")
    axes[0].grid(axis="y", alpha=0.25)

    # Right: Additive Zero-XY False-Positive Interaction Rejection + Derivative Accuracy
    cats = ["D0 Naive\nOutput FP", "D0 Latent\nOperator FP", "D4 Naive\nOutput FP", "D4 Latent\nOperator FP"]
    vals = [d0_ad["naive_output_xy_to_dx_ratio"], d0_ad["latent_xy_to_dx_ratio"],
            d4_ad["naive_output_xy_to_dx_ratio"], d4_ad["latent_xy_to_dx_ratio"]]
    cols = [C_RED, C_ORANGE, C_TEAL, C_GREEN]
    b2 = axes[1].bar(np.arange(4), vals, color=cols, width=0.52)
    for b, v in zip(b2, vals):
        axes[1].text(b.get_x() + b.get_width()/2, v + 0.03, f"{v:.4f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    axes[1].set_xticks(np.arange(4)); axes[1].set_xticklabels(cats)
    axes[1].set_ylim(0, 1.25)
    axes[1].set_ylabel("Spurious Interaction Ratio $\\|\\hat{\\partial}_{xy}\\| / \\|\\hat{\\partial}_x\\|$ (Lower=Better)")
    axes[1].set_title("Additive Zero-XY Operator: False-Positive Curvature Audit")
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("Fig 1 [P1A Real Ouro-1.4B 79.7M]: Inverse Taylor Derivative & Mixed-Hessian Recovery", y=1.02, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig01_p1a_inverse_taylor_hessian.png")
    plt.close(fig)


# ---------------- FIG 2: P1B Stochastic Realization U(xi) vs Conditional Expectation E[U] ---------------- #
def make_fig02():
    cfgs = ["K64_rep4", "K128_rep1", "K128_rep4", "K128_rep8"]
    lbls = ["K=64\nrep=4", "K=128\nrep=1", "K=128\nrep=4", "K=128\nrep=8"]
    x = np.arange(len(cfgs))
    w = 0.25

    d4 = dp12["arms"]["D4_prospective"]["p1b_stochastic_vs_expectation"]
    d0 = dp12["arms"]["D0_plain"]["p1b_stochastic_vs_expectation"]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))
    e4 = [d4[k]["R2_vs_CondExpectation_E_U"] for k in cfgs]
    s4 = [d4[k]["R2_vs_SingleDraw_U_xi"] for k in cfgs]
    u4 = [d4[k]["unseen_probe_R2"] for k in cfgs]
    axes[0].bar(x - w, e4, w, color=C_BLUE, label="vs Cond. Expectation $\\overline{\\mathcal{U}}=\\mathbb{E}_\\xi[\\mathcal{U}]$")
    axes[0].bar(x,     s4, w, color=C_ORANGE, label="vs Single Stochastic Draw $\\mathcal{U}(\\xi)$")
    axes[0].bar(x + w, u4, w, color=C_GREEN, label="Unseen Probe R²")
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_xticks(x); axes[0].set_xticklabels(lbls)
    axes[0].set_ylim(-0.4, 1.12)
    axes[0].set_ylabel("R² (D4 Prospective, 79.7M Ouro)")
    axes[0].set_title("D4: Conditional Expectation vs Single Stochastic Draw")
    axes[0].legend(loc="lower right", fontsize=8.2)
    axes[0].grid(axis="y", alpha=0.25)

    # Right: D4 vs D0 on E[U] + 95% Predictive Interval Coverage
    e0 = [max(-0.5, d0[k]["R2_vs_CondExpectation_E_U"]) for k in cfgs]
    cov4 = [d4[k]["stoch_95pct_interval_coverage"] for k in cfgs]
    axes[1].bar(x - w/2, e0, w, color=C_GRAY, alpha=0.85, label="D0 Plain vs $\\mathbb{E}_\\xi[\\mathcal{U}]$ (clipped -0.5)")
    axes[1].bar(x + w/2, e4, w, color=C_BLUE, alpha=0.92, label="D4 Prospective vs $\\mathbb{E}_\\xi[\\mathcal{U}]$")
    axes[1].plot(x, cov4, "o-", color=C_RED, lw=2.1, ms=6.5, label="D4 95% Predictive Interval Coverage")
    axes[1].axhline(0.95, color=C_RED, ls=":", lw=1.2, label="Nominal 95% Coverage")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xticks(x); axes[1].set_xticklabels(lbls)
    axes[1].set_ylim(-0.6, 1.12)
    axes[1].set_ylabel("R² / Coverage Probability")
    axes[1].set_title("D4 vs D0 Gain (+0.563) & Uncertainty Calibration")
    axes[1].legend(loc="lower right", fontsize=8.1)
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("Fig 2 [P1B Real Ouro-1.4B 79.7M]: Stochastic Operator $\\mathcal{U}(\\xi)$ vs Conditional Expectation $\\mathbb{E}_\\xi[\\mathcal{U}]$", y=1.02, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig02_p1b_stochastic_vs_expectation.png")
    plt.close(fig)


# ---------------- FIG 3: P2 Equal-48-Obs & Equal-FLOPs on 79.7M D0 vs D4 + Solving the I_min Anomaly ---------------- #
def make_fig03():
    p2_0 = dp12["arms"]["D0_plain"]["p2_equal_budget_79M"]
    p2_4 = dp12["arms"]["D4_prospective"]["p2_equal_budget_79M"]
    cfgs = ["Last_x48", "4Loop_x12", "8Loop_x6", "FLOP48_Last_x12"]
    lbls = ["Last×48\n(192 FLOP)", "4Loop×12\n(48 FLOP)", "8Loop×6\n(48 FLOP)", "Last×12\n(48 FLOP)"]
    x = np.arange(len(cfgs))
    w = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.5))
    r0 = [max(-1.0, p2_0[k]["param_R2"]) for k in cfgs]
    r4 = [p2_4[k]["param_R2"] for k in cfgs]
    axes[0].bar(x - w/2, r0, w, color=C_GRAY, alpha=0.85, label="D0 Plain (clipped at -1.0)")
    axes[0].bar(x + w/2, r4, w, color=C_BLUE, alpha=0.92, label="D4 Prospective")
    for i, v in enumerate(r4):
        axes[0].text(i + w/2, v + 0.025, f"{v:+.3f}", ha="center", va="bottom", fontsize=8.4, color=C_BLUE, fontweight="bold")
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].axhline(0.80, color=C_GREEN, ls="--", lw=1.2, label="Strong Threshold (0.80)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(lbls, fontsize=8.6)
    axes[0].set_ylim(-1.1, 1.12)
    axes[0].set_ylabel("ParamSub R² (Discrete K=64 GRPO-like)")
    axes[0].set_title("Synergy: D4 Data + 8Loop×6 Hits +0.9084 at 1/4 FLOPs!")
    axes[0].legend(loc="lower right", fontsize=8.2)
    axes[0].grid(axis="y", alpha=0.25)

    # Right: Solving the I_min Anomaly on D4 (I_min vs Target Alignment & Target-Weighted Inv Info!)
    sub = ["Last_x48", "4Loop_x12", "8Loop_x6"]
    slbl = ["Last×48\n(192 FLOP)", "4Loop×12\n(48 FLOP)", "8Loop×6\n(48 FLOP)"]
    xs = np.arange(3)
    al = [p2_4[k]["target_alignment"] for k in sub]
    tw = [p2_4[k]["target_weighted_inv_info"] * 1e10 for k in sub]
    ax2 = axes[1]
    b_al = ax2.bar(xs - 0.18, al, 0.34, color=C_GREEN, label="Target Alignment $\\mathrm{Align}(A_R, \\Sigma_z)$ (Higher=Better)")
    ax2.set_xticks(xs); ax2.set_xticklabels(slbl)
    ax2.set_ylim(0, 0.48)
    ax2.set_ylabel("Target Subspace Alignment", color=C_GREEN)
    ax2.set_title("Solving the $I_{\\min}$ Anomaly (D4 79.7M):\n8Loop×6 Has Higher Target Alignment & Lower Weighted Var!")
    ax2.grid(axis="y", alpha=0.25)
    ax3 = ax2.twinx()
    ax3.bar(xs + 0.18, tw, 0.34, color=C_ORANGE, alpha=0.85, label="Target-Weighted $\\mathrm{tr}(\\mathcal{I}_R^{-1}\\Sigma_z) \\times 10^{10}$ (Lower=Better)")
    ax3.set_ylabel("Target-Weighted Var ($\\times 10^{-10}$, Lower=Better)", color=C_ORANGE)
    ax3.spines["right"].set_visible(True)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax3.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8)

    fig.suptitle("Fig 3 [P2 Real Ouro-1.4B 79.7M]: Equal-Budget Loop Observation & Target-Alignment Resolution", y=1.02, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig03_p2_equal_budget_anomaly.png")
    plt.close(fig)


# ---------------- FIG 4: P3 Small Model Counterfactual SGD vs AdamW & Drift-Projected Perm C ---------------- #
def make_fig04():
    c = dp3s["summary"]["confirm_6seeds_t95"]
    ts = ["0", "8", "32", "64", "128"]
    xs = np.arange(len(ts))

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.5))
    # Left: Counterfactual Weight Direction Cos (SGD vs AdamW, D0 vs D4)
    for opt_t, reg, lbl, col, fmt in [
        ("sgd",   "D4_prospective", "D4 SGD Counterfactual Cos", C_GREEN, "o-"),
        ("sgd",   "D0_plain",       "D0 SGD Counterfactual Cos", C_TEAL,  "s--"),
        ("adamw", "D4_prospective", "D4 AdamW Counterfactual Cos", C_BLUE, "D-"),
        ("adamw", "D0_plain",       "D0 AdamW Counterfactual Cos (87.6× blowup!)", C_RED, "^--"),
    ]:
        ys = [c[opt_t][reg][t]["cf_dir_cos"][0] for t in ts]
        axes[0].plot(xs, ys, fmt, color=col, lw=2.1, ms=6, label=lbl)
    axes[0].set_xticks(xs); axes[0].set_xticklabels([f"t={t}" for t in ts])
    axes[0].set_ylim(-0.1, 1.08)
    axes[0].set_xlabel("Ordinary Continuation Steps")
    axes[0].set_ylabel("True Counterfactual $\\cos(\\delta W_0^{RL}, \\delta W_t^{RL})$")
    axes[0].set_title("Strict Counterfactual Pairing: Why AdamW Broke D0")
    axes[0].legend(loc="lower left", fontsize=8.0)
    axes[0].grid(alpha=0.25)

    # Right: AdamW Frozen Permission C (PermC_driftProj vs PermC_raw vs PermB, Student-t 95% CI)
    for reg, key, lbl, col, fmt in [
        ("D4_prospective", "permB_ctrl_cos",      "D4 Perm B (Control Ref)", C_GREEN, "o-"),
        ("D4_prospective", "permC_driftproj_cos", "D4 Perm C (Drift-Proj Frozen, Zero Ctrl!)", C_BLUE, "s-"),
        ("D4_prospective", "permC_raw_cos",       "D4 Perm C (Raw Frozen)", C_ORANGE, "^--"),
        ("D0_plain",       "permC_raw_cos",       "D0 Perm C (Raw Frozen)", C_RED, "x:"),
    ]:
        m = np.array([c["adamw"][reg][t][key][0] for t in ts])
        ci = np.array([c["adamw"][reg][t][key][1] for t in ts])
        axes[1].plot(xs, m, fmt, color=col, lw=2.1, ms=6, label=lbl)
        if key == "permC_driftproj_cos":
            axes[1].fill_between(xs, m - ci, m + ci, color=col, alpha=0.14)
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xticks(xs); axes[1].set_xticklabels([f"t={t}" for t in ts])
    axes[1].set_ylim(-0.45, 0.95)
    axes[1].set_xlabel("AdamW Ordinary Continuation Steps")
    axes[1].set_ylabel("Decoded Credit Cosine (Exact Student-t 95% CI)")
    axes[1].set_title("AdamW: Drift-Projected Frozen Perm C Rescues t=64 (+0.377)")
    axes[1].legend(loc="lower left", fontsize=7.9)
    axes[1].grid(alpha=0.25)

    fig.suptitle("Fig 4 [P3 Small 4-Loop, 6 Confirm Seeds]: Strict Counterfactual Pairing & Drift-Projected Permission C", y=1.02, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig04_p3_small_counterfactual_sgd_adamw.png")
    plt.close(fig)


# ---------------- FIG 5: P3 Real Ouro-1.4B (79.7M) 0..64-Step Counterfactual & Frozen Perm C ---------------- #
def make_fig05():
    a0 = dp3o["arms"]["D0_plain"]["by_step"]
    a4 = dp3o["arms"]["D4_prospective"]["by_step"]
    ts = ["0", "8", "16", "32", "64"]
    xs = np.arange(len(ts))

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))
    axes[0].plot(xs, [a4[t]["cf_dir_cos"] for t in ts], "o-", color=C_GREEN, lw=2.2, ms=6.5, label="D4 Counterfactual Weight Cos")
    axes[0].plot(xs, [a0[t]["cf_dir_cos"] for t in ts], "s--", color=C_RED, lw=2.0, ms=6, label="D0 Counterfactual Weight Cos")
    axes[0].plot(xs, [a4[t]["cf_norm_ratio"] for t in ts], "D:", color=C_BLUE, lw=1.8, ms=5.5, label="D4 Counterfactual Norm Ratio")
    axes[0].plot(xs, [a0[t]["cf_norm_ratio"] for t in ts], "^:", color=C_ORANGE, lw=1.8, ms=5.5, label="D0 Counterfactual Norm Ratio")
    axes[0].set_xticks(xs); axes[0].set_xticklabels([f"t={t}" for t in ts])
    axes[0].set_xlabel("Ordinary Math-QA Continuation Steps")
    axes[0].set_ylabel("Cosine / Norm Ratio")
    axes[0].set_title("Real Ouro-1.4B (79.7M): True Counterfactual Weight Survival")
    axes[0].legend(loc="best", fontsize=8.2)
    axes[0].grid(alpha=0.25)

    for arm_d, lbl_p, col_r, col_p in [
        (a4, "D4", C_ORANGE, C_BLUE),
        (a0, "D0", C_GRAY,   C_RED),
    ]:
        axes[1].plot(xs, [arm_d[t]["permC_driftproj_cos"] for t in ts], "o-", color=col_p, lw=2.2, ms=6.5, label=f"{lbl_p} Perm C (Drift-Proj Frozen)")
        axes[1].plot(xs, [arm_d[t]["permC_raw_cos"] for t in ts], "s--", color=col_r, lw=1.7, ms=5.5, label=f"{lbl_p} Perm C (Raw Frozen)")
    axes[1].plot(xs, [a4[t]["permB_ctrl_cos"] for t in ts], "D:", color=C_GREEN, lw=1.8, ms=5.5, label="D4 Perm B (Counterfactual Ref)")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xticks(xs); axes[1].set_xticklabels([f"t={t}" for t in ts])
    axes[1].set_ylim(-0.35, 1.10)
    axes[1].set_xlabel("Ordinary Math-QA Continuation Steps")
    axes[1].set_ylabel("Decoded Credit Direction Cosine")
    axes[1].set_title("Real Ouro-1.4B (79.7M): Frozen Permission C Over 64 Steps")
    axes[1].legend(loc="lower left", fontsize=8.0)
    axes[1].grid(alpha=0.25)

    fig.suptitle("Fig 5 [P3 Real Ouro-1.4B 79.7M]: 64-Step Strict Counterfactual Retention & Drift-Projected Perm C", y=1.02, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig05_p3_ouro_64step_counterfactual.png")
    plt.close(fig)


# ---------------- FIG 6: P1 Small Model Curvature-Subtracted Inverse Taylor (CS-IT) Audit ---------------- #
def make_fig06():
    c = dp1s["summary"]["confirm_6seeds_t95"]["interactive_cubic"]
    keys = [("lin_dx_cos", "cs_dx_cos", "$\\partial_x$"),
            ("lin_dxy_cos", "cs_dxy_cos", "$\\partial_{xy}$")]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    all_k = ["cs_dx_cos", "cs_dy_cos", "cs_dxx_cos", "cs_dxy_cos", "cs_dyy_cos", "cs_dxxy_cos"]
    lbls = ["$\\partial_x$", "$\\partial_y$", "$\\partial_{xx}$", "$\\partial_{xy}$", "$\\partial_{yy}$", "$\\partial_{xxy}$ (3rd)"]
    ms = [c[k][0] for k in all_k]
    cis = [c[k][1] for k in all_k]
    x = np.arange(len(all_k))
    ax.bar(x, ms, yerr=cis, capsize=4, color=[C_BLUE, C_BLUE, C_TEAL, C_GREEN, C_TEAL, C_PURPLE], alpha=0.88, width=0.55)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(lbls)
    ax.set_ylim(-0.1, 1.15)
    ax.set_ylabel("Recovered Derivative Cosine (Exact Student-t 95% CI, n=6)")
    ax.set_title("Fig 6 [P1 Small 4-Loop, 6 Confirm Seeds]: CS-IT 1st, 2nd & 3rd Order Derivative Recovery")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig06_p1_small_csit_derivatives.png")
    plt.close(fig)


if __name__ == "__main__":
    for fn in [make_fig01, make_fig02, make_fig03, make_fig04, make_fig05, make_fig06]:
        fn()
        print("Generated:", fn.__name__, flush=True)
    print("ALL 6 P1-P3 FIGURES GENERATED SUCCESSFULLY!", flush=True)
