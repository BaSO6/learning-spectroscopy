#!/usr/bin/env python3
"""
Generate 4 Nature-grade multi-panel figures for the Final Closing Campaign (N4-N7):
  - Fig 1 (N4): Qwen2.5-7B-Instruct 3-Seed Causality (Why D5 Beats D4) & Ordinary Task Non-Inferiority
  - Fig 2 (N5): Real Ouro-1.4B (79.7M) Genuine Third-Party Blind Evaluation (States, Derivatives, 16-Step Clone)
  - Fig 3 (N6): Exact Verification of rank(P_N^perp M) = dim(beta) Phase Transition & Zero-RL AUROC
  - Fig 4 (N7): Second Independent Loop Architecture (Huginn SwiGLU+RoPE+Input-Injection) Blind Reverse-Eng & Cloning
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES_DIR = "/home/ma-user/nature_final_n4_n6/results"
FIG_DIR = "/home/ma-user/nature_final_n4_n6/figures"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 10.2,
    "axes.titlesize": 11.6,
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

dn4 = json.load(open(f"{RES_DIR}/n4_qwen7b_causal.json"))
dn5 = json.load(open(f"{RES_DIR}/n5_ouro_blind_3p.json"))
dn6 = json.load(open(f"{RES_DIR}/n6_rank_boundary.json"))
dn7 = json.load(open(f"{RES_DIR}/n7_huginn_loop_clone.json"))

C_BLUE = "#1f77b4"
C_ORANGE = "#e67e22"
C_GREEN = "#2ca02c"
C_RED = "#d62728"
C_PURPLE = "#7f3c8d"
C_GRAY = "#666666"
C_TEAL = "#17becf"


# ---------------- FIG 1: N4 Qwen2.5-7B 3-Seed Causality (D5 vs D4) ---------------- #
def make_fig01():
    s = dn4["summary"]
    regs = ["D0_plain", "D4_prospective", "D4_bridge_no_neut", "D5_random_pool"]
    lbls = ["D0\nPlain", "D4\nProsp.", "D4\nNoNeut", "D5\nInterleaved"]
    x = np.arange(4)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    p_m = [s[r]["op1_param_R2"][0] for r in regs]
    p_s = [s[r]["op1_param_R2"][1] for r in regs]
    axes[0].bar(x, p_m, yerr=p_s, capsize=4, color=[C_GRAY, C_BLUE, C_TEAL, C_GREEN], alpha=0.9, width=0.52)
    for i, m in enumerate(p_m):
        axes[0].text(i, m + p_s[i] + 0.002, f"{m:.4f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    axes[0].set_xticks(x); axes[0].set_xticklabels(lbls)
    axes[0].set_ylim(0.92, 1.01)
    axes[0].set_ylabel("Op1 ParamSub R² (Mean ± SD, 3 Seeds)")
    axes[0].set_title("Qwen2.5-7B (lr=5e-6): D5 Interleaving Wins with 5× Lower Variance")
    axes[0].grid(axis="y", alpha=0.25)

    # Right: Readout nonlinearity residual & Ordinary CE loss (explains WHY D5 beats D4!)
    res_m = [s[r]["rel_obs_resid"][0] * 1000.0 for r in regs]
    ce_m = [s[r]["ord_ce"][0] for r in regs]
    ax2 = axes[1]
    ax2.bar(x - 0.18, res_m, 0.34, color=C_ORANGE, label="Rel Obs Nonlinearity Resid (×1e-3, Lower=Better)")
    ax2.set_xticks(x); ax2.set_xticklabels(lbls)
    ax2.set_ylabel("Readout Nonlinearity Resid (×10⁻³)", color=C_ORANGE)
    ax2.set_title("Causal Mechanism: D5 Cuts Nonlinearity 2.1× & Preserves Ord CE")
    ax2.grid(axis="y", alpha=0.25)
    ax3 = ax2.twinx()
    ax3.bar(x + 0.18, ce_m, 0.34, color=C_PURPLE, alpha=0.82, label="Ordinary Math-QA CE Loss (Lower=Better)")
    ax3.set_ylabel("Ordinary Math-QA CE Loss", color=C_PURPLE)
    ax3.spines["right"].set_visible(True)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax3.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.8)

    fig.suptitle("Fig 1 [N4 Real Qwen2.5-7B-Instruct, 3 Seeds]: Causal Explanation of D5 Interleaving & Non-Inferiority", y=1.02, fontsize=12.4, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig01_n4_qwen7b_d5_causality.png")
    plt.close(fig)


# ---------------- FIG 2: N5 Real Ouro-1.4B Genuine Third-Party Blind Evaluation ---------------- #
def make_fig02():
    g0 = dn5["arms"]["D0_plain"]["blind_grade"]
    g4 = dn5["arms"]["D4_prospective"]["blind_grade"]
    c0 = dn5["arms"]["D0_plain"]["clone_16step"]
    c4 = dn5["arms"]["D4_prospective"]["clone_16step"]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.5))
    cats = ["Overall\nParamR²", "State\ns=-0.7", "State\ns=0.0", "State\ns=+0.7", "Clone-16\nTraj R²", "Clone-16\nProbe Cos"]
    v0 = [max(-1.0, g0["param_R2"]), max(-1.0, g0["per_state_R2"]["s_-0.7"]), max(-1.0, g0["per_state_R2"]["s_0.0"]),
          max(-1.0, g0["per_state_R2"]["s_+0.7"]), max(-1.0, c0["clone_16step_traj_R2"]), c0["clone_end_unseen_probe_cos"]]
    v4 = [g4["param_R2"], g4["per_state_R2"]["s_-0.7"], g4["per_state_R2"]["s_0.0"],
          g4["per_state_R2"]["s_+0.7"], c4["clone_16step_traj_R2"], c4["clone_end_unseen_probe_cos"]]
    x = np.arange(len(cats)); w = 0.36
    axes[0].bar(x - w/2, v0, w, color=C_GRAY, alpha=0.85, label="D0 Plain")
    axes[0].bar(x + w/2, v4, w, color=C_BLUE, alpha=0.92, label="D4 Prospective")
    for i, b in enumerate(v4):
        axes[0].text(i + w/2, max(0, b) + 0.025, f"{b:+.2f}", ha="center", va="bottom", fontsize=7.8, color=C_BLUE, fontweight="bold")
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_xticks(x); axes[0].set_xticklabels(cats, fontsize=8.3)
    axes[0].set_ylim(-1.1, 1.15)
    axes[0].set_ylabel("R² / Cosine (clipped at -1.0)")
    axes[0].set_title("Blind 3rd-Party Operator Recovery & 16-Step Cloning")
    axes[0].legend(loc="lower left")
    axes[0].grid(axis="y", alpha=0.25)

    # Right: All 7 Blind 1st & 2nd Derivatives (dx, dy, ds, dh, dxy, dxh, dxs)
    dkeys = ["dx", "dy", "ds", "dh", "dxy", "dxh", "dxs"]
    dlbls = ["$\\partial_x$", "$\\partial_y$", "$\\partial_s$", "$\\partial_h$", "$\\partial_{xy}$", "$\\partial_{xh}$", "$\\partial_{xs}$"]
    xd = np.arange(len(dkeys))
    dv0 = [g0["derivatives"][k]["cos"] for k in dkeys]
    dv4 = [g4["derivatives"][k]["cos"] for k in dkeys]
    axes[1].bar(xd - w/2, dv0, w, color=C_GRAY, alpha=0.85, label="D0 Plain")
    axes[1].bar(xd + w/2, dv4, w, color=C_GREEN, alpha=0.92, label="D4 Prospective")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xticks(xd); axes[1].set_xticklabels(dlbls)
    axes[1].set_ylim(-0.3, 1.15)
    axes[1].set_ylabel("Blind Derivative Vector Cosine")
    axes[1].set_title("Sealed 3rd-Party 1st & Mixed 2nd Derivatives (Unknown Formula!)")
    axes[1].legend(loc="lower right")
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("Fig 2 [N5 Real Ouro-1.4B 79.7M]: Genuine Independent Third-Party Blind Evaluation & Cloning", y=1.02, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig02_n5_ouro_blind_3rd_party.png")
    plt.close(fig)


# ---------------- FIG 3: N6 rank(P_N^perp M) = dim(beta) Identifiability Phase Transition ---------------- #
def make_fig03():
    s0 = dn6["summary"]["D0_plain"]
    s4 = dn6["summary"]["D4_prospective"]
    ks = ["0", "2", "4", "8", "12", "16", "24", "32"]
    xs = np.arange(len(ks))

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4))
    m4 = np.array([s4[k]["blind4_cos_mean"][0] for k in ks])
    c4 = np.array([s4[k]["blind4_cos_mean"][1] for k in ks])
    m0 = np.array([s0[k]["blind4_cos_mean"][0] for k in ks])
    axes[0].plot(xs, m4, "o-", color=C_BLUE, lw=2.3, ms=6.5, label="D4 4-Blind Cos (Zero Test-Time Ctrl!)")
    axes[0].fill_between(xs, m4 - c4, m4 + c4, color=C_BLUE, alpha=0.14)
    axes[0].plot(xs, m0, "s--", color=C_RED, lw=1.9, ms=6, label="D0 4-Blind Cos (Rank-Deficient s_min=0)")
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_xticks(xs); axes[0].set_xticklabels([f"k={k}" for k in ks])
    axes[0].set_ylim(-0.35, 0.72)
    axes[0].set_xlabel("Projected Drift Subspace Dimension $k_{\\mathrm{drift}}$")
    axes[0].set_ylabel("4-Blind-History Mean Cos (Student-t 95% CI)")
    axes[0].set_title("Inverted-U Phase Transition: Sweet Spot at $k=8$ (+0.410)")
    axes[0].legend(loc="upper right", fontsize=8.1)
    axes[0].grid(alpha=0.25)

    # Right: Zero-RL Detection AUROC & sigma_min(P_N^perp M)
    au4 = [s4[k]["zero_rl_auroc"][0] for k in ks]
    au0 = [s0[k]["zero_rl_auroc"][0] for k in ks]
    sm4 = [s4[k]["sigma_min_PM"][0] * 1000.0 for k in ks]
    ax2 = axes[1]
    l1 = ax2.plot(xs, au4, "o-", color=C_GREEN, lw=2.2, ms=6.5, label="D4 Zero-RL Detection AUROC (left)")
    l2 = ax2.plot(xs, au0, "s--", color=C_GRAY, lw=1.8, ms=5.5, label="D0 Zero-RL Detection AUROC (left)")
    ax2.axhline(0.5, color="k", ls=":", lw=1.0)
    ax2.set_xticks(xs); ax2.set_xticklabels([f"k={k}" for k in ks])
    ax2.set_ylim(0.35, 0.90)
    ax2.set_xlabel("Projected Drift Subspace Dimension $k_{\\mathrm{drift}}$")
    ax2.set_ylabel("Zero-RL Detection AUROC", color=C_GREEN)
    ax2.set_title("Zero-RL Detection AUROC (0.771) vs $\\sigma_{\\min}(P_N^\\perp M)$")
    ax2.grid(alpha=0.25)
    ax3 = ax2.twinx()
    l3 = ax3.plot(xs, sm4, "D:", color=C_PURPLE, lw=2.0, ms=5.5, label="D4 $\\sigma_{\\min}(P_N^\\perp M) \\times 10^3$ (right)")
    ax3.set_ylabel("$\\sigma_{\\min}(P_N^\\perp M) \\times 10^3$", color=C_PURPLE)
    ax3.spines["right"].set_visible(True)
    lines = l1 + l2 + l3
    ax2.legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=7.8)

    fig.suptitle("Fig 3 [N6, 6 Confirm Seeds]: Exact Empirical Verification of $\\mathrm{rank}(P_N^\\perp M)=\\dim(\\beta)$ Boundary", y=1.02, fontsize=12.4, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig03_n6_rank_boundary_phase.png")
    plt.close(fig)


# ---------------- FIG 4: N7 Second Independent Loop Architecture (Huginn SwiGLU+RoPE+Input-Injection) ---------------- #
def make_fig04():
    s = dn7["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4))

    cats = ["8Loop×6\n(48 FLOP)", "Last×48\n(192 FLOP)", "Last×12\n(48 FLOP)", "Clone-16\nTraj R²", "Clone-16\nTraj Cos", "Clone-16\nProbe Cos"]
    ms = [s["8Loopx6_param_R2"][0], s["Lastx48_param_R2"][0], s["FLOP48_Lastx12_param_R2"][0],
          s["clone_16step_traj_R2"][0], s["clone_16step_traj_cos"][0], s["clone_end_unseen_probe_cos"][0]]
    cis = [s["8Loopx6_param_R2"][1], s["Lastx48_param_R2"][1], s["FLOP48_Lastx12_param_R2"][1],
           s["clone_16step_traj_R2"][1], s["clone_16step_traj_cos"][1], s["clone_end_unseen_probe_cos"][1]]
    cols = [C_BLUE, C_GRAY, C_ORANGE, C_PURPLE, C_TEAL, C_GREEN]
    x = np.arange(len(cats))
    axes[0].bar(x, ms, yerr=cis, capsize=4, color=cols, alpha=0.88, width=0.56)
    axes[0].set_xticks(x); axes[0].set_xticklabels(cats, fontsize=8.3)
    axes[0].set_ylim(0, 1.15)
    axes[0].set_ylabel("Score (Student-t 95% CI, 6 Seeds)")
    axes[0].set_title("Huginn-Loop (RMSNorm+RoPE+SwiGLU): Equal-FLOP & 16-Step Clone")
    axes[0].grid(axis="y", alpha=0.25)

    dkeys = ["dx", "dy", "ds", "dh", "dxy", "dxh", "dxs"]
    dlbls = ["$\\partial_x$", "$\\partial_y$", "$\\partial_s$", "$\\partial_h$", "$\\partial_{xy}$", "$\\partial_{xh}$", "$\\partial_{xs}$"]
    xd = np.arange(len(dkeys))
    dm = [s["8Loopx6_derivatives_mean"][k]["cos"][0] for k in dkeys]
    dc = [s["8Loopx6_derivatives_mean"][k]["cos"][1] for k in dkeys]
    axes[1].bar(xd, dm, yerr=dc, capsize=4, color=[C_BLUE, C_BLUE, C_TEAL, C_TEAL, C_GREEN, C_ORANGE, C_GREEN], alpha=0.88, width=0.55)
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xticks(xd); axes[1].set_xticklabels(dlbls)
    axes[1].set_ylim(-0.3, 1.15)
    axes[1].set_ylabel("Blind Derivative Cosine (Student-t 95% CI)")
    axes[1].set_title("Blind 3rd-Party 1st & 2nd Derivatives on Huginn-Loop")
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("Fig 4 [N7 New Loop Architecture, 6 Seeds]: Huginn-Style SwiGLU+RoPE Loop Reverse-Engineering & Cloning", y=1.02, fontsize=12.4, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/fig04_n7_huginn_loop_clone.png")
    plt.close(fig)


if __name__ == "__main__":
    for fn in [make_fig01, make_fig02, make_fig03, make_fig04]:
        fn()
        print("Generated:", fn.__name__, flush=True)
    print("ALL 4 N4-N7 FIGURES GENERATED SUCCESSFULLY!", flush=True)
