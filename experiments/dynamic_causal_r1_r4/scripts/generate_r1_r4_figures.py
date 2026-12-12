import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES_DIR = "/home/ma-user/dyn_r1_r4/results"
FIG_DIR = "/home/ma-user/dyn_r1_r4/figures"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

with open(f"{RES_DIR}/r1_r2_ouro.json") as f:
    r1_r2_ouro = json.load(f)
with open(f"{RES_DIR}/r1_r2_small.json") as f:
    r1_r2_small = json.load(f)
with open(f"{RES_DIR}/r3_r4_dynamic_ouro.json") as f:
    r3_r4_ouro = json.load(f)
with open(f"{RES_DIR}/r4_free_dynamics_small.json") as f:
    r4_small = json.load(f)

ARMS = ["D0_plain", "D4_prospective", "D5_random_pool"]
ARM_LABELS = ["D0\n(Plain)", "D4\n(Prosp.)", "D5\n(RandPool)"]

# ==============================================================================
# FIG 01: R1 FULL 3x3 CROSS-OBSERVABILITY MATRIX (OURO-1.4B + SMALL 6 SEEDS)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

ouro_r2 = np.array([[r1_r2_ouro["r1_3x3_matrix"][s][r]["param_R2"] for r in ARMS] for s in ARMS])
ouro_err = np.array([[r1_r2_ouro["r1_3x3_matrix"][s][r]["rel_l2_err"] * 100.0 for r in ARMS] for s in ARMS])
ouro_smin = np.array([[r1_r2_ouro["r1_3x3_matrix"][s][r]["sigma_min_A_on_Qsrc"] for r in ARMS] for s in ARMS])
small_r2 = np.array([[r1_r2_small["r1_3x3_matrix"][s][r][0] for r in ARMS] for s in ARMS])
small_ci = np.array([[r1_r2_small["r1_3x3_matrix"][s][r][1] for r in ARMS] for s in ARMS])

im0 = axes[0].imshow(ouro_r2, cmap="YlGnBu", vmin=0.50, vmax=1.00)
axes[0].set_title("A. Real Ouro-1.4B (79.7M): Param R²")
axes[0].set_xticks(range(3)); axes[0].set_xticklabels(ARM_LABELS)
axes[0].set_yticks(range(3)); axes[0].set_yticklabels(ARM_LABELS)
axes[0].set_xlabel("Receiver Weight / Readout State (j)")
axes[0].set_ylabel("Update Source Geometry (i)")
for i in range(3):
    for j in range(3):
        val = ouro_r2[i, j]
        color = "white" if val > 0.82 else "black"
        axes[0].text(j, i, f"{val:.3f}\n({ouro_err[i,j]:.1f}% err)", ha="center", va="center",
                     color=color, fontsize=9.2, fontweight="bold")
fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04, label="Param R²")

im1 = axes[1].imshow(ouro_err, cmap="YlOrRd", vmin=0.0, vmax=65.0)
axes[1].set_title("B. Real Ouro-1.4B: Rel. L2 Error & σ_min(A)")
axes[1].set_xticks(range(3)); axes[1].set_xticklabels(ARM_LABELS)
axes[1].set_yticks(range(3)); axes[1].set_yticklabels(ARM_LABELS)
axes[1].set_xlabel("Receiver Weight / Readout State (j)")
for i in range(3):
    for j in range(3):
        val = ouro_err[i, j]
        color = "white" if val > 38.0 else "black"
        axes[1].text(j, i, f"{val:.1f}%\nσ={ouro_smin[i,j]:.1f}", ha="center", va="center",
                     color=color, fontsize=9.2, fontweight="bold")
fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="Relative L2 Error (%)")

im2 = axes[2].imshow(small_r2, cmap="YlGnBu", vmin=0.88, vmax=1.00)
axes[2].set_title("C. Shared 4-Loop (6 Seeds, t-95% CI): Param R²")
axes[2].set_xticks(range(3)); axes[2].set_xticklabels(ARM_LABELS)
axes[2].set_yticks(range(3)); axes[2].set_yticklabels(ARM_LABELS)
axes[2].set_xlabel("Receiver Weight / Readout State (j)")
for i in range(3):
    for j in range(3):
        val = small_r2[i, j]
        ci = small_ci[i, j]
        color = "white" if val > 0.955 else "black"
        axes[2].text(j, i, f"{val:.3f}\n±{ci:.3f}", ha="center", va="center",
                     color=color, fontsize=9.2, fontweight="bold")
fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04, label="Param R²")

fig.suptitle("R1: Full 3×3 Cross-Observability Matrix (Fixed Update Source i Applied to Receiver j)",
             fontsize=13, fontweight="bold", y=1.03)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/fig01_r1_3x3_cross_observability.png")
plt.close()

# ==============================================================================
# FIG 02: R2 EXACT NON-TAYLOR FOUR-CORNER DECOMPOSITION ON REAL ADAMW STATES
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.7))

# Panel A: Ouro-1.4B Norms (||I_f||, ||I_learn||, ||I_read||)
cats = ["D0\nZero-IU Ctrl", "D4\nZero-IU Ctrl", "D0\nReal AdamW", "D4\nReal AdamW"]
keys = [("D0_plain", "exact_zero_IU_neg_ctrl"), ("D4_prospective", "exact_zero_IU_neg_ctrl"),
        ("D0_plain", "interactive_real_adamw"), ("D4_prospective", "interactive_real_adamw")]
n_if = [r1_r2_ouro["r2_four_corner_adamw"][a][k]["norm_I_f"] for a, k in keys]
n_il = [r1_r2_ouro["r2_four_corner_adamw"][a][k]["norm_I_learning"] for a, k in keys]
n_ir = [r1_r2_ouro["r2_four_corner_adamw"][a][k]["norm_I_readout"] for a, k in keys]

x = np.arange(len(cats))
w = 0.26
b1 = axes[0].bar(x - w, n_if, w, label="||I_f|| (Raw 4-Corner)", color="#4C72B0")
b2 = axes[0].bar(x,     n_il, w, label="||I_learning|| (Exact)", color="#2CA02C")
b3 = axes[0].bar(x + w, n_ir, w, label="||I_readout|| (Curvature)", color="#DD8452")
for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2, h + 0.6, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=7.8)
axes[0].set_xticks(x); axes[0].set_xticklabels(cats)
axes[0].set_ylabel("Output Vector L2 Norm")
axes[0].set_ylim(0, 38.5)
axes[0].set_title("A. Ouro-1.4B Exact Identity: I_f = I_learn + I_read")
axes[0].legend(frameon=False, loc="upper left")
axes[0].text(0.5, 31.0, "Identity Err = 0.00e+00\nD4 cuts Zero-IU ||I_read|| by 2.67×",
             fontsize=8.5, bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7E6", ec="#DD8452"))

# Panel B: Energy Share on Interactive Real AdamW
arms_2 = ["D0 (Plain)", "D4 (Prospective)"]
learn_share = [r1_r2_ouro["r2_four_corner_adamw"][a]["interactive_real_adamw"]["learning_energy_share"] * 100 for a in ["D0_plain", "D4_prospective"]]
read_share = [r1_r2_ouro["r2_four_corner_adamw"][a]["interactive_real_adamw"]["readout_curvature_share"] * 100 for a in ["D0_plain", "D4_prospective"]]
x2 = np.arange(2)
axes[1].bar(x2, learn_share, 0.48, label="Learning Interaction Share (%)", color="#2CA02C")
axes[1].bar(x2, read_share, 0.48, bottom=learn_share, label="Readout Curvature Share (%)", color="#DD8452")
for i in range(2):
    axes[1].text(i, learn_share[i]/2, f"{learn_share[i]:.2f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=10)
    axes[1].text(i, learn_share[i] + read_share[i]/2, f"{read_share[i]:.2f}%", ha="center", va="center", color="black", fontweight="bold", fontsize=9.2)
axes[1].set_xticks(x2); axes[1].set_xticklabels(arms_2)
axes[1].set_ylabel("Decomposition Energy Share (%)")
axes[1].set_ylim(0, 108)
axes[1].set_title("B. Interactive AdamW: Curvature Share Cut 2.04×")
axes[1].legend(frameon=False, loc="lower center")

# Panel C: Isolated Black-Box Inversion Cosine (Ouro-1.4B vs Small 6-Seed)
bb_labels = ["Ouro-1.4B\nD0", "Ouro-1.4B\nD4", "Small 4-Loop\nD0 (6s)", "Small 4-Loop\nD4 (6s)"]
bb_cos = [
    r1_r2_ouro["r2_four_corner_adamw"]["D0_plain"]["interactive_real_adamw"]["blackbox_I_U_dir_cos"],
    r1_r2_ouro["r2_four_corner_adamw"]["D4_prospective"]["interactive_real_adamw"]["blackbox_I_U_dir_cos"],
    r1_r2_small["r2_four_corner"]["D0_plain"]["dir_cos"][0],
    r1_r2_small["r2_four_corner"]["D4_prospective"]["dir_cos"][0],
]
bb_ci = [0.0, 0.0, r1_r2_small["r2_four_corner"]["D0_plain"]["dir_cos"][1], r1_r2_small["r2_four_corner"]["D4_prospective"]["dir_cos"][1]]
colors_bb = ["#4C72B0", "#55A868", "#8172B3", "#64B5CD"]
x3 = np.arange(4)
bars_bb = axes[2].bar(x3, bb_cos, 0.55, yerr=bb_ci, capsize=4, color=colors_bb, edgecolor="black", linewidth=0.6)
for i, v in enumerate(bb_cos):
    off = bb_ci[i] + 0.03
    axes[2].text(i, v + off, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
axes[2].axhline(0.90, color="#C44E52", linestyle="--", linewidth=1.2, label="0.90 Target (Linear J_0 Limit)")
axes[2].set_xticks(x3); axes[2].set_xticklabels(bb_labels)
axes[2].set_ylabel("Black-Box I_U Direction Cosine")
axes[2].set_ylim(0, 1.08)
axes[2].set_title("C. Black-Box Linear-J0 Limit on Large AdamW Steps")
axes[2].legend(frameon=False, loc="lower right")

fig.suptitle("R2: Exact Non-Taylor Four-Corner Decomposition on Real Evolved AdamW States",
             fontsize=13, fontweight="bold", y=1.03)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/fig02_r2_exact_four_corner_adamw.png")
plt.close()

# ==============================================================================
# FIG 03: R3 REAL OURO-1.4B DYNAMIC-GRADIENT INVERSION & Q0 COVERAGE
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

r3 = r3_r4_ouro["r3_dynamic_gradient"]
metrics_lbl = ["Dynamic Step\nParam R²", "Dynamic Step\nDir. Cosine", "Static Q0\nMean Coverage", "Static Q0\nMin Coverage"]
metrics_val = [r3["dynamic_step_param_R2"], r3["dynamic_step_dir_cos"],
               r3["Q0_subspace_coverage_mean"], r3["Q0_subspace_coverage_min"]]
cols_r3 = ["#2CA02C", "#1F77B4", "#FF7F0E", "#D62728"]
xr3 = np.arange(4)
bars_r3 = axes[0].bar(xr3, metrics_val, 0.55, color=cols_r3, edgecolor="black", linewidth=0.6)
for i, v in enumerate(metrics_val):
    axes[0].text(i, v + 0.015, f"{v:.4f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
axes[0].axhline(0.80, color="gray", linestyle="--", linewidth=1.1, label="R3 Target (0.80)")
axes[0].set_xticks(xr3); axes[0].set_xticklabels(metrics_lbl)
axes[0].set_ylim(0.55, 1.06)
axes[0].set_ylabel("Score / Energy Fraction")
axes[0].set_title("A. Real Ouro-1.4B: Live Dynamic Gradient vs Static Q0")
axes[0].legend(frameon=False, loc="lower left")

# Panel B: Parameter Trajectory R2 over t=1,4,8,16
ts = ["1", "4", "8", "16"]
t_ints = [1, 4, 8, 16]
pt = r3_r4_ouro["r4_free_dynamics"]["param_traj_R2"]
y_fnl = [pt[t]["free_dyn_nl"] for t in ts]
y_lin = [max(pt[t]["linear_base"], -1.8) for t in ts]
y_nh  = [max(pt[t]["no_hist_base"], -1.8) for t in ts]

axes[1].plot(t_ints, y_fnl, "o-", color="#2CA02C", linewidth=2.4, markersize=7, label="FreeNL (Dynamic G_t + Momentum)")
axes[1].plot(t_ints, y_lin, "s--", color="#4C72B0", linewidth=1.8, markersize=6, label="Linear Baseline (clipped at -1.8)")
axes[1].plot(t_ints, y_nh,  "^:", color="#DD8452", linewidth=1.8, markersize=6, label="No-History Baseline (clipped at -1.8)")
for i, t in enumerate(ts):
    axes[1].text(t_ints[i], y_fnl[i] + 0.08, f"{pt[t]['free_dyn_nl']:.3f}", ha="center", color="#2CA02C", fontsize=8.8, fontweight="bold")
axes[1].annotate(f"NoHist: {pt['16']['no_hist_base']:.2f}", xy=(16, -1.8), xytext=(11.5, -1.55),
                 arrowprops=dict(arrowstyle="->", color="#DD8452"), color="#DD8452", fontsize=8.5, fontweight="bold")
axes[1].axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
axes[1].set_xticks(t_ints)
axes[1].set_xlabel("Autonomous Rollout Step (t)")
axes[1].set_ylabel("Parameter Trajectory R²")
axes[1].set_ylim(-1.95, 1.22)
axes[1].set_title("B. Real Ouro-1.4B: Autonomous Parameter Trajectory R²")
axes[1].legend(frameon=False, loc="lower left")

fig.suptitle("R3: Dynamic-Gradient Operator Inversion on Real Ouro-1.4B (79.7M Trainable Params)",
             fontsize=13, fontweight="bold", y=1.03)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/fig03_r3_dynamic_gradient_ouro.png")
plt.close()

# ==============================================================================
# FIG 04: R4 REAL OURO-1.4B 16-STEP FREE COUPLED DYNAMICS (ZERO TEACHER FORCING)
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6))

up = r3_r4_ouro["r4_free_dynamics"]["unseen_probe_R2"]
u_fnl = [up[t]["free_dyn_nl"] for t in ts]
u_lin = [max(up[t]["linear_base"], -1.8) for t in ts]
u_nh  = [max(up[t]["no_hist_base"], -1.8) for t in ts]
u_per = [max(up[t]["persistence"], -1.8) for t in ts]

axes[0].plot(t_ints, u_fnl, "o-", color="#2CA02C", linewidth=2.5, markersize=7.5, label="FreeNL (β̂=0.65 vs 0.65)")
axes[0].plot(t_ints, u_lin, "s--", color="#4C72B0", linewidth=1.8, markersize=6, label="Linear Baseline")
axes[0].plot(t_ints, u_nh,  "^:", color="#DD8452", linewidth=1.8, markersize=6, label="No-History Baseline")
axes[0].plot(t_ints, u_per, "d-.", color="#C44E52", linewidth=1.5, markersize=5.5, label="Persistence (clipped at -1.8)")
axes[0].axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
for i, t in enumerate(ts):
    axes[0].text(t_ints[i], u_fnl[i] + 0.08, f"{up[t]['free_dyn_nl']:.3f}", ha="center", color="#2CA02C", fontsize=8.8, fontweight="bold")
axes[0].annotate(f"Lin(t=8): {up['8']['linear_base']:.2f}\nNoHist(t=8): {up['8']['no_hist_base']:.2f}",
                 xy=(8, -1.8), xytext=(8.6, -1.35), arrowprops=dict(arrowstyle="->", color="gray"),
                 fontsize=8.2, bbox=dict(boxstyle="round,pad=0.25", fc="#F7F7F7", ec="gray"))
axes[0].set_xticks(t_ints)
axes[0].set_xlabel("Autonomous Rollout Step (t, Zero Teacher Forcing)")
axes[0].set_ylabel("Unseen-Probe Output Trajectory R²")
axes[0].set_ylim(-1.95, 1.22)
axes[0].set_title("A. Real Ouro-1.4B: FreeNL vs Baselines (Unseen Probes)")
axes[0].legend(frameon=False, loc="lower left")

# Panel B: Zoomed high-precision view of FreeNL (Unseen Probe vs Param Traj)
axes[1].plot(t_ints, u_fnl, "o-", color="#2CA02C", linewidth=2.5, markersize=8, label="Unseen-Probe Output R²")
axes[1].plot(t_ints, y_fnl, "s--", color="#1F77B4", linewidth=2.2, markersize=7, label="Parameter Trajectory R²")
for i, t in enumerate(ts):
    axes[1].text(t_ints[i], u_fnl[i] - 0.0045, f"{u_fnl[i]:.4f}", ha="center", va="top", color="#2CA02C", fontsize=8.6, fontweight="bold")
    axes[1].text(t_ints[i], y_fnl[i] + 0.0022, f"{y_fnl[i]:.4f}", ha="center", va="bottom", color="#1F77B4", fontsize=8.6, fontweight="bold")
axes[1].set_xticks(t_ints)
axes[1].set_xlabel("Autonomous Rollout Step (t)")
axes[1].set_ylabel("R² (Zoomed View)")
axes[1].set_ylim(0.945, 1.006)
axes[1].set_title("B. High-Precision Zoom: Coupled Weight & Output Tracking")
axes[1].legend(frameon=False, loc="lower right")

fig.suptitle("R4: Real Ouro-1.4B 16-Step Free-Evolving Coupled Weight + Momentum Dynamics",
             fontsize=13, fontweight="bold", y=1.03)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/fig04_r4_free_dynamics_ouro_16step.png")
plt.close()

# ==============================================================================
# FIG 05: R4 SMALL 4-LOOP 32-STEP FREE COUPLED DYNAMICS (6 CONFIRM SEEDS, t-95% CI)
# ==============================================================================
fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))

conf = r4_small["summary"]["confirm_6seeds_t95"]
dev  = r4_small["summary"]["dev_6seeds_t95"]
ts_s = ["1", "4", "8", "16", "32"]
t_s  = [1, 4, 8, 16, 32]

def get_series(d, key, clip=-1.5):
    m = [max(d[key][t][0], clip) for t in ts_s]
    e = [min(d[key][t][1], 0.8) if d[key][t][0] > clip else 0.0 for t in ts_s]
    return np.array(m), np.array(e)

m_fnl, e_fnl = get_series(conf, "free_dyn_nl")
m_lin, e_lin = get_series(conf, "linear_base")
m_nh,  e_nh  = get_series(conf, "no_hist_base")
m_per, e_per = get_series(conf, "persistence")

axes[0].errorbar(t_s, m_fnl, yerr=e_fnl, fmt="o-", color="#2CA02C", linewidth=2.5, markersize=7, capsize=4, label="FreeNL (β̂=0.70 exact)")
axes[0].errorbar(t_s, m_lin, yerr=e_lin, fmt="s--", color="#4C72B0", linewidth=1.8, markersize=6, capsize=3, label="Linear Baseline (clipped at -1.5)")
axes[0].errorbar(t_s, m_nh,  yerr=e_nh,  fmt="^:", color="#DD8452", linewidth=1.8, markersize=6, capsize=3, label="No-History Baseline")
axes[0].errorbar(t_s, m_per, yerr=e_per, fmt="d-.", color="#C44E52", linewidth=1.5, markersize=5.5, capsize=3, label="Persistence Baseline")
axes[0].axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
for i, t in enumerate(ts_s):
    axes[0].text(t_s[i], m_fnl[i] + 0.08, f"{conf['free_dyn_nl'][t][0]:.4f}", ha="center", color="#2CA02C", fontsize=8.2, fontweight="bold")
axes[0].annotate(f"Lin(t=32): {conf['linear_base']['32'][0]:.2f}", xy=(32, -1.5), xytext=(20.5, -1.25),
                 arrowprops=dict(arrowstyle="->", color="#4C72B0"), color="#4C72B0", fontsize=8.5, fontweight="bold")
axes[0].set_xticks(t_s)
axes[0].set_xlabel("Autonomous Rollout Step (t, Zero Teacher Forcing)")
axes[0].set_ylabel("Unseen-Probe Trajectory R² (Mean ± t-95% CI)")
axes[0].set_ylim(-1.65, 1.22)
axes[0].set_title("A. 6 Confirm Seeds: 32-Step Free Coupled Dynamics")
axes[0].legend(frameon=False, loc="lower left")

# Panel B: Dev vs Confirm Summary Bars
lbls_b = ["FreeNL R²\n(t=16)", "FreeNL R²\n(t=32)", "Evolved t=16\n4-Corner Cos", "Momentum\nβ̂ / β_true"]
dev_v  = [dev["free_dyn_nl"]["16"][0], dev["free_dyn_nl"]["32"][0], dev["evolved_t16_interaction_cos"][0], dev["beta_hat"][0] / 0.70]
dev_e  = [dev["free_dyn_nl"]["16"][1], dev["free_dyn_nl"]["32"][1], dev["evolved_t16_interaction_cos"][1], 0.0]
cnf_v  = [conf["free_dyn_nl"]["16"][0], conf["free_dyn_nl"]["32"][0], conf["evolved_t16_interaction_cos"][0], conf["beta_hat"][0] / 0.70]
cnf_e  = [conf["free_dyn_nl"]["16"][1], conf["free_dyn_nl"]["32"][1], conf["evolved_t16_interaction_cos"][1], 0.0]

xb = np.arange(4)
wb = 0.34
axes[1].bar(xb - wb/2, dev_v, wb, yerr=dev_e, capsize=4, label="Dev (6 Seeds)", color="#4C72B0")
axes[1].bar(xb + wb/2, cnf_v, wb, yerr=cnf_e, capsize=4, label="Confirm (6 Seeds)", color="#2CA02C")
for i in range(4):
    axes[1].text(xb[i] - wb/2, dev_v[i] + dev_e[i] + 0.001, f"{dev_v[i]:.4f}", ha="center", va="bottom", fontsize=8.0, rotation=0)
    axes[1].text(xb[i] + wb/2, cnf_v[i] + cnf_e[i] + 0.001, f"{cnf_v[i]:.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
axes[1].set_xticks(xb); axes[1].set_xticklabels(lbls_b)
axes[1].set_ylim(0.985, 1.006)
axes[1].set_ylabel("Metric Value (Zoomed [0.985, 1.006])")
axes[1].set_title("B. Dev vs Confirm Reproducibility (Exact Student-t 95% CI)")
axes[1].legend(frameon=False, loc="lower left")

fig.suptitle("R4: 12-Seed Free-Evolving Coupled Weight + Optimizer Dynamics & Evolved Interaction Prediction",
             fontsize=13, fontweight="bold", y=1.03)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/fig05_r4_free_dynamics_small_32step.png")
plt.close()

print("Generated all 5 publication-grade figures successfully!")
