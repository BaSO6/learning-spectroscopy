"""Generate the 3 publication-quality figures required by CODEX.md Section 5."""
import json, math
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path('out')
FIGS = OUT / 'figures'
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.size': 10, 'axes.titlesize': 11, 'axes.labelsize': 10,
    'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 8.5,
    'figure.dpi': 200,
})

# ============================================================
# FIGURE 1: E1-B-R R0-R3, Bifurcation Interventions & 2x2 Factorial
# ============================================================
diag = json.loads((OUT / 'e1b_diag_complement.json').read_text())
dev6 = json.loads((OUT / 'e1b_improved_dev6.json').read_text())
conf1 = json.loads((OUT / 'e1b_confirm_b1_4.json').read_text())
conf2 = json.loads((OUT / 'e1b_confirm_b5_8.json').read_text())
conf_recs = conf1['records'] + conf2['records']

fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

# Panel A: R0 -> R1 -> R2 -> R3 across the 4 Complement trajectories
ax = axes[0]
orig_layers = diag['wording_results']['orig']['layers']
keys = ['2026121201_matched', '2026121201_structured', '2026121202_matched', '2026121202_structured']
labels_k = ['S1 matched', 'S1 structured', 'S2 matched', 'S2 structured']
colors_k = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd']
x_layers = np.arange(4)
for k, lbl, col in zip(keys, labels_k, colors_k):
    c = orig_layers[k]['est_b_est_lam']
    vals = [c['R0'][-1]['dv_rel']*100, c['R1'][-1]['cum_rel']*100, c['R2'][-1]['cum_rel']*100, c['R3'][-1]['cum_rel']*100]
    ax.plot(x_layers, vals, marker='o', lw=2, color=col, label=lbl)
# Add true_b_est_lam for S1 structured (zero divergence!)
c_tb = orig_layers['2026121201_structured']['true_b_est_lam']
vals_tb = [c_tb['R0'][-1]['dv_rel']*100, c_tb['R1'][-1]['cum_rel']*100, c_tb['R2'][-1]['cum_rel']*100, c_tb['R3'][-1]['cum_rel']*100]
ax.plot(x_layers, vals_tb, marker='s', ls='--', lw=2, color='black', label='S1 struct (true b, est λ)')
ax.set_xticks(x_layers); ax.set_xticklabels(['R0\n(1-step)', 'R1\n(fixed G)', 'R2\n(fixed act)', 'R3\n(auton.)'])
ax.set_ylabel('Step-16 Relative L2 Error (%)')
ax.set_title('A. Complement 4-Layer Replay (R0 → R3)')
ax.grid(alpha=0.3); ax.legend(loc='upper left', frameon=True)

# Panel B: Single-Step Interventions (Step 9) & Explicit Wording Control
ax = axes[1]
ints = diag['wording_results']['orig']['interventions']
exp_layers = diag['wording_results']['explicit']['layers']
bar_groups = ['Baseline\nR3', 'Step 9\nfix b', 'Step 9\nfix λ', 'Step 9\nfix 1 digit', 'Explicit\nwording']
x_g = np.arange(len(bar_groups))
w = 0.2
for idx, (k, lbl, col) in enumerate(zip(keys, labels_k, colors_k)):
    base_v = orig_layers[k]['est_b_est_lam']['R3'][-1]['cum_rel']*100
    fb_v = ints[k]['step_9']['fix_b'][-1]['cum_rel']*100
    fl_v = ints[k]['step_9']['fix_lam'][-1]['cum_rel']*100
    fd_v = ints[k]['step_9']['fix_first_digit'][-1]['cum_rel']*100
    ex_v = exp_layers[k]['est_b_est_lam']['R3'][-1]['cum_rel']*100
    ax.bar(x_g + (idx - 1.5)*w, [base_v, fb_v, fl_v, fd_v, ex_v], width=w, color=col, label=lbl, alpha=0.88)
ax.set_xticks(x_g); ax.set_xticklabels(bar_groups)
ax.set_ylabel('Step-16 Autonomous R3 Error (%)')
ax.set_title('B. Single-Step Intervention & Wording Control')
ax.grid(axis='y', alpha=0.3)

# Panel C: 2x2 Factorial on Dev (n=6) and Independent Confirmation (n=8)
ax = axes[2]
arms_e1b = ['matched', 'task_only', 'structured', 'bridge_opt']
def mean_r3(recs, arm, est):
    return np.mean([r['pooled_r3']*100 for r in recs if r['arm']==arm and r['estimator']==est])
x_a = np.arange(len(arms_e1b))
w2 = 0.2
ax.bar(x_a - 1.5*w2, [mean_r3(dev6['records'], a, 'orig_linear') for a in arms_e1b], w2, color='#aec7e8', label='Dev (n=6) orig_linear')
ax.bar(x_a - 0.5*w2, [mean_r3(dev6['records'], a, 'ad_chord_gn') for a in arms_e1b], w2, color='#1f77b4', label='Dev (n=6) ad_chord_gn')
ax.bar(x_a + 0.5*w2, [mean_r3(conf_recs, a, 'orig_linear') for a in arms_e1b], w2, color='#ffbb78', label='Confirm (n=8) orig_linear')
ax.bar(x_a + 1.5*w2, [mean_r3(conf_recs, a, 'ad_chord_gn') for a in arms_e1b], w2, color='#ff7f0e', label='Confirm (n=8) ad_chord_gn')
ax.axhline(mean_r3(conf_recs, 'matched', 'orig_linear')*0.8, color='red', ls='--', lw=1.2, label='−20% practical target')
ax.set_xticks(x_a); ax.set_xticklabels(arms_e1b)
ax.set_ylabel('16-Step Autonomous R3 Pooled Error (%)')
ax.set_title('C. E1-B-R 2×2 Factorial (Dev n=6 & Confirm n=8)')
ax.grid(axis='y', alpha=0.3); ax.legend(loc='upper right', fontsize=7.5)

plt.tight_layout()
plt.savefig(FIGS / 'fig1_e1b_replay_and_factorial.png', bbox_inches='tight')
plt.close()

# ============================================================
# FIGURE 2: P1 Prospective Selection, Cross-Arch & Gauss-Newton
# ============================================================
p1_o = json.loads((OUT / 'p1_seeds_1_3.json').read_text())['records'] + json.loads((OUT / 'p1_seeds_4_6.json').read_text())['records']
p1_q = json.loads((OUT / 'p1_qwen_crossarch.json').read_text())['records']

fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

# Panel A: Ouro-1.4B Prospective ||A+||_F vs Noisy Test Error across all 4 sources & 6 arms
ax = axes[0]
src_colors = {'arith_add_sub': '#1f77b4', 'arith_mul_comp': '#ff7f0e', 'sciq_qa': '#2ca02c', 'squad_ce': '#d62728'}
arm_markers = {'untouched': 'x', 'matched': 'o', 'task_only': 's', 'structured': '^', 'bridge_opt': 'D', 'perm_control': 'v'}
for src, col in src_colors.items():
    xs = [r['proxy_pinv_F'] for r in p1_o if r['source']==src]
    ys = [r['test_err_lin_noisy'] for r in p1_o if r['source']==src]
    ax.scatter(xs, ys, color=col, alpha=0.65, s=26, label=src)
ax.set_xlabel('Prospective Proxy ||A†||_F (pre-test)')
ax.set_ylabel('Held-Out Noisy Test Error (σ=0.01)')
ax.set_title('A. Ouro-1.4B: Pre-Test ||A†||_F vs Held-Out Error')
ax.grid(alpha=0.3); ax.legend(loc='upper left', frameon=True)

# Panel B: Selector Comparison on Ouro-1.4B (left) & Qwen2.5-1.5B-Instruct (right, normalized to always_untouched=100%)
ax = axes[1]
def eval_sels(recs, mkey, rqkey):
    by_ss = defaultdict(dict)
    for r in recs: by_ss[(r['seed'], r['source'])][r['arm']] = r
    cand = ['untouched', 'matched', 'task_only', 'structured', 'bridge_opt']
    sels = [
        ('untouched', lambda r: 0 if r['arm']=='untouched' else 1),
        ('structured', lambda r: 0 if r['arm']=='structured' else 1),
        ('task_only', lambda r: 0 if r['arm']=='task_only' else 1),
        ('matched', lambda r: 0 if r['arm']=='matched' else 1),
        ('P1-pre RQ', lambda r: r[rqkey]),
        ('P1-span', lambda r: r.get('span_rq_noise', r['span_pinv_F'])),
        ('Oracle', lambda r: r[mkey]),
    ]
    out = {}
    for name, fn in sels:
        vals = []
        for (s, src), m in by_ss.items():
            ch = min(cand, key=lambda a: fn(m[a]))
            vals.append(m[ch][mkey])
        out[name] = float(np.mean(vals))
    return out

o_sel = eval_sels(p1_o, 'test_err_lin_noisy', 'proxy_rq_noise')
q_sel = eval_sels(p1_q, 'test_err_lin_noisy', 'proxy_rq_noise')
names_s = list(o_sel.keys())
x_s = np.arange(len(names_s))
w_s = 0.36
ax.bar(x_s - w_s/2, [o_sel[n]/o_sel['untouched']*100 for n in names_s], w_s, color='#1f77b4', label='Ouro-1.4B (n=6)')
ax.bar(x_s + w_s/2, [q_sel[n]/q_sel['untouched']*100 for n in names_s], w_s, color='#2ca02c', label='Qwen2.5-1.5B (n=3)')
ax.set_xticks(x_s); ax.set_xticklabels(names_s, rotation=28, ha='right')
ax.set_ylabel('Relative Test Error (% of untouched)')
ax.set_title('B. Prospective Selectors vs Fixed Arms (σ=0.01)')
ax.grid(axis='y', alpha=0.3); ax.legend(loc='upper right')

# Panel C: Linear vs Damped Gauss-Newton (Noiseless vs Noisy) on Ouro-1.4B SciQ + SQuAD
ax = axes[2]
arms_p1 = ['untouched', 'perm_control', 'structured', 'bridge_opt', 'task_only', 'matched']
x_p = np.arange(len(arms_p1))
w_p = 0.2
def src_mean(arm, key):
    return np.mean([r[key]*100 for r in p1_o if r['arm']==arm and r['source'] in ('sciq_qa', 'squad_ce')])
ax.bar(x_p - 1.5*w_p, [src_mean(a, 'test_err_lin') for a in arms_p1], w_p, color='#aec7e8', label='Linear (σ=0)')
ax.bar(x_p - 0.5*w_p, [src_mean(a, 'test_err_gn_warm') for a in arms_p1], w_p, color='#1f77b4', label='Gauss-Newton (σ=0)')
ax.bar(x_p + 0.5*w_p, [src_mean(a, 'test_err_lin_noisy') for a in arms_p1], w_p, color='#ffbb78', label='Linear (σ=0.01)')
ax.bar(x_p + 1.5*w_p, [src_mean(a, 'test_err_gn_noisy') for a in arms_p1], w_p, color='#d62728', label='Gauss-Newton (σ=0.01)')
ax.set_xticks(x_p); ax.set_xticklabels(['untouch', 'perm', 'struct', 'bridge', 'task', 'match'], rotation=20)
ax.set_ylabel('Mean Relative Error on SciQ+SQuAD (%)')
ax.set_title('C. Linear vs Gauss-Newton (σ=0 vs σ=0.01)')
ax.grid(axis='y', alpha=0.3); ax.legend(loc='upper right', fontsize=7.5)

plt.tight_layout()
plt.savefig(FIGS / 'fig2_p1_prospective_and_gn.png', bbox_inches='tight')
plt.close()

# ============================================================
# FIGURE 3: E3-R eta x h Heatmap, AD Decomposition & Peer Recovery
# ============================================================
e3_probe = [json.loads(line) for line in (OUT / 'e3_all.jsonl').read_text().splitlines() if line.strip()]
e3_full = json.loads((OUT / 'e3_full_recovery.json').read_text())

fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

# Panel A: eta x h_factor heatmap (median total_relative across 8 original dev items)
ax = axes[0]
etas = sorted({r['eta'] for r in e3_probe}, reverse=True)
hfacs = sorted({r['h_factor'] for r in e3_probe})
grid_med = np.zeros((len(etas), len(hfacs)))
for i, et in enumerate(etas):
    for j, hf in enumerate(hfacs):
        vals = [r['total_relative'] for r in e3_probe if abs(r['eta']-et)<1e-12 and abs(r['h_factor']-hf)<1e-12]
        grid_med[i, j] = np.median(vals)
im = ax.imshow(grid_med, cmap='YlOrRd', aspect='auto', vmin=0.05, vmax=0.75)
for i in range(len(etas)):
    for j in range(len(hfacs)):
        ax.text(j, i, f'{grid_med[i,j]:.2f}', ha='center', va='center', fontsize=8,
                color='white' if grid_med[i,j] > 0.45 else 'black')
ax.set_xticks(range(len(hfacs))); ax.set_xticklabels([f'{h:g}×' for h in hfacs], rotation=30)
ax.set_yticks(range(len(etas))); ax.set_yticklabels([f'{e:.2e}' for e in etas])
ax.set_xlabel('FD Step Multiplier (h / 0.00012)')
ax.set_ylabel('Training Step Size η')
ax.set_title('A. E3-R Median Relative Error (η × h)')
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

# Panel B: AD vs FD decomposition at eta = 8.75e-5, original h = 0.00012 across all 8 dev items
ax = axes[1]
sub8 = sorted([r for r in e3_probe if abs(r['eta']-8.75e-5)<1e-10 and abs(r['h_factor']-1.0)<1e-10], key=lambda r: r['dev_item'])
x8 = np.arange(1, 9)
w8 = 0.26
ax.bar(x8 - w8, [r['total_relative'] for r in sub8], w8, color='#7f7f7f', label='Total ||y−K_h a||/||y||')
ax.bar(x8,      [r['ad_relative'] for r in sub8], w8, color='#2ca02c', label='Curvature ||y−ηJg||/||y|| (AD)')
ax.bar(x8 + w8, [r['ad_minus_fd_relative'] for r in sub8], w8, color='#d62728', label='FD Bias ||ηJg−K_h a||/||y||')
ax.axhline(0.20, color='black', ls='--', lw=1.2, label='0.20 pass threshold')
ax.set_xticks(x8); ax.set_xlabel('Original SQuAD Dev Item')
ax.set_ylabel('Relative Error')
ax.set_title('B. Error Decomposition (η=8.75e-5, h=1.2e-4)')
ax.grid(axis='y', alpha=0.3); ax.legend(loc='upper left', fontsize=7.5)

# Panel C: Full E3-R Part B Peer Effect Recovery & Counterfactual ΔW Error
ax = axes[2]
pb = e3_full['part_b_recovery']
cats = ['matched\n(AD)', 'matched\n(fd_norm)', 'structured\n(AD)', 'structured\n(fd_norm)']
gam_A = [pb['matched']['conditions']['A']['ad']['gamma_hat'], pb['matched']['conditions']['A']['fd_norm']['gamma_hat'],
         pb['structured']['conditions']['A']['ad']['gamma_hat'], pb['structured']['conditions']['A']['fd_norm']['gamma_hat']]
gam_B = [pb['matched']['conditions']['B']['ad']['gamma_hat'], pb['matched']['conditions']['B']['fd_norm']['gamma_hat'],
         pb['structured']['conditions']['B']['ad']['gamma_hat'], pb['structured']['conditions']['B']['fd_norm']['gamma_hat']]
dw_A = [pb['matched']['conditions']['A']['ad']['cf_dw_rel_mean']*100, pb['matched']['conditions']['A']['fd_norm']['cf_dw_rel_mean']*100,
        pb['structured']['conditions']['A']['ad']['cf_dw_rel_mean']*100, pb['structured']['conditions']['A']['fd_norm']['cf_dw_rel_mean']*100]
xc = np.arange(len(cats))
ax.bar(xc - 0.18, gam_A, 0.34, color='#1f77b4', label='Recovered γ̂ (Cond A, true=+0.60)')
ax.bar(xc + 0.18, gam_B, 0.34, color='#ff7f0e', label='Recovered γ̂ (Cond B, true=0.00)')
ax.axhline(0.60, color='#1f77b4', ls='--', lw=1.2)
ax.axhline(0.00, color='#ff7f0e', ls='--', lw=1.0)
for i, v in enumerate(gam_A):
    ax.text(i - 0.18, v + 0.02, f'{v:.4f}\n(ΔW {dw_A[i]:.2f}%)', ha='center', va='bottom', fontsize=7.5)
for i, v in enumerate(gam_B):
    ax.text(i + 0.18, max(v, 0) + 0.02, f'{v:+.4f}', ha='center', va='bottom', fontsize=7.5)
ax.set_xticks(xc); ax.set_xticklabels(cats)
ax.set_ylim(-0.08, 0.78)
ax.set_ylabel('Recovered Peer-Effect Coefficient γ̂')
ax.set_title('C. E3-R Free-Text Recovery (untouched=UNIDENTIFIABLE)')
ax.grid(axis='y', alpha=0.3); ax.legend(loc='center right', fontsize=7.5)

plt.tight_layout()
plt.savefig(FIGS / 'fig3_e3_heatmap_and_recovery.png', bbox_inches='tight')
plt.close()
print('ALL 3 FIGURES GENERATED ->', sorted(p.name for p in FIGS.iterdir()))
