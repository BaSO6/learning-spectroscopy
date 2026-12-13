"""Generate 3 publication-ready vector PDF supplementary figures with clean professional terminology
(zero internal labels like E1-B, E3, P1, R0-R3)."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path('out')
FIGS = OUT / 'figures_pub'
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.size': 9.5, 'axes.titlesize': 10.5, 'axes.labelsize': 9.5,
    'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})

# ============================================================
# SUPP FIG 61: Multi-step Replay, Interventions & 8-Block Confirmation
# ============================================================
diag = json.loads((OUT / 'e1b_diag_complement.json').read_text())
dev6 = json.loads((OUT / 'e1b_improved_dev6.json').read_text())
conf1 = json.loads((OUT / 'e1b_confirm_b1_4.json').read_text())
conf2 = json.loads((OUT / 'e1b_confirm_b5_8.json').read_text())
conf_recs = conf1['records'] + conf2['records']

fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.4))

ax = axes[0]
orig_layers = diag['wording_results']['orig']['layers']
keys = ['2026121201_matched', '2026121201_structured', '2026121202_matched', '2026121202_structured']
labels_k = ['Pair 1 matched', 'Pair 1 structured', 'Pair 2 matched', 'Pair 2 structured']
colors_k = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd']
x_layers = np.arange(4)
for k, lbl, col in zip(keys, labels_k, colors_k):
    c = orig_layers[k]['est_b_est_lam']
    vals = [c['R0'][-1]['dv_rel']*100, c['R1'][-1]['cum_rel']*100, c['R2'][-1]['cum_rel']*100, c['R3'][-1]['cum_rel']*100]
    ax.plot(x_layers, vals, marker='o', lw=1.9, color=col, label=lbl)
c_tb = orig_layers['2026121201_structured']['true_b_est_lam']
vals_tb = [c_tb['R0'][-1]['dv_rel']*100, c_tb['R1'][-1]['cum_rel']*100, c_tb['R2'][-1]['cum_rel']*100, c_tb['R3'][-1]['cum_rel']*100]
ax.plot(x_layers, vals_tb, marker='s', ls='--', lw=1.8, color='black', label='Pair 1 struct (true b, est λ)')
ax.set_xticks(x_layers); ax.set_xticklabels(['1-step\nsame state', 'Fixed\ngradients', 'Fixed answers,\nlive gradients', 'Autonomous\nsampling'])
ax.set_ylabel('Step-16 relative L2 error (%)')
ax.set_title('a, Complement trajectory error decomposition')
ax.grid(alpha=0.25); ax.legend(loc='upper left', frameon=True)

ax = axes[1]
ints = diag['wording_results']['orig']['interventions']
exp_layers = diag['wording_results']['explicit']['layers']
bar_groups = ['Autonomous\nbaseline', 'Step 9\nfix credit', 'Step 9\nfix λ', 'Step 9\nfix 1st digit', 'Explicit\nprompt']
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
ax.set_ylabel('Step-16 autonomous error (%)')
ax.set_title('b, Single-step interventions and prompt control')
ax.grid(axis='y', alpha=0.25)

ax = axes[2]
arms_e1b = ['matched', 'task_only', 'structured', 'bridge_opt']
arm_disp = ['Matched', 'Task-only', 'Structured', 'Diverse\nbridge']
def mean_m(recs, arm, est, field):
    return np.mean([r[field]*100 for r in recs if r['arm']==arm and r['estimator']==est])
x_a = np.arange(len(arms_e1b))
w2 = 0.24
ax.bar(x_a - w2, [mean_m(conf_recs, a, 'orig_linear', 'pooled_r3') for a in arms_e1b], w2, color='#aec7e8', label='Linear estimator (autonomous)')
ax.bar(x_a,      [mean_m(conf_recs, a, 'ad_chord_gn', 'pooled_r3') for a in arms_e1b], w2, color='#1f77b4', label='Nonlinear iterative (autonomous)')
ax.bar(x_a + w2, [mean_m(conf_recs, a, 'ad_chord_gn', 'pooled_r2') for a in arms_e1b], w2, color='#2ca02c', label='Nonlinear iterative (fixed answers)')
ax.set_xticks(x_a); ax.set_xticklabels(arm_disp)
ax.set_ylabel('Step-16 pooled displacement error (%)')
ax.set_title('c, 8-block independent confirmation (24 streams)')
ax.grid(axis='y', alpha=0.25); ax.legend(loc='upper right', fontsize=7.5)

plt.tight_layout()
plt.savefig(FIGS / 'supp_fig61_e1b_dynamics.pdf', bbox_inches='tight')
plt.close()

# ============================================================
# SUPP FIG 62: Prospective Selection & Nonlinear Gauss-Newton
# ============================================================
p1_o = json.loads((OUT / 'p1_seeds_1_3.json').read_text())['records'] + json.loads((OUT / 'p1_seeds_4_6.json').read_text())['records']
p1_q = json.loads((OUT / 'p1_qwen_crossarch.json').read_text())['records']

fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.4))

ax = axes[0]
src_colors = {'arith_add_sub': '#1f77b4', 'arith_mul_comp': '#ff7f0e', 'sciq_qa': '#2ca02c', 'squad_ce': '#d62728'}
src_labels = {'arith_add_sub': 'Add/Sub', 'arith_mul_comp': 'Mul/Comp', 'sciq_qa': 'SciQ', 'squad_ce': 'SQuAD'}
for src, col in src_colors.items():
    xs = [r['proxy_pinv_F'] for r in p1_o if r['source']==src]
    ys = [r['test_err_lin_noisy'] for r in p1_o if r['source']==src]
    ax.scatter(xs, ys, color=col, alpha=0.65, s=24, label=src_labels[src])
ax.set_xlabel('Pre-test proxy amplification ||A+||_F')
ax.set_ylabel('Held-out noisy test error (σ = 0.01)')
ax.set_title('a, Ouro-1.4B: pre-test amplification vs test error')
ax.grid(alpha=0.25); ax.legend(loc='upper left', frameon=True)

ax = axes[1]
def eval_sels(recs, mkey, rqkey):
    by_ss = defaultdict(dict)
    for r in recs: by_ss[(r['seed'], r['source'])][r['arm']] = r
    cand = ['untouched', 'matched', 'task_only', 'structured', 'bridge_opt']
    sels = [
        ('Unprepared', lambda r: 0 if r['arm']=='untouched' else 1),
        ('Structured', lambda r: 0 if r['arm']=='structured' else 1),
        ('Task-only', lambda r: 0 if r['arm']=='task_only' else 1),
        ('Matched', lambda r: 0 if r['arm']=='matched' else 1),
        ('Proxy risk', lambda r: r[rqkey]),
        ('Span risk', lambda r: r.get('span_rq_noise', r['span_pinv_F'])),
        ('Oracle', lambda r: r[mkey]),
    ]
    out = {}
    for name, fn in sels:
        vals = [m[min(cand, key=lambda a: fn(m[a]))][mkey] for m in by_ss.values()]
        out[name] = float(np.mean(vals))
    return out

o_sel = eval_sels(p1_o, 'test_err_lin_noisy', 'proxy_rq_noise')
q_sel = eval_sels(p1_q, 'test_err_lin_noisy', 'proxy_rq_noise')
names_s = list(o_sel.keys())
x_s = np.arange(len(names_s)); w_s = 0.36
ax.bar(x_s - w_s/2, [o_sel[n]/o_sel['Unprepared']*100 for n in names_s], w_s, color='#1f77b4', label='Ouro-1.4B (6 seeds)')
ax.bar(x_s + w_s/2, [q_sel[n]/q_sel['Unprepared']*100 for n in names_s], w_s, color='#2ca02c', label='Qwen2.5-1.5B (3 seeds)')
ax.set_xticks(x_s); ax.set_xticklabels(names_s, rotation=28, ha='right')
ax.set_ylabel('Relative test error (% of unprepared)')
ax.set_title('b, Prospective selection vs fixed preparations')
ax.grid(axis='y', alpha=0.25); ax.legend(loc='upper right')

ax = axes[2]
arms_p1 = ['untouched', 'perm_control', 'structured', 'bridge_opt', 'task_only', 'matched']
x_p = np.arange(len(arms_p1)); w_p = 0.2
def src_mean(arm, key):
    return np.mean([r[key]*100 for r in p1_o if r['arm']==arm and r['source'] in ('sciq_qa', 'squad_ce')])
ax.bar(x_p - 1.5*w_p, [src_mean(a, 'test_err_lin') for a in arms_p1], w_p, color='#aec7e8', label='Linear (σ=0)')
ax.bar(x_p - 0.5*w_p, [src_mean(a, 'test_err_gn_warm') for a in arms_p1], w_p, color='#1f77b4', label='Gauss–Newton (σ=0)')
ax.bar(x_p + 0.5*w_p, [src_mean(a, 'test_err_lin_noisy') for a in arms_p1], w_p, color='#ffbb78', label='Linear (σ=0.01)')
ax.bar(x_p + 1.5*w_p, [src_mean(a, 'test_err_gn_noisy') for a in arms_p1], w_p, color='#d62728', label='Gauss–Newton (σ=0.01)')
ax.set_xticks(x_p); ax.set_xticklabels(['Unprep.', 'Permuted', 'Struct.', 'Diverse', 'Task-only', 'Matched'], rotation=22)
ax.set_ylabel('Mean error on SciQ & SQuAD (%)')
ax.set_title('c, Linear vs damped Gauss–Newton inversion')
ax.grid(axis='y', alpha=0.25); ax.legend(loc='upper right', fontsize=7.5)

plt.tight_layout()
plt.savefig(FIGS / 'supp_fig62_p1_prospective_gn.pdf', bbox_inches='tight')
plt.close()

# ============================================================
# SUPP FIG 63: Free-Text Calibration Decomposition & Peer-Effect Recovery
# ============================================================
e3_probe = [json.loads(line) for line in (OUT / 'e3_all.jsonl').read_text().splitlines() if line.strip()]
e3_full = json.loads((OUT / 'e3_full_recovery.json').read_text())

fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.4))

ax = axes[0]
etas = sorted({r['eta'] for r in e3_probe}, reverse=True)
hfacs = sorted({r['h_factor'] for r in e3_probe})
grid_med = np.zeros((len(etas), len(hfacs)))
for i, et in enumerate(etas):
    for j, hf in enumerate(hfacs):
        grid_med[i, j] = np.median([r['total_relative'] for r in e3_probe if abs(r['eta']-et)<1e-12 and abs(r['h_factor']-hf)<1e-12])
im = ax.imshow(grid_med, cmap='YlOrRd', aspect='auto', vmin=0.05, vmax=0.75)
for i in range(len(etas)):
    for j in range(len(hfacs)):
        ax.text(j, i, f'{grid_med[i,j]:.2f}', ha='center', va='center', fontsize=8,
                color='white' if grid_med[i,j] > 0.45 else 'black')
ax.set_xticks(range(len(hfacs))); ax.set_xticklabels([f'{h:g}×' for h in hfacs], rotation=30)
ax.set_yticks(range(len(etas))); ax.set_yticklabels([f'{e:.2e}' for e in etas])
ax.set_xlabel('Finite-difference step multiplier (h / 1.2e-4)')
ax.set_ylabel('Training learning rate η')
ax.set_title('a, Free-text median relative error (η × h)')
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

ax = axes[1]
sub8 = sorted([r for r in e3_probe if abs(r['eta']-8.75e-5)<1e-10 and abs(r['h_factor']-1.0)<1e-10], key=lambda r: r['dev_item'])
x8 = np.arange(1, 9); w8 = 0.26
ax.bar(x8 - w8, [r['total_relative'] for r in sub8], w8, color='#7f7f7f', label='Total ||y − K_h a|| / ||y||')
ax.bar(x8,      [r['ad_relative'] for r in sub8], w8, color='#2ca02c', label='Curvature ||y − ηJg|| / ||y||')
ax.bar(x8 + w8, [r['ad_minus_fd_relative'] for r in sub8], w8, color='#d62728', label='FD bias ||ηJg − K_h a|| / ||y||')
ax.axhline(0.20, color='black', ls='--', lw=1.1, label='0.20 stability threshold')
ax.set_xticks(x8); ax.set_xlabel('SQuAD development question')
ax.set_ylabel('Relative error')
ax.set_title('b, Curvature vs finite-difference bias (η=8.75e-5)')
ax.grid(axis='y', alpha=0.25); ax.legend(loc='upper left', fontsize=7.5)

ax = axes[2]
pb = e3_full['part_b_recovery']
cats = ['Matched\n(AD)', 'Matched\n(norm-FD)', 'Structured\n(AD)', 'Structured\n(norm-FD)']
gam_A = [pb['matched']['conditions']['A']['ad']['gamma_hat'], pb['matched']['conditions']['A']['fd_norm']['gamma_hat'],
         pb['structured']['conditions']['A']['ad']['gamma_hat'], pb['structured']['conditions']['A']['fd_norm']['gamma_hat']]
gam_B = [pb['matched']['conditions']['B']['ad']['gamma_hat'], pb['matched']['conditions']['B']['fd_norm']['gamma_hat'],
         pb['structured']['conditions']['B']['ad']['gamma_hat'], pb['structured']['conditions']['B']['fd_norm']['gamma_hat']]
dw_A = [pb['matched']['conditions']['A']['ad']['cf_dw_rel_mean']*100, pb['matched']['conditions']['A']['fd_norm']['cf_dw_rel_mean']*100,
        pb['structured']['conditions']['A']['ad']['cf_dw_rel_mean']*100, pb['structured']['conditions']['A']['fd_norm']['cf_dw_rel_mean']*100]
xc = np.arange(len(cats))
ax.bar(xc - 0.18, gam_A, 0.34, color='#1f77b4', label='Peer effect γ̂ (true = +0.60)')
ax.bar(xc + 0.18, gam_B, 0.34, color='#ff7f0e', label='Zero-effect control γ̂ (true = 0)')
ax.axhline(0.60, color='#1f77b4', ls='--', lw=1.1)
ax.axhline(0.00, color='#ff7f0e', ls='--', lw=0.9)
for i, v in enumerate(gam_A):
    ax.text(i - 0.18, v + 0.018, f'{v:.4f}\n(ΔW {dw_A[i]:.2f}%)', ha='center', va='bottom', fontsize=7.2)
for i, v in enumerate(gam_B):
    ax.text(i + 0.18, max(v, 0) + 0.018, f'{v:+.4f}', ha='center', va='bottom', fontsize=7.2)
ax.set_xticks(xc); ax.set_xticklabels(cats)
ax.set_ylim(-0.08, 0.78)
ax.set_ylabel('Recovered peer-weighting coefficient γ̂')
ax.set_title('c, Free-text recovery & 24-item counterfactuals')
ax.grid(axis='y', alpha=0.25); ax.legend(loc='center right', fontsize=7.5)

plt.tight_layout()
plt.savefig(FIGS / 'supp_fig63_e3_freetext_recovery.pdf', bbox_inches='tight')
plt.close()
print('PUB PDF FIGURES READY ->', sorted(p.name for p in FIGS.iterdir()))
