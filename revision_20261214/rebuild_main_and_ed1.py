"""Regenerate unified Nature Figure 4 (fig04_revised.pdf, 6 panels a-f) and
Extended Data Fig. 1 bottom strip (ed01_prospective_panel.pdf, panels h-i)
using the exact Nature house palette and typography from plot_measurement_results.py.
"""
import csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = Path('out')
PUB = OUT / 'figures_pub'
PUB.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8.4, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.65,
    'legend.frameon': False, 'legend.fontsize': 7.4,
})

def load_csv(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))

# Exact Nature house palette from plot_measurement_results.py
C_BLUE = '#38618c'
C_TEAL = '#007b75'
C_RUST = '#ad5f2c'
C_STEEL = '#236c92'
C_ORANGE = '#b95b27'
C_SAGE = '#368475'
C_GRAY = '#888888'
C_LIGHT_BLUE = '#9ecae1'

# ============================================================
# FIGURE 4 (fig04_revised.pdf): 2x3 Unified Nature Figure
# ============================================================
grid = load_csv('credit_function_grid.csv')
traj = load_csv('online_rl_source_data.csv')
conf = json.loads((OUT / 'e1b_confirm_b1_4.json').read_text())['records'] + \
       json.loads((OUT / 'e1b_confirm_b5_8.json').read_text())['records']
e3 = json.loads((OUT / 'e3_full_recovery.json').read_text())['part_b_recovery']

fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.2))
fig.subplots_adjust(left=0.065, right=0.985, top=0.93, bottom=0.10, wspace=0.34, hspace=0.44)

# Panel a & b: Historical first-stream 16-step trajectories (diagnostic odds & active weights)
taskcolors = [C_STEEL, C_ORANGE, C_SAGE]
for ax, title, ylabel, key in [
    (axes[0, 0], 'a   Diagnostic odds (first stream)', 'RMS log-odds shift (nat)', 'diagnostic_rms'),
    (axes[0, 1], 'b   Active weights (79.7M params)', 'Weight displacement (L2)', 'weight_displacement_l2'),
]:
    for task, color in zip(['Product', 'Difference', 'Complement'], taskcolors):
        series = sorted((r for r in traj if r['preparation']=='structured' and r['task']==task and r['comparison']=='recovered'), key=lambda r: int(r['step']))
        for typ in ['true', 'tested']:
            y = [0.0] + [float(r[typ + '_' + key]) for r in series]
            ax.plot(range(17), y, color=color, lw=1.4, ls='-' if typ=='true' else ':',
                    marker=None if typ=='true' else 'o', ms=2.8, mfc='white', mew=0.75)
    ax.set_title(title, loc='left', fontsize=9.0, weight='bold', pad=6)
    ax.set_xlabel('Training update')
    ax.set_ylabel(ylabel)
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.ticklabel_format(axis='y', style='plain', useOffset=False)
    ax.grid(axis='y', alpha=0.22, lw=0.5)

handles_ab = [Line2D([], [], color=c, lw=1.8, label=t) for c, t in zip(taskcolors, ['Product', 'Difference', 'Complement'])]
handles_ab += [Line2D([], [], color='black', lw=1.3, label='Sealed'),
               Line2D([], [], color='black', lw=1.3, ls=':', marker='o', mfc='white', ms=3, label='Recovered')]
axes[0, 0].legend(handles=handles_ab, loc='upper left', ncol=2, fontsize=6.7, columnspacing=0.8, handlelength=1.4)

# Panel c: Inferred gradient-weighting function at y=0
ax = axes[0, 2]
for arm, color, label in zip(['untouched', 'task_only', 'structured'], [C_GRAY, C_BLUE, C_TEAL], ['Unprepared', 'Task-only', 'Structured']):
    line = sorted([r for r in grid if r['arm']==arm and abs(float(r['task_context']))<1e-12], key=lambda r: float(r['answer_quality']))
    xx = [float(r['answer_quality']) for r in line]
    ax.plot(xx, [float(r['recovered_credit']) for r in line], color=color, lw=1.5, label=label)
ax.plot(xx, [float(r['sealed_credit']) for r in line], 'k--', lw=1.2, label='Sealed rule')
ax.set_title('c   Inferred credit slice (y = 0)', loc='left', fontsize=9.0, weight='bold', pad=6)
ax.set_xlabel('Answer quality (x)')
ax.set_ylabel('Assigned credit')
ax.set_xticks([-1, 0, 1])
ax.grid(axis='y', alpha=0.22, lw=0.5)
ax.legend(loc='upper left', fontsize=7.0, handlelength=1.4)

# Panel d: 8-block independent confirmation (24 disjoint streams) — Linear vs Nonlinear (autonomous & fixed-answer)
ax = axes[1, 0]
arms_c = ['matched', 'task_only', 'structured', 'bridge_opt']
arm_lbl = ['Matched', 'Task-only', 'Structured', 'Diverse\nbridge']
def c_mean(arm, est, field):
    return float(np.mean([r[field]*100 for r in conf if r['arm']==arm and r['estimator']==est]))
x_c = np.arange(len(arms_c)); bw = 0.25
v_lin = [c_mean(a, 'orig_linear', 'pooled_r3') for a in arms_c]
v_nl  = [c_mean(a, 'ad_chord_gn', 'pooled_r3') for a in arms_c]
v_fix = [c_mean(a, 'ad_chord_gn', 'pooled_r2') for a in arms_c]
ax.bar(x_c - bw, v_lin, bw, color=C_LIGHT_BLUE, edgecolor='none', label='Linear (autonomous)')
ax.bar(x_c,      v_nl,  bw, color=C_BLUE,       edgecolor='none', label='Iterative NL (autonomous)')
ax.bar(x_c + bw, v_fix, bw, color=C_TEAL,       edgecolor='none', label='Iterative NL (fixed ans.)')
for i in range(len(arms_c)):
    ax.text(x_c[i], v_nl[i] + 0.6, f'{v_nl[i]+1e-6:.1f}', ha='center', va='bottom', fontsize=6.6, color=C_BLUE, weight='bold')
    ax.text(x_c[i] + bw, v_fix[i] + 0.6, f'{v_fix[i]:.1f}', ha='center', va='bottom', fontsize=6.5, color=C_TEAL)
ax.set_xticks(x_c); ax.set_xticklabels(arm_lbl)
ax.set_ylim(0, 35)
ax.set_ylabel('Step-16 pooled error (%)')
ax.set_title('d   8-block confirmation (24 streams)', loc='left', fontsize=9.0, weight='bold', pad=6)
ax.grid(axis='y', alpha=0.22, lw=0.5)
ax.legend(loc='upper right', fontsize=6.6)

# Panel e: Free-text group-relative peer-effect recovery (gamma=0.60 & gamma=0.00 control)
ax = axes[1, 1]
cats = ['Matched\n(AD)', 'Matched\n(norm-FD)', 'Structured\n(AD)', 'Structured\n(norm-FD)']
gA = [e3['matched']['conditions']['A']['ad']['gamma_hat'], e3['matched']['conditions']['A']['fd_norm']['gamma_hat'],
      e3['structured']['conditions']['A']['ad']['gamma_hat'], e3['structured']['conditions']['A']['fd_norm']['gamma_hat']]
gB = [e3['matched']['conditions']['B']['ad']['gamma_hat'], e3['matched']['conditions']['B']['fd_norm']['gamma_hat'],
      e3['structured']['conditions']['B']['ad']['gamma_hat'], e3['structured']['conditions']['B']['fd_norm']['gamma_hat']]
xe = np.arange(len(cats))
ax.bar(xe - 0.17, gA, 0.32, color=C_TEAL, label='Peer rule (true γ = 0.60)')
ax.bar(xe + 0.17, gB, 0.32, color=C_RUST, label='Zero-effect control (γ = 0)')
ax.axhline(0.60, color=C_TEAL, ls='--', lw=1.0, alpha=0.8)
ax.axhline(0.00, color='black', lw=0.6)
for i, v in enumerate(gA):
    ax.text(xe[i] - 0.17, v + 0.018, f'{v:.4f}', ha='center', va='bottom', fontsize=6.6, color=C_TEAL, weight='bold')
for i, v in enumerate(gB):
    ax.text(xe[i] + 0.17, 0.025, f'{v:+.4f}', ha='center', va='bottom', fontsize=6.4, color=C_RUST)
ax.text(0.02, 0.77, 'Unprepared: unidentifiable (rank 6/7)', transform=ax.transAxes, fontsize=6.8, color='#555555', style='italic')
ax.set_xticks(xe); ax.set_xticklabels(cats, fontsize=7.6)
ax.set_ylim(-0.06, 0.92)
ax.set_ylabel('Recovered peer coefficient γ̂')
ax.set_title('e   Free-text peer-credit recovery', loc='left', fontsize=9.0, weight='bold', pad=6)
ax.grid(axis='y', alpha=0.22, lw=0.5)
ax.legend(loc='upper left', ncol=1, fontsize=6.6)

# Panel f: Free-text 24-question counterfactual ΔW error & 7-dim credit coefficient error
ax = axes[1, 2]
dw_err = [e3['matched']['conditions']['A']['ad']['cf_dw_rel_mean']*100,
          e3['matched']['conditions']['A']['fd_norm']['cf_dw_rel_mean']*100,
          e3['structured']['conditions']['A']['ad']['cf_dw_rel_mean']*100,
          e3['structured']['conditions']['A']['fd_norm']['cf_dw_rel_mean']*100]
cf_err = [e3['matched']['conditions']['A']['ad']['coef_rel_err']*100,
          e3['matched']['conditions']['A']['fd_norm']['coef_rel_err']*100,
          e3['structured']['conditions']['A']['ad']['coef_rel_err']*100,
          e3['structured']['conditions']['A']['fd_norm']['coef_rel_err']*100]
xf = np.arange(len(cats))
ax.bar(xf - 0.17, dw_err, 0.32, color=C_BLUE, label='Counterfactual ΔW error (24 items)')
ax.bar(xf + 0.17, cf_err, 0.32, color=C_ORANGE, label='7-term credit coeff. error')
for i in range(len(cats)):
    ax.text(xf[i] - 0.17, dw_err[i] + 0.05, f'{dw_err[i]:.2f}%', ha='center', va='bottom', fontsize=6.6, color=C_BLUE, weight='bold')
    ax.text(xf[i] + 0.17, cf_err[i] + 0.05, f'{cf_err[i]:.2f}%', ha='center', va='bottom', fontsize=6.5, color=C_ORANGE)
ax.set_xticks(xf); ax.set_xticklabels(cats, fontsize=7.6)
ax.set_ylim(0, 2.95)
ax.set_ylabel('Relative error (%)')
ax.set_title('f   Free-text counterfactual updates', loc='left', fontsize=9.0, weight='bold', pad=6)
ax.grid(axis='y', alpha=0.22, lw=0.5)
ax.legend(loc='upper right', fontsize=6.7)

fig.savefig(PUB / 'fig04_revised.pdf', bbox_inches='tight')
fig.savefig(PUB / 'fig04_revised_preview.png', dpi=180, bbox_inches='tight')
plt.close(fig)

# ============================================================
# EXTENDED DATA FIG 1 BOTTOM STRIP (ed01_prospective_panel.pdf): Panels h & i
# ============================================================
p1_o = json.loads((OUT / 'p1_seeds_1_3.json').read_text())['records'] + \
       json.loads((OUT / 'p1_seeds_4_6.json').read_text())['records']
p1_q = json.loads((OUT / 'p1_qwen_crossarch.json').read_text())['records']

fig, (axh, axi) = plt.subplots(1, 2, figsize=(9.6, 2.75))
fig.subplots_adjust(left=0.07, right=0.985, top=0.86, bottom=0.24, wspace=0.28)

def eval_sels(recs, mkey, rqkey):
    by_ss = defaultdict(dict)
    for r in recs: by_ss[(r['seed'], r['source'])][r['arm']] = r
    cand = ['untouched', 'matched', 'task_only', 'structured', 'bridge_opt']
    sels = [
        ('Unprep.', lambda r: 0 if r['arm']=='untouched' else 1),
        ('Struct.', lambda r: 0 if r['arm']=='structured' else 1),
        ('Task-only', lambda r: 0 if r['arm']=='task_only' else 1),
        ('Matched', lambda r: 0 if r['arm']=='matched' else 1),
        ('Proxy risk', lambda r: r[rqkey]),
        ('Span risk', lambda r: r.get('span_rq_noise', r['span_pinv_F'])),
        ('Oracle', lambda r: r[mkey]),
    ]
    return {name: float(np.mean([m[min(cand, key=lambda a: fn(m[a]))][mkey] for m in by_ss.values()])) for name, fn in sels}

o_sel = eval_sels(p1_o, 'test_err_lin_noisy', 'proxy_rq_noise')
q_sel = eval_sels(p1_q, 'test_err_lin_noisy', 'proxy_rq_noise')
snames = list(o_sel.keys()); xs = np.arange(len(snames)); ws = 0.36
axh.bar(xs - ws/2, [o_sel[n]/o_sel['Unprep.']*100 for n in snames], ws, color=C_BLUE, label='Ouro-1.4B (6 seeds, 4 sources)')
axh.bar(xs + ws/2, [q_sel[n]/q_sel['Unprep.']*100 for n in snames], ws, color=C_TEAL, label='Qwen2.5-1.5B-Instruct (3 seeds, 4 sources)')
axh.set_xticks(xs); axh.set_xticklabels(snames, rotation=22, ha='right', fontsize=7.6)
axh.set_ylim(0, 122)
axh.set_ylabel('Noisy test error (% of unprep.)')
axh.set_title('h   Prospective preparation selection (σ = 0.01)', loc='left', fontsize=8.8, weight='bold', pad=5)
axh.grid(axis='y', alpha=0.22, lw=0.5)
axh.legend(loc='upper right', fontsize=6.8)

arms_p = ['untouched', 'perm_control', 'structured', 'bridge_opt', 'task_only', 'matched']
xp = np.arange(len(arms_p)); wp = 0.2
def sm(arm, key):
    return float(np.mean([r[key]*100 for r in p1_o if r['arm']==arm and r['source'] in ('sciq_qa', 'squad_ce')]))
axi.bar(xp - 1.5*wp, [sm(a, 'test_err_lin') for a in arms_p], wp, color=C_LIGHT_BLUE, label='Linear (σ = 0)')
axi.bar(xp - 0.5*wp, [sm(a, 'test_err_gn_warm') for a in arms_p], wp, color=C_BLUE, label='Gauss–Newton (σ = 0)')
axi.bar(xp + 0.5*wp, [sm(a, 'test_err_lin_noisy') for a in arms_p], wp, color='#fdae6b', label='Linear (σ = 0.01)')
axi.bar(xp + 1.5*wp, [sm(a, 'test_err_gn_noisy') for a in arms_p], wp, color=C_RUST, label='Gauss–Newton (σ = 0.01)')
axi.set_xticks(xp); axi.set_xticklabels(['Unprep.', 'Permuted', 'Struct.', 'Diverse', 'Task-only', 'Matched'], rotation=20, ha='right', fontsize=7.6)
axi.set_ylim(0, 195)
axi.set_ylabel('Mean error on SciQ & SQuAD (%)')
axi.set_title('i   Linear vs damped Gauss–Newton on Ouro-1.4B', loc='left', fontsize=8.8, weight='bold', pad=5)
axi.grid(axis='y', alpha=0.22, lw=0.5)
axi.legend(loc='upper right', fontsize=6.6, ncol=2)

fig.savefig(PUB / 'ed01_prospective_panel.pdf', bbox_inches='tight')
fig.savefig(PUB / 'ed01_prospective_panel_preview.png', dpi=180, bbox_inches='tight')
plt.close(fig)
print('UPDATED FIG 4 AND ED1 PANEL READY!')
