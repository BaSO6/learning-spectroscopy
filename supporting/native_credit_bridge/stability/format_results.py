import json
from pathlib import Path
p=Path(__file__).resolve().parent
r=json.loads((p/'summary.json').read_text());checks=json.loads((p/'checks.json').read_text())
lines=['# 最后一个冻结队列的原生生成结果','','各列为全词表正确生成百分比。每行先在裁判方向内配对，再按八个初始化平均。共 7 个组、每组 192 次固定信用的一步更新，同一模型在 0 和 64 步重复测量。','','| 组别 | 后续步数 | 一阶 | 二阶 | 三阶 | yz−xyz | 三项未知组合 | 后续算术 |','|---|---:|---:|---:|---:|---:|---:|---:|']
for t in ['0','64']:
 for a in ['A','B','C_old','C','D','E','EP']:
  rec=r[a][t];vals=[*rec['mean_native'].values(),rec['continuation_task_acc']]
  lines.append('| '+' | '.join([a,t,*[f'{100*x:.1f}' for x in vals]])+' |')
lines+=['','E 在 64 步后相对所有候选控制的最弱对比为 '+str(checks['E']['64']['worst_including_prior_C'])+'，迟延选样 EP 为 '+str(checks['EP']['64']['worst_including_prior_C'])+'。','', '原任务能力以及首个种子、首个审计问题、+++ 条件的正反三阶裁判实际生成词元见 checks.json。原生 HIGH 的词元 ID 是 66，LOW 是 67。每种子完整 8×7 有限更新矩阵见 signed_modes.json，原始生成词元、logits 与后续任务记录见 confirmation.json。']
(p/'RESULTS.md').write_text('\n'.join(lines)+'\n')
