"""Render a concise research note from the verified result files."""
from pathlib import Path
import json
from evaluate import summarise

def main():
    summarise()
    root=Path(__file__).resolve().parent
    s=json.loads((root/'results/summary.json').read_text())
    f=[]
    def add(t=''):f.append(t)
    add('# 华为云 Ouro-1.4B 学习动力学可识别性实验')
    add()
    add('本轮在同一个开源检查点上执行四组实验。主要结果见下表，所有候选规则、准备组和对照均计入。测试中的独立性来自新的控制条件和诊断提示，模型级样本数为一。')
    add()
    add('最清楚的两点是，输出轨迹可以精确约束有效动力学，且允许多种内部训练配置。在同更新对照中，准备和探针选择均能改变恢复误差。非多项式自主训练在三个准备组均可复现，本例中未准备组的误差最低。')
    add()
    add('## 行为相同的起点与优化器等价')
    add()
    add('在层 20–23 同时作 $V\'=cV$、$O\'=O/c$，只更新 $Q,O$ 与 MLP 下投影。每条分支用各自当前权重重算梯度，八步使用相同训练批次。第四深度在四个独立验证提示上读取全词表 logits。下表的“普通分支”取第八步，“等价分支”取第 0–8 步最大绝对差。')
    add()
    add('| 优化器 | c | 初始最大差 | 对普通分支 | 对等价分支 | 原校准信用 MAE | 重校准 MAE | 原校准告警 / 6 |')
    add('|---|---:|---:|---:|---:|---:|---:|---:|')
    for k,rows in s['gauge'].items():
        for c in ('.5','1','2','4'):
            r=rows[str(float(c))]
            fields=[r[n] for n in ('initial_max_logit_difference','ordinary_final_max_logit_difference','equivalent_max_logit_difference','old_credit_mae','recalibrated_credit_mae')]
            add('| '+k+' | '+c+' | '+' | '.join(f'{v:.6g}' for v in fields)+' | '+str(r['alarm_count'])+' |')
    add()
    add('SGD 中 $g_{O\'}=cg_O$，把 $O\'$ 的一步映射回原坐标须再乘 $c$，故原坐标学习率为 $c^2\eta$。AdamW 从零矩开始，相应的一、二阶矩为 $cm$ 和 $c^2v$（$c>0$）。因此原坐标中 $O$ 组须取 $\eta_{O}=c\eta,\ \epsilon_{O}=\epsilon/c,\ d_{O}=d/c$，其中 $d$ 为解耦衰减系数，其他组和矩衰减率相同。由每步的等式归纳可得相同的功能轨迹。实验使用非零 AdamW 衰减、无裁剪和二的幂次缩放，精确的数值零适用于此次 FP32 测量。一般 Transformer 的前向参数对称性见 [Wang & Wang](https://proceedings.mlr.press/v282/wang26a.html)。')
    add()
    add('信用识别固定一条回答的权重，估计第二条回答的有符号系数。十三个公开信用值形成分段线性响应曲线，七个另外的信用值在原校准下确定最大相对残差阈值。六个新信用值独立评分。重新校准使用同一批公开信用值在新模型上的响应。输出残差在本实验中能提示校准失效。触发原因的判断还需要其他观测。36 个发生变换的测试条件均告警。重校准后仍有一个 SGD 条件超过原阈值。')
    add()
    add('只用前两步的校准探针从四个公开的有效优化器中选择分支，再预测未见提示第 2 至第 8 步的全词表变化。两种优化器和四种尺度的相对误差均为零。该检验验证一个已覆盖真值的有限候选族。')
    add()
    add('## 准备是否改善自主训练预测')
    add()
    add('复用原非多项式信用函数和真实动量 0.62。两个准备组各做 16 次 AdamW 更新，每一步具有相同的填充形状、循环深度和损失权重。纯任务组把关系与中性问题替换为对应的算术正确性问题。24 个单步情节用于拟合信用函数，另一个 8 步支持序列用于选择动量。三条 16 步测试轨迹共享控制序列，每个模型从自己的准备后权重开始。输出得分以各自测试起点为参照，同一组内汇总三条轨迹、六个未见探针和四个深度。参数误差按轨迹计算后取均值。')
    add()
    add('| 准备 | 恢复动量 | 非线性预测 R² | 完整活动参数相对误差 | 相同动量线性模型 R² | 无历史 R² |')
    add('|---|---:|---:|---:|---:|---:|')
    for arm,r in s['rollout'].items():
        add(f"| {arm} | {r['lambda_hat']:.2f} | {r['gp']['own_start_r2']:.6f} | {r['gp']['mean_full_rel']:.3%} | {r['lin']['own_start_r2']:.6f} | {r['no_hist']['own_start_r2']:.6f} |")
    add()
    g=s['rollout']['structured']
    add(f"按历史脚本使用的起点计算，结构化组复测 R² 为 {g['gp']['archival_r2']:.6f}，活动参数误差为 {g['gp']['mean_full_rel']:.3%}。原始文件分别为 0.996034 和 6.045%，两次在支持序列上都选到动量 0.52，真值为 0.62。跨三组的比较说明，高功能预测分数可以与动量估计偏差并存。")
    add()
    add('数据文件也保留相对于未扰动准备模型的旧口径，以及每条测试轨迹的预测、真值和误差。不同准备模型的真实梯度可随状态改变，因此本表比较端到端预测表现。下一个实验直接固定目标更新。')
    add()
    add('## 等预算探针与同一组参数位移')
    add()
    add('从未经准备模型的四条训练回答生成梯度正交基，三种接收模型使用完全相同的参数位移。每次测量为六个提示、八个深度、48 个标量。人工组固定提问信用，随机组在 24 个候选提示中用固定种子抽取，学习型组在 256 个候选子集上比较 24 个校准位移的反演误差。独立测试使用 48 个新的位移。学习型选择有额外的离线候选评估成本。')
    add()
    add('| 准备 | 固定随机探针 R² | 人工探针 R² | 学习型探针 R² |')
    add('|---|---:|---:|---:|')
    for arm,r in s['probes'].items():
        add(f"| {arm} | {r['random']:.6f} | {r['manual']:.6f} | {r['learned']:.6f} |")
    add()
    for comparator in ('untouched','task_only'):
        effect=s['probe_comparisons'][f'structured.learned_over_{comparator}.learned']
        lo,hi=effect['conditional_bootstrap_95']
        red=effect['relative_sse_reduction']
        change=(f'降低 {red:.1%}' if red>=0 else f'增加 {-red:.1%}')
        add(f"使用学习型探针，结构化组相对 {comparator} 的反演平方误差{change}，48 个配对位移中 {effect['paired_wins']} 个误差更低。以位移为重抽样单位，误差降幅的条件性 95% 区间为 [{lo:.1%}, {hi:.1%}]。")
        add()
    add('这里学习的是提示子集选择。已校准更新限制在四维空间内，未测试开放式生成探针，也未做跨参数化的联合探针优化。')
    add()
    add('## 能否盲辨序列平均与 token 平均')
    add()
    add('程序 A 在每种长度条件下随机排列全部 16 个训练器（SGD 或 AdamW，两种动量，序列平均或 token 平均，两种参数尺度）。每条分支在 Ouro 上实际训练三步，使用固定、有符号的轨迹权重。等长分支每条回答取 4 个 token，变长分支取 2 和 8。该对照只改变损失聚合，完整 GRPO/DAPO 还包含其他环节。[DAPO](https://arxiv.org/abs/2503.14476)')
    add()
    add('公开模拟器独立生成每个候选的支持响应与新任务预测。程序 B 在本地沙箱中仅读取标准输入中的公开库和匿名、舍入到五位小数的支持读数。它保留与舍入精度相容的全部候选，并用这些候选的平均预测回答新任务。冻结全部预测并计算哈希后才取回真值。新任务从共同初始模型开始，在新训练题和变长回答上运行三步。参数评分为映回共同坐标的 768 个固定活动坐标。')
    add()
    add('| 支持序列 | 盲测数 | 相容集含真值 | 唯一正确 | 新探针变化相对误差中位数 | 新任务更新坐标相对误差中位数 |')
    add('|---|---:|---:|---:|---:|---:|')
    for mode,r in s['blind'].items():
        add(f"| {mode} | {r['n']} | {r['contains_truth']} | {r['uniquely_correct']} | {r['median_forecast_rel']['readouts']:.3%} | {r['median_forecast_rel']['coordinates']:.3%} |")
    add()
    add('等长时两个平均算子的每条序列系数都等于一半，因此任何可访问函数都无法从这一差别辨识归一化。在变长支持条件中，候选算子给出不同响应。采用完全相同的公开模拟器族、开源检查点和确定性更新，是解释这一结果的条件。')
    add()
    add('## 核验材料')
    add()
    add('原始 JSON、运行日志、模型及代码校验和在 [results](results/)。[汇总指标](results/summary.json) 可由 [evaluate.py](evaluate.py) 重算。准备和推断脚本保留在本目录。')
    (root/'REPORT.md').write_text('\n'.join(f)+'\n')
if __name__=='__main__':
    main()
