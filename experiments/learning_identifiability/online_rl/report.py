import csv
import numpy as np
from analyse import LABEL,METHOD_LABEL,TASKS,NAMES
from protocol import ROOT,DATA,ARMS,load

def table(rows):
    return '\n'.join('| '+' | '.join(row)+' |' if i!=1 else '| '+' | '.join('---' for _ in row)+' |'
                     for i,row in enumerate([rows[0],rows[0],*rows[1:]]))
def pct(x):
    return f'{100*x:.2f}%'
def report():
    s=load(ROOT/'summary.json')
    a=s['arms']
    lam=s['true_momentum']
    data=list(csv.DictReader((ROOT/'trajectory_metrics.csv').open()))
    n=a['untouched']['active']
    out=['# Ouro-1.4B 在线强化学习盲测','',
         f'华为云 ModelArts，Ouro-1.4B 单一检查点。每个准备组在三类新任务上各自在线训练 16 步，每步按当前策略采样四个两位数答案。每个答案的第二位以第一位为条件。每条轨迹从该组自己的起点和零动量出发。参数评分覆盖全部 {n:,} 个活动参数。','',
         f"在这次在线任务上，结构化组最接近真实训练。冻结的信用函数与动量执行 16 步后，留出输出变化 R² 为 {a['structured']['methods']['recovered']['curve'][-1]['r2']:.4f}，全活动参数位移相对误差为 {pct(a['structured']['methods']['recovered']['curve'][-1]['displacement'])}。纯任务组和未准备组也能延续学习，三组在这两个端点指标上均优于各自的线性信用和无历史对照。",'','## 能复刻到什么程度','', 
         '主对照让两分支接收相同题目与采样随机数。每个分支用自己的权重计算两次动作分布、采样答案、计算信用与策略梯度，再更新自己的动量和权重。测试期间恢复分支只读取已冻结的系数、公开输入和自身状态。','']
    rows=[['准备','实际采样信用 R²','估计动量','第 16 步参数位移误差','第 16 步单步更新误差','第 16 步输出变化 R²','第 16 步输出相对误差']]
    for arm in ARMS:
        v=a[arm];m=v['methods']['recovered']['curve'][-1]
        rows.append([LABEL[arm],f"{v['credit']['r2']:.5f}",f"{v['momentum']:.5f}",pct(m['displacement']),pct(m['update']),f"{m['r2']:.5f}",pct(m['rel'])])
    out.extend([table(rows),'',f'封存动量为 {lam:.6f}。信用分数来自每组 192 个真实分支测试答案。端点误差合并三条新任务轨迹，输出为相对各自起点的八个留出诊断问题、四个循环深度的连续对数赔率变化。参数位移比较第 16 步与起点，单步更新比较第 16 与第 15 步。相对误差均为误差范数除以真值范数。','',
                '## 恢复出的连续函数','',
                '设 r 为两个采样数字与目标数字的循环距离所决定的一致度，u 为公开的连续奖励条件，两者落在 [−1,1]。序列终端奖励直接作为 REINFORCE 信用。真值与恢复系数在全部准备组的盲估计冻结后进行对照。','',
                '封存函数为 a(r,u) = c₀ + c₁r + c₂u + c₃ru + c₄sin(1.7r) + c₅cos(1.5u) + c₆tanh(1.6(r−u))。按上述顺序，真值系数为 '+', '.join(f'{x:.6f}' for x in s['true_coefficients'])+'。','',
                '观察者采用二元三次多项式估计有效信用 b=(1−λ)a，并在支持轨迹上估计 λ。逐组恢复出的十个信用系数见 [recovered_laws.csv](recovered_laws.csv)。[信用函数截面](credit_recovery.pdf)涵盖三个公开条件。',''])
    rows=[['准备','测试信用 RMSE','线性信用 RMSE','441 点网格信用 R²','线性网格 R²']]
    for arm in ARMS:
        v=a[arm]
        rows.append([LABEL[arm],f"{v['credit']['rmse']:.5f}",f"{v['linear_credit']['rmse']:.5f}",f"{v['grid']['r2']:.5f}",f"{v['grid_linear']['r2']:.5f}"])
    out.extend([table(rows),'','## 采样噪声与对照','',
        '下表每格依次给出第 16 步的参数位移相对误差与输出变化 R²。独立随机种子沿用主轨迹的题目和控制条件，重新抽取每个动作的随机数。最后一行以第二个种子运行的真实训练器为目标。',''])
    rows=[['比较',*[LABEL[k] for k in ARMS]]]
    for method in NAMES:
        vals=[a[k]['methods'][method]['curve'][-1] for k in ARMS]
        rows.append([METHOD_LABEL[method],*[f"{pct(v['displacement'])} / {v['r2']:.4f}" for v in vals]])
    out.extend([table(rows),'','相同随机数下，真实与恢复分支对每个两位答案的完全一致数为 '+
                '、'.join(f"{LABEL[k]} {a[k]['methods']['recovered']['actions']}/192" for k in ARMS)+'。独立采样的两条真值轨迹对应 '+
                '、'.join(f"{LABEL[k]} {a[k]['methods']['true_independent']['actions']}/192" for k in ARMS)+'。','',
                '线性对照在相同支持观测上拟合线性信用，动量取该组恢复值。无历史对照保留恢复的一步有效信用，将递推动量设为零。[逐步轨迹图](autonomous_trajectory.pdf)','',
                '## 每项新任务的端点',''])
    rows=[['准备','新任务','参数位移误差','参数位移方向余弦','输出变化 R²','输出相对误差','首次采样分歧步']]
    for v in data:
        if v['step']=='16' and v['method']=='recovered':
            first=next((row['step'] for row in data if row['method']=='recovered' and row['arm']==v['arm'] and row['task']==v['task'] and int(row['action_matches'])<4), '全程一致')
            rows.append([LABEL[v['arm']],v['task'],pct(float(v['displacement_rel'])),f"{float(v['displacement_cos']):.5f}",f"{float(v['output_r2']):.5f}",pct(float(v['output_rel'])),first])
    out.extend([table(rows),'','## 盲测与核验','',
                '封存程序先抽取一个连续奖励函数和一个动量值，并提交两者的 SHA-256。观察者拥有公开梯度计算接口，以 24 批从起点运行的一步响应校准信用，再用八段两步响应估计动量。识别使用加法。新任务为乘法、减法与和的补数。每次在线梯度上升只更新第 20–23 层的 Q、O 与 MLP 输出投影（零起始索引）。','',
                '三组均冻结后，逐任务把各预测分支全部 16 步的状态哈希与输出写入收据，再运行该任务的真实轨迹评分。逐步保存每个参数块的真值平方范数、预测平方范数及误差平方范数。独立 CPU 脚本重读九对完整端点数组，逐模块复算了主对照误差。每组另行重放 24 个支持答案，核验采样和用于反向传播的序列对数概率。','',
                '本轮使用限制为十个数字的自回归动作空间、已知学习率和一阶动量族。新的任务、分支与轨迹均使用同一预训练检查点。逐例信用及各步指标见 [heldout_credit.csv](heldout_credit.csv) 和 [trajectory_metrics.csv](trajectory_metrics.csv)。','',
                '实验目录中 data/ 保存公开支持输入、承诺与冻结收据、各步预测和解封真值。华为云工作目录为 ~/work/learning_identifiability_20261210/online_rl_20261211，九对 FP32 端点位移数组在 data/endpoints/。本地 full_parameter_endpoints.tar 保存九对完整端点位移，按准备组和测试任务分为九份 NumPy 压缩数组，每份包括 truth 和 recovered。紧凑复核包保存端点哈希及全部参数块的逐步评分。','',
                '复算：在含 NumPy 的 Python 环境运行 python analyse.py。在含 Matplotlib 的环境运行 python figures.py 和 python report.py。GPU 环境还需项目使用的 PyTorch、Transformers 和 SciPy。'])
    (ROOT/'REPORT.md').write_text('\n'.join(out)+'\n')
if __name__=='__main__':report()
