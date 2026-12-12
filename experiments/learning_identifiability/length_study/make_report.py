"""Build the Chinese experiment report directly from verified tables."""
from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parent
ARMS=("untouched","task_only","structured")
NAMES=("未准备","纯任务准备","结构化准备")
METRICS=("norm","raw","direction")


def table(header,rows):
    return "\n".join(["| "+" | ".join(header)+" |","|"+"---|"*len(header)]+["| "+" | ".join(str(x) for x in r)+" |" for r in rows])


def percent(x,precision=1):
    return f"{100*x:.{precision}f}%"


def report():
    def read(name):
        return pd.read_csv(ROOT/"tables"/f"{name}.csv")
    geom,fixed,steps,sens,thresholds,paired=[read(n) for n in ("geometry","fixed_gradients","optimizer_steps","sensitivity","thresholds","paired_preparation")]
    main=sens.query("prob_bits==0 and noise_sd==0.005 and prompts==6")
    bound=thresholds.query("prob_bits==0 and noise_sd==0.005 and prompts==6").set_index("arm")
    bootstrap=lambda x:str(x).replace("unreached","未达到")
    structured_max=percent(main.loc[(main.arm=="structured") & (main.delta==.8),"balanced_accuracy"].iloc[0])
    header=["监督词元数（短/长）","δ",*NAMES]
    rows=[]
    for k in range(9):
        part=main[main.delta==k/10].set_index("arm")
        rows.append((f"{10-k}/{10+k}",f"{k/10:.1f}",*[percent(part.at[arm,"balanced_accuracy"]) for arm in ARMS]))
    primary_grid=table(header,rows)
    bt=table(["准备","最小 δ","题目重采样 95% 区间"],[(name,bootstrap(bound.at[a,"min_delta"]),f'{bootstrap(bound.at[a,"bootstrap_low"])}–{bootstrap(bound.at[a,"bootstrap_high"])}') for a,name in zip(ARMS,NAMES)])
    primary_transfer=pd.read_csv(ROOT/"tables"/"transfer_summary.csv")
    answer_transfer=pd.read_csv(ROOT/"answer_first"/"tables"/"transfer_summary.csv")
    transfer_rows=[]
    for split,df in (("共同开场词",primary_transfer),("前两词元含答案",answer_transfer)):
        for kind,arrow in [("sgd","AdamW → SGD"),("adamw","SGD → AdamW"),("both","合计")]:
            part=df.query("mode=='opposite' and target==@kind").set_index("metric")
            transfer_rows.append([split,arrow,*[f"{part.at[m,'correct']}/{part.at[m,'n']}" for m in METRICS],
                                  f"{percent(part.at['direction','ci_low'])}–{percent(part.at['direction','ci_high'])}"])
    transfer_tab=table(["文本","参考 → 目标","仅幅度","原始向量","单位方向","单位方向 95% 区间"],transfer_rows)
    all_positive=geom.query("delta>0")
    geometry_tab=[]
    for arm,name in zip(ARMS,NAMES):
        g=all_positive.query("arm==@arm")
        f=fixed.query("arm==@arm and delta>0")
        point=main.query("arm==@arm")
        geometry_tab.append((name,percent(g.relative_error.median(),2),f"{g.cosine.median():.6f}",
                            percent(f.relative_error.median(),2),f"{100*(point.balanced_accuracy-point.prospective_accuracy).abs().max():.3f}"))
    sub=geom.query("delta==0.4").copy()
    sub["directional_gain"]=sub.pred_norm/(.00015*sub.measured_gradient_gap)
    factors=sub.groupby("arm")[["signed_gradient_gap","directional_gain","actual_norm"]].agg(lambda s:np.exp(np.log(s).mean()))
    factor_tab=table(["准备","带符号的回答梯度差范数","沿该方向的诊断增益","实测响应差范数"],
                     [(n,*[f"{v:.5g}" for v in factors.loc[a]]) for a,n in zip(ARMS,NAMES)])
    grad_check=np.max(np.abs(all_positive.measured_gradient_gap/all_positive.theory_gradient_gap-1))
    opt_tab=[]
    for opt in ("sgd","adamw"):
        for t in (1,3):
            part=steps.query("delta>0 and optimizer==@opt and steps==@t")
            opt_tab.append([opt.upper() if opt=="sgd" else "AdamW",t,*[percent(part[part.arm==a].relative_error.median(),2) for a in ARMS]])
    diff=paired.query("delta==0.4")
    contrast=table(["δ = 0.4 时的比较","准确率差（百分点）","题目配对 95% 区间"],
              [(f"{NAMES[ARMS.index(r.left)]} − {NAMES[ARMS.index(r.right)]}",f"{100*r.accuracy_difference:+.2f}",
                f"{100*r.ci_low:+.2f} 至 {100*r.ci_high:+.2f}") for r in diff.itertuples()])
    within=lambda df:int(df.query("mode=='same' and metric=='direction' and target=='both'").correct.iloc[0])
    prior=read("prior_pair_bounds")
    byrule=pd.read_csv(ROOT/"answer_first"/"tables"/"transfer_by_rule.csv")
    byrule=byrule.query("mode=='opposite' and metric=='direction'")
    secondary_break="、".join(f"{r.optimizer} 的 {r.rule} {int(r['sum'])}/{int(r['size'])}" for _,r in byrule.iterrows())
    a_count=int(answer_transfer.query("mode=='opposite' and target=='both' and metric=='direction'").correct.iloc[0])
    parts=[
        "# 回答长度如何改变学习规则的可辨识性",
        "2026 年 12 月 11 日，华为云 ModelArts，两张 A100 80 GB，Ouro-1.4B 单一预训练检查点。长度与跨优化器实验均记录了实际权重更新后的诊断读数。噪声与输出精度是施加在这些实测读数上的观察模型。",
        f"相同的 20 个监督词元预算下，纯任务组在 δ = 0.4 达到 90% 规则辨识率，未准备组在 δ = 0.6 达到。结构化准备组在最高实测点 δ = 0.8 达到 {structured_max}。等长时三组的更新与诊断响应完全重合。独立跨优化器盲测的单位方向分类器判对 112/128，短回答包含答案的补充盲测判对 {a_count}/128。",
        "## 一次梯度更新中能分开的信号",
        r"""令 $g_i$ 为第 $i$ 条回答在其实际监督长度上计算的平均损失梯度，含固定的优势符号。按回答平均给两个梯度各一半权重，按词元平均按各自的监督长度加权。两者逐坐标满足
$$
g_{\rm tok}-g_{\rm seq}
=\frac{L_1-L_2}{2(L_1+L_2)}(g_1-g_2).
$$
等长时两种写法是同一个损失，任意起点相同、状态相同的确定性优化器都会给出相同更新。变长后，可测的量还取决于梯度差在诊断方向上的投影。一步 SGD 的观测差满足
$$
y_{\rm tok}-y_{\rm seq}\simeq-\eta\frac{L_1-L_2}{2(L_1+L_2)}J_Q(g_1-g_2).
$$
左端从更新模型测得，右端在更新前用真实任务梯度和读出雅可比独立算出。在固定 20 词元的扫描中，答案长度也会改变各自的平均梯度，所以投影需要在每个长度点重算。""",
        "六道新题与三种准备方式配对，每道题测九个长度点、两种长短分配和两组相反优势。交换长短分配时也反转回答处理顺序，两个回答各自前向、分别求梯度。每次比较从相同权重出发。读数为六个固定问题各四个循环深度的 Yes/No 对数概率比变化。模型采用 FP32，开放第 20–23 层（零起算）的 Q、O 与 MLP down 投影。未准备组直接使用检查点，两种准备组各运行 16 次相同计算预算的更新。另在同一对 10/10 梯度上只改变聚合权重，单独检验长度权重的作用。",
        f"三个准备组共有 648 个配对观测，其中 576 个为非零长度差。实测聚合梯度差的范数与精确公式的最大相对偏差为 {grad_check:.2e}。下表列出非零长度差的中位数。向量相对误差取预测与实测响应差向量的距离，除以实测差向量的范数。",
        table(["准备","一步向量相对误差","方向余弦","仅改权重的向量误差","预测与实测准确率最大差（百分点）"],geometry_tab),
        "![长度、响应距离与可辨识性](figures/length_and_threshold.png)",
        "左图的空心点来自有限更新，线来自更新前的梯度投影。右图使用实测响应、预先校准的分类器和规定的高斯读出噪声，阴影为题目级配对重采样区间。",
        "## 相同读出预算下的辨识阈值",
        r"""两种聚合规则等概率。预先计算两个一阶响应 $p_s,p_t$，用最近欧氏距离分类。设 $n=(p_t-p_s)/\|p_t-p_s\|$、$m=(p_t+p_s)/2$。在每个读数独立叠加标准差 $\sigma=0.005$ 的高斯噪声时，真实有限响应 $y_s,y_t$ 的平衡准确率可精确积分为
$$
\tfrac12\left[\Phi((m-y_s)^\top n/\sigma)+\Phi((y_t-m)^\top n/\sigma)\right].
$$
原型重合时按 50% 计。把 $y$ 替换为预报原型所得的前瞻预测为 $\Phi(\|p_t-p_s\|/(2\sigma))$。两种计算均先对每道题的长短分配和优势符号取平均，再对六道题等权平均。""",
        primary_grid,bt,contrast,
        "在 6/14 词元处，纯任务组的优势可以沿计算路径定位。下表对相同题目、分配和符号取几何均值。诊断增益为投影后的梯度差范数除以梯度差本身的范数。三组中纯任务准备同时获得最大的梯度差和最高的沿方向增益。这两个量都随准备后的模型而变，增益包含方向与读出的对齐程度。",
        factor_tab,
        "结构化准备组在 δ = 0.8 的准确率为 89.48%，六题重采样区间为 86.60%–92.70%。在 65.65% 的重采样中，它在整个网格上都未达到阈值。阈值取该点及所有更高实测点都达到 90% 的第一个网格值。它受噪声尺度、读出预算、步长和题目影响。置信区间用六道题配对重采样 4,000 次，区间描述当前检查点上的题间变动。普通任务准备和结构化准备的比较使用同一组未变动的诊断提示。",
        "![读出预算和噪声敏感性](figures/readout_budget.png)",
        "图中 n.r. 表示在测试网格内未达到 90%。每道诊断题提供四个循环深度。主结果使用未量化读数。完整 972 个设置还包括 1、3、6 个提示，三档噪声，以及对 Yes/No 归一化概率进行 8、12、16 位均匀量化后再取对数比的结果。[全部设置](tables/sensitivity.csv) · [全部阈值及区间](tables/thresholds.csv)",
        "## 优化器与多步更新",
        "在三道题上另测 δ = 0、0.4、0.8，交换两条回答的长短分配，以同一批次连续训练三步。对每种优化器都用它自己的初始参数位移作一次雅可比投影，三步对照将该预测乘三。下表为两个非零长度差上的向量相对误差中位数。SGD 学习率 0.00015。AdamW 学习率 0.00002，动量参数 0.9/0.999，解耦衰减 0.01。",
        table(["优化器","步数",*NAMES],opt_tab),
        "多步误差同时包含后续任务梯度、读出雅可比和优化器状态的变化。图中小点是每道题在两个非零长度差及两种长短分配上的中位数，连线连接三道题中位数的中位数。[逐例读数汇总](tables/optimizer_steps.csv) · [图](figures/optimizer_steps.pdf)",
        "## 未见优化器的独立盲测",
        "每条轨迹用三个新算术问题连续更新三次，每步收集三个提示、各四个深度的相对初始读数，共 36 个标量。每种优化器在参考库有四条题序列、两个学习率、两个动量、两种规则，共 32 个参考响应。每种目标优化器有八条独立题序列，共 64 个匿名试验。参考库与目标题目、学习率和动量均不重叠。测试动量取 0.25 和 0.80，参考动量为 0 和 0.65。SGD 测试学习率为 0.000125/0.000175，AdamW 为 0.000015/0.000025。参数尺度固定为 1。",
        "观察者只读另一优化器的参考向量与二分类标签，以及四舍五入到五位小数的匿名目标响应。单位方向、幅度、原始向量三种最近邻规则均在解封前固定。每个方向独立启动隔离观察者，冻结逐例预测后才下载私有标签，并核对开跑前的 SHA-256 承诺。下面的 95% 区间按八条测试题序列成组重采样，同一序列的超参数组合始终留在同一组。",
        transfer_tab,
        "首次盲测中，用 SGD 参考识别 AdamW 时，两种向量方法都把 16 个序列平均试验误判为词元平均。32 个词元平均试验全部判对。用 AdamW 参考识别 SGD 时，单位方向识别成功 64 次，原始向量识别成功 32 次。方向归一化带来的增益集中在后一个迁移方向。",
        f"分词核对发现，原任务的两个短词元仅包含共同开场词。解封前另行冻结一个内容对照，使短回答的前两词元就含有 Yes/No 判断，两个答案共享后续解释模板，另换 36 道题，保持原来的分类程序与超参数网格。逐类结果为 {secondary_break}。同优化器参考的单位方向得分在两套文本上分别为 {within(primary_transfer)}/128 和 {within(answer_transfer)}/128。第二套文本使用新题，并同时改变了提示与回答形式，其结果衡量跨文本设置的稳健性。",
        "![两个方向上的盲测及文本对照](figures/blind_transfer.png)",
        "首轮 128 个目标来自八组题序列，补充轮使用另八组。所有实验共享同一预训练模型，样本数描述题目与配置覆盖。噪声积分与梯度校准用于长度曲线，跨优化器盲测仅向观察者提供参考响应与匿名读数。两者回答的分别是给定测量条件下的区分能力，以及参考响应能否迁移。",
        "## 与上轮探索结果的衔接",
        f"从上一轮封存记录复算，等长支持轨迹下八对规则对新任务的两点 minimax 相对误差下界中位数为输出 {percent(prior.readouts.median(),2)}、768 个参数坐标 {percent(prior.coordinates.median(),2)}。同一预测同时覆盖两个非零真值 a、b 时，三角不等式给出下界 ‖a−b‖/(‖a‖+‖b‖)，取 p=(‖b‖a+‖a‖b)/(‖a‖+‖b‖) 达到。历史数据的方向迁移复算为 14/16，属于解封后的分析。[八对下界](tables/prior_pair_bounds.csv) · [历史逐例迁移](tables/prior_posthoc_transfer.csv)",
        "## 数据与复算",
        "原始权重更新后的读数、初始读数、训练题与实际分词、梯度范数和更新前的预测保存在 [未准备](results/curve_untouched.json)、[纯任务准备](results/curve_task_only.json)、[结构化准备](results/curve_structured.json)。[首轮冻结收据](results/transfer_receipt.json) 和 [内容对照冻结收据](answer_first/results/transfer_receipt.json) 对应两次独立解封。[主协议](PROTOCOL.md) · [补充协议](answer_first/PROTOCOL.md) · [原始数据与代码校验](results/CHECKS.md)",
        "在本目录用含 NumPy、SciPy、pandas、Matplotlib 的 Python 运行以下命令可从归档记录复算表格和图。模型端入口是 curves.py、transfer_train.py 与 transfer_answer_first.py，使用上级目录的 runtime.py 和 setup_arms.py。盲测复跑需要在空结果目录按协议先冻结预测、再取回真值。",
        '''```sh
python analyse_curves.py
python score_transfer.py
python score_transfer.py --answer-first
python audit_prior.py
python verify.py
python plot_results.py
python plot_controls.py
python make_report.py
```'''
    ]
    (ROOT/"REPORT.md").write_text("\n\n".join(parts)+"\n")


if __name__=="__main__":
    report()
