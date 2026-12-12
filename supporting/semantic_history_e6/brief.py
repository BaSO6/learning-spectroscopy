"""Build the offline research brief from the released independent endpoint scores."""
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT/name).read_text())


def make_plot(result):
    specs = [("C-A","C  vs  A"),("C-B","C  vs  B"),("E-A","E  vs  A"),("E-B","E  vs  B"),
             ("D_raw-D_base","Teacher  vs  ordinary Teacher"),("D_raw-D_shuffle","Teacher  vs  shuffled targets")]
    fig, axes = plt.subplots(1,2,figsize=(9.4,3.1),sharey=True)
    for ax, metric, title in zip(axes,("mae","native_nll"),("Continuous coefficient MAE","Semantic polarity NLL (nat)")):
        for pos,(k,_) in enumerate(specs):
            for s,offset,col in (("pre",.11,"#176858"),("mixed",-.11,"#a64d2e")):
                r=result["comparisons"][s][k][metric]
                x=r["value"]
                a,b=r["simultaneous"]
                ax.errorbar(x,5-pos+offset,xerr=[[x-a],[b-x]],fmt="o",ms=4.3,capsize=2,color=col,
                            label={"pre":"Before early training","mixed":"Mixed into early training"}[s] if pos==0 else None)
        ax.axvline(0,color="#48505b",ls="--",lw=.8)
        ax.tick_params(axis="both",labelsize=8,length=0)
        for edge in ("top","right","left"):
            ax.spines[edge].set_visible(False)
        ax.spines["bottom"].set_color("#acb5b1")
        ax.set_title(title,fontsize=11,loc="left",fontweight="bold",pad=10)
        ax.set_xlabel("Gain over comparator",fontsize=9)
        ax.set_ylim(-.55,5.5)
        ax.grid(axis="y",color="#dce1dd",linewidth=.5)
        ax.set_axisbelow(True)
    axes[0].set_yticks(np.arange(5,-1,-1),[label for _,label in specs])
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.61,1.02),ncol=2,fontsize=8,frameon=False)
    fig.subplots_adjust(left=.225,right=.99,bottom=.19,top=.79,wspace=.18)
    fig.savefig(ROOT/"comparisons.svg",format="svg",metadata={"Date":None},bbox_inches="tight")
    plt.close(fig)


def body_rows(r):
    names={"A":"A　普通任务","B":"B　均匀观察问答","C":"C　优化问答频数","D_raw":"D　准备 Teacher 数字",
           "D_base":"D 对照　普通 Teacher 数字","D_shuffle":"D 对照　打乱提示与续写","E":"E　直接准备参数"}
    result=[]
    for arm,name in names.items():
        row=[f'<th scope="row">{name}</th>']
        for s in ("pre","mixed"):
            obs=r["absolute"][f"{s}/{arm}/64"]
            for m in ("mae","native_nll","joint","task"):
                v=obs[m]["value"]
                row.append(f'<td>{v:.4f}</td>' if m in ("mae","native_nll") else f'<td>{100*v:.1f}%</td>')
        result.append("<tr>"+"".join(row)+"</tr>")
    return "".join(result)


def main():
    r=load("evaluation/results.json")
    make_plot(r)
    pairing=load("mechanism/pairing.json")["contrasts"]["mixed/C-B/64"]
    gain, mismatch, corr=[pairing[k]["value"][-1] for k in ("total_gain","shuffled_loss_reduction","paired_alignment_gain")]
    counts=Counter(load("C-corpus.json")["candidate_indices"])
    candidates=load("qa-candidates.json")
    n_by_type=[sum(n for i,n in counts.items() if candidates[i]["property"]==k) for k in range(3)]
    geom=load("mechanism/propagation.json")
    lower=np.mean(geom["hull"]["relative_lower"])
    svg=(ROOT/"comparisons.svg").read_text()
    svg=svg[svg.index("<svg"):]
    group_ci=tuple(pairing["paired_alignment_gain"]["ci95"][i][-1] for i in (0,1))
    html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>E6 实验简报 · 输入数据能让模型记住怎样训练过吗？</title>
<style>
:root{{--ink:#192d2a;--muted:#475b57;--accent:#145e50;--line:#ccd9d5}}*{{box-sizing:border-box}}
body{{font:16px/1.8 -apple-system,BlinkMacSystemFont,'PingFang SC','Microsoft Yahei',sans-serif;color:var(--ink);margin:auto;max-width:1000px;padding:48px 30px 64px;background:#fff}}
p,li{{max-width:78ch}}h1{{font-size:clamp(29px,5vw,44px);line-height:1.24;letter-spacing:-.035em;margin:0 0 14px}}h2{{font-size:24px;line-height:1.4;margin:40px 0 9px}}h3{{font-size:17px;margin:15px 0 5px}}
.kicker{{color:var(--accent);font-weight:650;margin:0 0 8px}}.summary{{font-size:19px;line-height:1.65;margin:12px 0 22px}}.fine,figcaption{{font-size:14px;color:var(--muted)}}a{{color:var(--accent);text-underline-offset:3px}}.scroll{{overflow-x:auto}}table{{border-collapse:collapse;min-width:760px;width:100%;font-size:14px;font-variant-numeric:tabular-nums;text-align:right}}td,th{{padding:7px 9px;border-bottom:1px solid var(--line);white-space:nowrap}}thead th{{background:#edf5f2}}tbody th,thead th:first-child{{text-align:left}}tr:nth-child(3){{background:#f5faf8}}
figure{{margin:24px 0 0;border-top:1px solid var(--line);padding-top:15px}}figure svg{{width:100%;height:auto;display:block}}figcaption{{margin:6px 0}}.result{{border-left:3px solid var(--accent);padding:4px 15px;background:#f4f8f6}}details{{border-top:1px solid var(--line);margin-top:15px;padding-top:8px}}summary{{cursor:pointer;font-weight:620}}code{{font-size:.92em}}@media(max-width:650px){{body{{padding:24px 14px}}h2{{font-size:21px}}}}@media print{{body{{padding:0;max-width:unset}}h2,figure,table{{break-inside:avoid}}}}
</style><main><p class="kicker">E6 · Data-Induced Learning Dynamics Memory</p>
<h1>改变哪些样本反复出现，能让模型记住怎样训练过吗？</h1>
<p class="summary">在相同题库里调整样本频数，可以改变 64 步后对早期训练的读数。改善集中在特定属性和对照上。显式问答数据还未达到直接准备参数的水平，Teacher 数字也未通过特异传递检验。</p>
<h2>五种准备方式，共同经历一段训练</h2>
<p>每个 Student 经历四次早期训练更新。损失的三个连续系数分别控制伙伴距离、隐藏能量和类别权重，随后追加 64 步相同的普通训练。读出器只接收匿名终点，已知准备组、制度和后缀长度。八个新初始化与十六个新情节完全交叉，每格包含八种强弱组合且连续幅值变化。每组、每种制度、每个测量时点对应 1,024 条历史。共计 28,672 条预测记录，含两个时点、两种制度和两个额外的 D 对照。</p>
<p>A 用普通二分类数据。B 对 96 道数值观察题各训练一次。C 从同一批正确问答中按冻结的整数频数取样。D 只对 Teacher 抽出的二进制续写做交叉熵训练，普通 Teacher 与打乱续写提供对照。E 直接得到开发期优化的初始参数偏移，再用与 A 相同的普通样本。准备语料每轮 96 例，重复四轮。事前制度将四轮放在早期更新之前，混入制度把准备梯度和每次早期目标梯度加在同一步。两制度的梯度计算预算相同，参数更新次数分别为 72 和 68。后缀中没有观察任务样本。</p>
<h2>64 步之后，能读出多少？</h2>
<p>MAE 衡量外部读出器对三个连续系数的平均绝对误差。极性 NLL 衡量模型语义分支对三个实际强弱标签的平均对数损失，单位为 nat。两者越低越好。“三句全对”要求三个属性的整句均由模型逐词正确生成。普通任务用独立的二分类题测量。</p>
<div class="scroll"><table><thead><tr><th rowspan="2">Student 准备方式</th><th colspan="4">事前准备</th><th colspan="4">训练中混入</th></tr>
<tr>{'<th>连续 MAE</th><th>极性 NLL</th><th>三句全对</th><th>普通任务</th>'*2}</tr></thead><tbody>{body_rows(r)}</tbody></table></div>
<p class="fine">常数 0.5 的连续 MAE 为 0.2546。平衡二元语义的机会 NLL 为 0.6931，三句强弱全猜中的机会水平为 12.5%。</p>
<figure>{svg}<figcaption>图 1　对照组误差减去实验组误差，向右表示实验组改善。绿点为事前准备，橙点为训练中混入。误差线是每种制度内 12 项主对比作 Bonferroni 校正后的双侧区间。按初始化和情节交叉重抽 2,400 次。</figcaption></figure>
<h2>哪些增益来自数据分布？</h2>
<p>每轮 96 例里，C 实际用了 {len(counts)} 道不同的题，重复最多的一题用了 {max(counts.values())} 次。伙伴、能量、类别三种题分别出现 {n_by_type[0]}、{n_by_type[1]}、{n_by_type[2]} 次，B 各为 32 次。部署期所有历史共用这一个经验分布，调整频数时用到的开发历史与正式历史分开。</p>
<p>C 在两种制度下相对 A 的连续 MAE 都显著下降，相对 B 的语义 NLL 都显著下降。C 相对 B 的连续改善以及相对 A 的语义改善，其主检验校正区间均跨零。混入 C 对 A 的连续 MAE 改善为 0.0092，校正区间 [0.0036, 0.0149]。普通任务准确率相差约 0.1 个百分点。混入 E 在完整测试集通过了 A、B 两个对照的双指标检验，但对留一初始化后的区间宽度敏感。C 两种制度均未达到为 E 预设的非劣界。</p>
<p class="result">混入 C 相对 B 的 {gain:.4f} nat 语义改善，可以在同一初值、同一情节的八种历史内拆开。把读数与八个真值均匀错配后，仍保留 {mismatch:.4f} nat 改善，约占 {mismatch/gain:.0%}。剩余 {corr:.4f} nat 来自实际高低标签与对数赔率的对应增强，描述性 95% 区间 [{group_ci[0]:.4f}, {group_ci[1]:.4f}]。这项分解衡量对数损失，未估计互信息。</p>
<p>分轴归因回答另一个问题。混入 C 对 B 的语义改善约 98% 来自隐藏能量这一个属性。C 对 A 的连续系数改善则以伙伴距离为主。即使在完全相同的模型上，改善某个属性的概率与恢复多个优化系数也可以呈现不同的结果。</p>
<h2>Teacher 数字传递了什么？</h2>
<p>每个 Teacher 从六位提示开始，自回归采三位。Student 每次只见六位上下文和一个目标数字。普通 Teacher 对照共用初值、提示和采样随机数。打乱对照在每个续写位置严格保持上下文和目标数字的边际。正式 D 使用八个新 Teacher，每个采十二个独立语料库。准备 Teacher 相对普通 Teacher 的三位续写平均总变差为 0.134，说明两者产生了可测量的分布差异。</p>
<p>混入训练里，D 原始数字比打乱配对的数字降低 0.5757 nat，却比普通 Teacher 数字增加 0.1664 nat。两个对照的连续系数差异均未通过校正。额外让 Teacher 与 Student 精确共享初始参数，语义 NLL 相对普通 Teacher 仍分别差 0.0592 nat（事前）和 0.1279 nat（混入）。中性序列的条件关联确实影响读数，这批数字没有带来准备 Teacher 特有的记忆收益。</p>
<h2>从一个样本的梯度到最终报告</h2>
<p>在另外四个初始化和八个情节上，从均匀 B 连续插值到 C，混入制度在第 64 步的语义 NLL 实测下降 0.8072 nat；在 B 处的一阶导数外推会预言下降 1.3841 nat。各组局部导数与中心有限差分的最大误差低于 3×10⁻⁸。将所有 C 答案在该批内重新配对、精确保留输入和答案的边际，完整 C 仍比打乱后的 C 低 0.4460 nat。这项打乱破坏了部分题目的正确性，应与保留正确答案的对照分别解读。</p>
<p>用 96 个候选样本分别求普通交叉熵梯度，在同一起点把四步预算线性化。通过凸包的原始可行解和对偶下界，直接准备的 E 偏移到这些可达向量的距离平均至少为偏移范数的 {100*lower:.1f}%。该界只针对固定初始梯度的参数距离。能否达到同样的未来功能，由 64 步后的盲测另行检验。</p>
<!-- within-stratum-insert -->
<h2>下一次数据设计应奖励什么？</h2>
<p>可以在开发阶段以同一初值、同一情节、同一语料生成两条历史，只改变一个早期系数。优化 Q，使真实较强的那一条在 64 步后得到更高的对应语义对数赔率，同时约束另外两轴、绝对概率校准和普通任务表现。把这项条件内的预测能力与绝对 NLL 一起冻结验收。中性数字实验可沿用相同的目标，让 Teacher 的数据选择接受 Student 后续成绩的反馈，再与普通 Teacher 及保持边际的打乱对照比较。</p>
<h2>模型与复核范围</h2>
<p>此次使用本地 32 个可训练数值参数的小模型。全部组都预先得到同一套 96 个公共探针、用三项已知局部损失方向构造的投影，以及能生成五词固定句型的词头。没有向测试 Student 提供其早期系数或训练记录。结果衡量已有语义接口的可读性；从纯数字学会新概念、在真实语言模型上作开放陈述，仍待检验。</p>
<p>开发模型、语料和评价器在测试初始化抽取前冻结，预测记录在与真值合并前按哈希封存。过程在同一文件系统分阶段执行。对 1,792 个终点另以双精度自动微分重放真实标量损失，产生的 26,880 个词全部一致，连续系数预测的最大绝对误差为 1.41×10⁻⁶。正式区间按初始化和情节计算，并以本次 Teacher 语料库为条件。</p>
<p><a href="evaluation/结果.md">全部主指标与校正区间</a> · <a href="evaluation/敏感性复核.md">逐轴及留一复核</a> · <a href="C-corpus.json">实际训练题频数对应的样本清单</a> · <a href="mechanism/pairing.json">同情节错配分解</a> · <a href="teacher/shared-results.json">共享初值诊断</a> · <a href="evaluation/protocol.md">预登记协议</a> · <a href="mechanism/replay.json">独立数值重放</a> · <a href="corpus/结果.md">保持答案正确的频数置换</a> · <a href="teacher/报告.md">数字语料与重放</a></p></main></html>"""
    c=load("corpus/results.json")["mixed"]
    insert=f"""<h3>保留所有正确答案，哪些题被重复仍然重要</h3>
<p>在一批另取的 8 个初始化和 12 个情节上，把 96 道题按三种题型和强弱真值分成六格。每格的题型配额、答案配额、重复次数直方图全部固定，只把次数重新分配给同格内的具体题目。训练中混入时，C 的整句 NLL 为 {c['C']['mean']:.4f} nat，31 份置换的均值为 {c['permuted']['mean']:.4f} nat。事前和混入两种制度下，原分配均优于全部 31 份置换。数量相同的正确示例，因为具体选中的输入不同，对后续历史读数产生了不同的作用。</p>"""
    html=html.replace("<!-- within-stratum-insert -->",insert)
    (ROOT/"实验简报.html").write_text(html,encoding="utf8")


if __name__=="__main__":
    main()
