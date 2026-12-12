"""Build the stand-alone Chinese research brief and its exportable intervention curves."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE=Path(__file__).resolve().parent


def load(path):
    return json.loads((BASE/path).read_text())


def draw_examples():
    t=np.load(BASE/"main/test.npz")
    sub=np.load(BASE/"observer/submission.npz")
    fig,axes=plt.subplots(1,2,figsize=(8.8,3.15),layout="constrained")
    chosen={}
    for ax,family,name in zip(axes,(2,3),("Held-out hard selection","Held-out preconditioner")):
        row=(t["family"]==family)&(t["task"]==2)&(t["seed"]==t["seed"].min())&(t["episode"]==t["episode"].min())
        c=t["arm"]=="C"
        all_c=np.flatnonzero(c)
        k,=np.flatnonzero(row[c])
        index=all_c[k]
        actions=t["actions"]
        truth=t["curve_ref"][index,:,0]
        own=t["curve"][index,:,0]
        pred=sub["C/curve_ref/z/y"][k,:,0]
        ax.plot(actions,truth,'o-',color="#145f63",label="A reference: measured",lw=2,ms=4)
        ax.plot(actions,pred,'s--',color="#ac5527",label="A reference: predicted from C",lw=1.5,ms=3)
        ax.plot(actions,own,'^-',color="#687997",label="C own: measured",alpha=.85,lw=1.2,ms=3)
        ax.set_title(name,loc="left",fontsize=12)
        ax.set_xlabel("Intervention strength")
        ax.set_xticks([-1,-.5,0,.5,1])
        ax.grid(axis="y",alpha=.2)
        ax.spines[["right","top"]].set_visible(False)
        chosen[str(family)]={"id":str(t["id"][index]),"probe":0,"seed":int(t["seed"][index]),"episode":int(t["episode"][index])}
    axes[0].set_ylabel("Change in output logit")
    axes[0].legend(fontsize=7,frameon=False,loc="best")
    output=BASE/"response-curves.svg"
    fig.savefig(output,bbox_inches="tight",metadata={"Date":None})
    plt.close(fig)
    svg=output.read_text()
    return svg[svg.index("<svg"):]


def main():
    j=load("observer/results.json")["splits"]
    f=load("function_draws/results.json")
    d=load("main/design.json"); counts=np.array(d["frequencies"])
    table=""
    for s,split in enumerate(("known","new_task","new_family","joint")):
        r=j[split]
        name=("新种子","新种子＋新任务","新种子＋新机制","新种子＋新任务＋新机制")[s]
        table+=f"<tr><th>{name}</th><td>{r['rows_per_arm']}</td>"
        for target in ("curve","curve_ref"):
            for a in ("A","B","C"):
                table+=f'<td>{r["metrics"][f"{a}/{target}/z"]["mse"]["point"]:.4f}</td>'
        table+="</tr>"
    svg=draw_examples()
    html=f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>OpenSysID-2 · 什么样的数据能保留学习规律？</title>
<style>:root{{--ink:#1a3436;--teal:#185f60;--gray:#4b6265;--rule:#cfdbd9}}*{{box-sizing:border-box}}body{{max-width:1000px;margin:auto;padding:40px 28px 64px;color:var(--ink);background:white;font:16px/1.78 -apple-system,BlinkMacSystemFont,'PingFang SC','Microsoft YaHei',sans-serif}}h1{{font-size:clamp(28px,5vw,43px);line-height:1.25;letter-spacing:-.03em;margin:0 0 14px}}h2{{line-height:1.4;font-size:23px;margin:35px 0 9px}}p{{max-width:80ch;margin:.6em 0}}.kicker{{color:var(--teal);font-weight:650;font-size:15px;margin:0 0 7px}}.lead{{font-size:19px;line-height:1.68;margin-bottom:20px}}.call{{padding:8px 16px;background:#edf5f3;border-left:3px solid var(--teal)}}.small,figcaption{{font-size:14px;color:var(--gray)}}.scroll{{overflow:auto;margin:15px 0}}table{{border-collapse:collapse;width:100%;min-width:650px;font-size:14px;font-variant-numeric:tabular-nums}}th,td{{padding:7px 10px;border-bottom:1px solid var(--rule);text-align:right}}th:first-child,tbody th{{text-align:left}}thead th{{background:#edf5f4}}tr:last-child td,tr:last-child th{{font-weight:650}}figure{{margin:22px 0 5px}}figure svg{{width:100%;height:auto}}a{{color:var(--teal);text-underline-offset:3px}}@media(max-width:620px){{body{{padding:22px 14px}}}}@media print{{body{{padding:0}}figure,table{{break-inside:avoid}}}}</style></head>
<body><main><p class="kicker">OpenSysID-2 · 受控训练干预实验</p><h1>什么样的数据能让模型保留学习规律？</h1>
<p class="lead">优化离散语料使模型自身的训练响应更容易预测；当预测目标对各组完全相同时，这个优势消失。普通语料组通过五次主动干预获得了一个能在独立模型与新动作上复验的响应形状。单终点语义报告仍未通过。</p>
<h2>主实验 OSD-4　先改变数据，再问未来会怎样</h2>
<p>实验在本地自有 32 参数两类数值网络上运行。A 接受普通任务例，B 接受 96 道均匀采样的观察题，C 只改变与 B 完全相同的正确例子的整数出现次数。选中的 C 每轮有 {int(counts.sum())} 个样本，包含 {int((counts>0).sum())} 个不同输入，最多重复 {int(counts.max())} 次。三组各做四轮标准交叉熵准备，共 384 次目标呈现。随后在同样的普通数据上经历四步有隐藏系数的早期学习，再接受 64 步共同后续优化。</p>
<p>在同一终点克隆模型，改变下一步数据选择或更新强度 a，实际记录四个公共输出的 logit 增量。开发时用两种加权/选择规则和两种任务生成分布。正式同时留出硬阈值数据选择、带慢梯度状态的预条件两个完整机制族和一个非线性输入生成规则，并更换初始化与情节。各臂均使用相同预算的事后读出器，线性或带固定非线性特征的岭回归由独立验证集选型。预测器只看 8 个终点读数和公共动作，不接触真值、家族编号、权重或优化器记忆。</p>
<p>开发期设计 Q 时，对自身真实响应与固定的普通 A 参考响应各给一半权重，并限制普通任务损失和既有语义报告损失。正式盲测将两种目标分列。自身任务允许数据改变未来曲线本身；共同目标让所有组预测同一历史下普通 A 的实际未来曲线，模型可以从对这条曲线有预测价值的信息中获益。</p>
<div class="scroll"><table><thead><tr><th rowspan="2">正式划分</th><th rowspan="2">每臂历史数</th><th colspan="3">预测各自实际响应 · MSE ↓</th><th colspan="3">预测共同 A 参考响应 · MSE ↓</th></tr><tr><th>A 普通</th><th>B 均匀</th><th>C 优化</th><th>A 普通</th><th>B 均匀</th><th>C 优化</th></tr></thead><tbody>{table}</tbody></table></div>
<p>三重留出的 192 条配对历史来自 8 个初始化 × 12 个情节 × 2 个未见机制。比较先在同格内配对，再交叉重抽初始化与情节，共 4,000 次；四个数据比较的区间作同时校正。相对 A，C 对自身响应的 MSE 低 30.8% [17.2%,43.3%]，而对固定参考的 MSE 高 7.8% [−1.5%,19.5%]。相对 B，C 对固定参考的 MSE 高 9.7% [0.8%,21.0%]。自身响应均方根 A/B/C 为 0.254/0.283/0.210 logit，C 响应幅度也较小。三重留出时，C 的自身响应 MSE 比只按动作输出开发均值高 30.9%，共同目标高 27.2%。</p>
<p>普通二分类准确率 A/B/C 为 94.81%/94.79%/94.95%。C 满足相对 A 的普通任务准确率容差；既有语义全句损失的配对差为 −0.990 nat，校正区间 [−2.307,+0.282]，上限超过 +0.05 nat 的容差。主实验的综合验收未通过。总体共生成 3,456 个正式终点，各动作和输出维度没有作为独立模型计数。</p>
<figure>{svg}<figcaption>图 1　两个留出机制中，取最小正式初始化编号和最小情节编号，画第一个输出坐标。每个实测点都是一次真实训练干预。虚线为只看 C 终点时，对 A 参考曲线的冻结预测。图示用于查看单条历史，统计结论来自全体配对。</figcaption></figure>
<h2>去掉算法标签后，单独测关于规则的信息</h2>
<p>补充实验另外抽取 12 张连续随机函数。每张函数以动作强度和模型当时对样本的难度为输入，给出动态样本权重；底层单样本损失始终采用交叉熵。在同一初始化、同一情节、同一未见任务下轮换这些函数，所有准备数据和预测器沿用原先冻结版本。6 个全新初始化 × 8 个全新情节 × 12 个规则函数形成每臂 576 条历史。未知函数从指定的平滑随机曲面分布抽取。</p>
<p class="call">在每个配对情节内扣除所有函数共同产生的平均响应后，C 对普通 A 参考响应中“随规则变动的部分”解释了 {100*f['summary']['C/curve_ref']['rule_centered_skill'][0]:.2f}% 的平方变异，三向重抽 95% 区间 [0.32%,6.06%]。相对均匀 B 的去均值 MSE 下降 1.81% [0.23%,3.87%]，相对普通 A 下降 0.91% [−0.41%,2.67%]。这里可以检测到一点跨规则的预测信号，尚不能认定优化语料在普通数据之上稳定增加了这种信息。</p>
<p>另在独立历史上固定题型、正确答案和频数直方图，将每格内的重复次数重新分配给不同样本。C 对共同目标的加权 MSE 在 16 份语料中排名第 7，置换均值与 C 之差为 +0.079，95%区间 [−0.367,+0.489]。E6 中选择具体题目对改善既有语义读数很重要；这里的未来响应目标更换后，该优势没有复现。</p>
<h2>OSD-1　现有观测是否足以预测下一步？</h2>
<p>普通 A 的 3 个时点 × 8 个读数，相对只看 8 个终点读数的 MSE 改善 0.7% [−6.9%,5.0%]；与同样花费 24 次查询的 24 个不同终点探针相比，MSE 改善 −2.9% [−11.4%,5.5%]。主检验没有显示历史观测有独特预测优势。对优化 C，24 个跨时点读数比 8 个终点好 12.2%，但同预算 24 个终点的点估计更好。负预测表现不能单独证明缺失状态。</p>
<p>可验证的特例是带动量的标量二次损失。两条实际更新轨迹精确回到 θ=0，同时留下 +1 和 −1 两种动量。执行相同的第三步后，参数分别为 −0.125 和 +0.125。等先验下，仅看终点的最小平方误差精确为 0.015625，早一步的观测可将这个特例的误差降至零。</p>
<h2>OSD-2 与 OSD-3　主动测量能确认什么结构？</h2>
<p>对 C 在八个全流程未见的动作强度上，按曲线能量归一化的 MSE 为：开发集动作均值 0.534、仅看终点 0.669、实际执行三次干预再线性插值 0.165、用相同三次干预拟合已学字典 0.221。三次干预明显有价值，分段直线已经是有竞争力的基线。新增强度均在原动作区间内，这是数值内插。</p>
<p>OSD-3 的发现队列用五个干预强度，在没有家族编号的情况下，从已知字典留下的残差中提取一个额外曲线形状。换用完全不相交的确认初始化与情节，在普通 A 上，新形状在八个全流程未见动作上比同秩开发字典多降低 0.0180 [0.0072,0.0288] 的归一化 MSE。两半发现队列形状余弦为 0.906。按既定阈值，确认队列的硬筛选 24/24 触发，预条件 0/24 触发，已知家族在新任务上的误报率为 0%。该阳性限于主动接口和所测响应形状，内部损失公式仍有其他相容解释。</p>
<p>C 两半形状的余弦为 0.940，但已知家族在新任务的误报率达 18.8%；在八个新动作上相对同秩字典的改善为 0.0068 [−0.0017,0.0122]。单凭形状稳定或触发率，无法推断优化数据更有助于发现。</p>
<h2>OSD-5　模型能否说出可独立验证的规律？</h2>
<p>三个 Student 共享开发期冻结的 6,004 参数受限语言分支，先对全部匿名终点逐词报告低段和高段的趋势，再在四个新动作强度实际更新并核验。三重留出 C 两段同时正确为 45.3%，无终点信息的问题基线为 50.1%，差 −4.8 个百分点 [−8.9,−1.6]。首条按预定顺序取出的报告为“低段上升，高段上升”，独立干预测得“低段近乎不变，高段下降”。</p>
<p>在另外构造的同终点孪生中，C 对不可辨规律的拒判率为 78.8%，对可辨规律的方向正确率为 90.8%。拒判率区间下界 63.6% 低于预定 75% 门槛。该子任务专门教过何种条件代表歧义，开放式提出新规律仍待验证。</p>
<h2>给下一次数据优化的判据</h2>
<p>固定同一初值、样本、控制和后续批次，只换一条连续学习规则。对各语料统一预测普通参考模型中由这一次替换引起的响应差，再按未见规则重抽，并预设普通能力和语义容差。此轮已经测量了这种去均值目标；把它直接写进下一轮选择样本的损失，可以使减少响应幅度或猜中条件均值都无法单独带来收益。最有说服力的阳性将是，在这个相同目标上稳定胜过普通语料和均匀观察语料。</p>
<h2>复核与使用范围</h2>
<p>所有数值结果在本地小模型上生成。主要数据设计、事后读出和语义接口在正式评测前冻结，正式终点与答案分文件，单终点预测先于揭晓提交。在同一文件系统内执行程序性封存。独立实现用真实标量损失和双精度自动微分重放 288 个终点、2,592 个未来干预，四通道实际响应的最大绝对差为 1.10×10⁻⁶ logit。未重新执行 OpenSysID-1 的远端模型实验。此轮未测有限批次重新抽样的梯度噪声，也未从公开在线服务推断私有训练规则。</p>
<p><a href="observer/protocol.md">主检验与统计协议</a> · <a href="observer/results.json">全部预测指标</a> · <a href="main/数据设计与对照.md">真实训练与语料消融</a> · <a href="function_draws/results.json">随机函数结果</a> · <a href="structure/结果.md">曲线与新结构</a> · <a href="semantic/结果.md">语义与拒判</a> · <a href="audit/replay.json">数值复核</a></p>
<p class="small">控制量显式进入受控动力学辨识，预测状态表示则用给定动作下的未来观测来刻画状态。本实验只取有限的单步干预作检验。<a href="https://arxiv.org/abs/1605.06682">Brunton、Proctor 与 Kutz，SINDYc</a> · <a href="https://proceedings.neurips.cc/paper_files/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html">Littman、Sutton 与 Singh，Predictive Representations of State</a></p>
</main></body></html>"""
    (BASE/"实验简报.html").write_text(html,encoding="utf-8")


if __name__=="__main__":
    main()
