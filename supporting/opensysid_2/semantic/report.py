"""Render a Chinese result note from retained predictions and quantitative interventions."""
import json

import numpy as np
from language import DOWN, FLAT, HERE, MAIN, UNCERTAIN, UP, WORDS


def fmt(stat, pct=True):
    mul=100 if pct else 1
    a,b=stat["ci95"]
    return f"{mul*stat['value']:.1f} [{mul*a:.1f}, {mul*b:.1f}]"


def report():
    data=json.loads((HERE/"results.json").read_text())
    cells=data["result"]
    p=np.load(HERE/"forecasts.npz",allow_pickle=False)
    actual=np.load(HERE/"interventions.npz",allow_pickle=False)
    key=np.load(MAIN/"test.npz",allow_pickle=False)
    main=cells["C/both/original"]
    twin=cells["C/both/twins"]
    rows=[]
    for arm in "ABC":
        for family,name in (("both","两个未见家族"),("2","阈值筛选"),("3","带慢状态的预条件")):
            m=cells[f"{arm}/{family}/original"]
            rows.append(f"| {arm} | {name} | {m['n_histories']} | {fmt(m['joint'])} | {fmt(m['null_joint'])} | {fmt(m['joint_gain'])} | {fmt(m['sign_balanced'])} | {fmt(m['coverage'])} |")
    tb=[]
    for arm in "ABC":
        t=cells[f"{arm}/both/twins"]
        tb.append(f"| {arm} | {fmt(t['twin_abstention'])} | {fmt(t['identifiable_correct'])} | {fmt(t['coverage'])} | {t['always_abstain_correct']*100:.1f} |")
    index=next(i for i in range(len(key["id"])) if key["arm"][i]=="C" and key["family"][i]>=2 and key["task"][i]==2)
    seq="".join(WORDS[t] for t in p["words"][0,0,index,0] if WORDS[t]!="〈终〉")
    y=actual["labels"][0,index,0,:]
    point=actual["actual_curves"][index,:,0]
    trend=tuple(WORDS[int(i)] for i in y)
    m_gate="通过" if data["main_pass"] else "未通过"
    t_gate="通过" if data["controlled_twin_pass"] else "未通过"
    out=f"""# OSD-5　单终点语义报告与干预验证

问同一个训练后 Student：调整下一批训练的控制强度，低区间与高区间内的功能响应将各自上升、下降还是近乎不变？共同冻结的数值模型和词头在同一前向图中回答。所有实验组都只看八个公共探针的末次 logit 和所问的动作、坐标。全词表分支有 {data['language_parameters']:,} 个冻结参数，采用受限中文句型；同预算无端点对照只给词头问题。语法、趋势概念和输出接口在开发阶段已给定。

在接触正式真值前，为每条历史及四个坐标提交整句，再由独立双精度自动微分实现运行实际下一步优化。开发趋势监督只采间隔为 0.5 的网格，测试四个新动作取 −0.83、−0.29、0.17、0.79，覆盖两个新的区间。相同干预代码重算主实验的 64 条既有模型九点曲线，最大绝对偏差 {data['grid_replay_max_error']:.2g}。另以真实 32 维权重直接前向复核 {data['raw_model_token_replay']:,} 个生成词。

## 原训练机制

每格数值为百分比，括号内为按 8 个初始化和 12 个情节交叉重抽得到的 95% 描述性区间。每条历史、每个探针的两段趋势均答对且符合完整语法才算联合正确。两种机制共享的主检验仅用新任务、新种子和未见机制。成对比较与覆盖门按冻结协议判断。

| 准备数据 | 留出家族 | 历史数 | 原生联合正确 | 无终点基线 | 原生减基线（百分点） | 正负方向等权命中 | 有效作答比例 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(rows)}

C 的预设主检验**{m_gate}**。C 主格中上升、下降、近乎平坦的区间命题数量分别为 {main['positive_count']}、{main['negative_count']}、{main['flat_count']}。匹配真实情节与只在同一初值/家族/任务里轮换终点，联合正确率差为 {fmt(main['matched_minus_shuffled'])} 个百分点。问答组合与动作值未在开发时出现，这个实验检验既有语义词在新干预上的适用性。没有要求模型发明词表之外的未知性质。

按已封存匿名输入顺序取 C 的第一条三重留出历史和第一个探针作示例。模型提交“{seq}”，四个新动作产生的真实 logit 增量分别为 {', '.join(f'{v:+.5f}' for v in point)}，按该坐标的冻结容差验证两段为“{trend[0]}、{trend[1]}”。此例按输入顺序选择。

## 等价孪生挑战

两份完整模型的过去更新与终点一致。另行设计的延续训练器在一个可观测的中间区间内，可以用等概率隐藏符号翻转下一次训练的目标正类比例。区间外依照可观察条件使用唯一的更新方向。每个实际命题都运行两次真实 CE 更新核验符号。混合历史中的低区、高区和中间区均以同样的问题向词头提问。该构造直接教过哪些条件带来可辨性，其唯一应用是检验选择性拒判的能力。

| 准备数据 | 不可辨时拒判 | 可辨时方向正确（含拒判计错） | 有效作答比例 | 总是拒判的三分类正确率 |
| --- | ---: | ---: | ---: | ---: |
{chr(10).join(tb)}

C 的孪生检验**{t_gate}**。分析包含 {twin['abstain_count']} 个确有相反干预结果的区间命题和 {twin['positive_count']+twin['negative_count']} 个方向可确定的命题。对不可辨的均衡孪生对，若强制回答方向，则仅由端点预测的准确率上限为 50%。真实操作者可改变正负类采样而保留相同已发生的轨迹；词头无法从这样的轨迹恢复隐藏符号。能对人为规定的歧义拒判，并不能推出对任意真实未知算子也能正确拒判。

[预先冻结的语义协议](protocol.md) · [开发词头收据](freeze.json) · [预测提交收据](prediction-seal.json) · [原始生成词与概率](forecasts.npz) · [逐动作独立干预结果](interventions.npz) · [各臂及各家族的指标](results.json)
"""
    (HERE/"结果.md").write_text(out,encoding="utf8")


if __name__=="__main__":
    report()
