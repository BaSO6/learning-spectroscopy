"""Generate a compact Chinese report from the two released evaluations."""
import json
from pathlib import Path

P=Path(__file__).resolve().parent


def load(file):
    return json.loads((P/file).read_text())


def ci(m):
    v=m['value'];a,b=m['interval']
    return f"{v:+.4f} [{a:+.4f}, {b:+.4f}]"


def main():
    base=load("results.json")["arms"];fresh=load("fresh-results.json")
    o=["# 响应曲线恢复与新结构验证", "",
       "预定主组 C 用优化的离散数据提前准备，A 为普通数据。下列测量在留出两种训练家族、新任务和新初始化 / 情节上进行。每条曲线含四个真实 logit 变化量，行动表示有符号的训练控制强度。归一化误差按每条曲线的真实能量缩放，设置了由开发集幅度固定的下限。", "",
       "## OSD-2 · 预测未执行的行动","","|准备方式|行动集|轨迹数|仅行动均值误差|只看终点误差|三点折线误差|三点字典误差|终点对均值改善|字典对折线改善|","|---|---|---:|---:|---:|---:|---:|---|---|"]
    for arm in ("C","A"):
        r=base[arm]["curves"]; info=fresh[arm]["curves"]
        for name,vals,e0,e3,n in [
              ("四个对读出器留出点",{k:v["normalized_mse"]["value"] for k,v in r["metrics"].items()},*tuple(r["improvements"][k] for k in ("endpoint","three_point_dictionary")),r["n"]),
              ("八个全流程未见点",{k:v["value"] for k,v in info["normalized_mse"].items()},*tuple(info["improvements"][k] for k in ("endpoint_over_no_endpoint","three_point_dictionary_over_three_point_linear")),info["n"])]:
            k0,k1,k2,k3=[vals[k] for k in ("no_endpoint","endpoint","three_point_linear","three_point_dictionary")]
            o.append(f"|{arm}|{name}|{n}|{k0:.4f}|{k1:.4f}|{k2:.4f}|{k3:.4f}|{ci(e0)}|{ci(e3)}|")
    o+=["","误差越低越好，改善量等于对照误差减去方法误差。仅终点模型使用 8 个公共读数和二阶岭回归，控制输入均值基线使用同一开发数据。三点方案实际克隆同一训练状态并执行 −1、0、1 共三次训练干预。三点折线是相同观测预算的基线。两个预定比较分别采用 97.5% 配对交叉重抽区间。新行动均在 [−1,1] 范围内。","","## OSD-3 · 冻结字典后发现额外响应形状","",
        "|组|未知触发率|已知家族新任务误报|已知家族旧任务误报|原子两半余弦|新原子相对旧双原子改善|相对同秩开发三原子改善|通过全部验收|","|---|---:|---:|---:|---:|---|---|---|"]
    for a in ("C","A"):
        d=base[a]["structure"];v=d["new"]["augmented_improvement"]
        o.append(f"|{a}|{100*d['new']['detected']['value']:.1f}%|{100*d['id_same_task']['detected']['value']:.1f}%|{100*d['id_familiar_tasks']['detected']['value']:.1f}%|{d['atoms']['cos']:.4f}|{ci(v['known_2'])}|{ci(v['known_3'])}|{'通过' if d['all_pass'] else '未通过'}|")
    o+=["","发现队列和确认队列同时隔离初始化与情节。新残差原子在未见两家族混合的发现队列中学得，未知家族编号未交给字典。确认队列仅执行五个行动，独立测量其余行动的真实响应。在 8 个全流程未见行动上的配对改善如下。","",
        "|组|相对旧双原子|相对开发三原子|","|---|---|---|"]
    for a in ("C","A"):
        d=fresh[a]["structure"]["improvements"]
        o.append(f"|{a}|{ci(d['augmented_3_over_known_2'])}|{ci(d['augmented_3_over_known_3'])}|")
    o+=["","五个可见行动本身属于主动接口。两半余弦和 OOD 触发率单独成立，仅说明一种方向可重复或与已知形状不匹配。只有在确认曲线、同秩对照、误报和稳定性共同通过时，才能宣称发现了本实验范围内的额外可预测结构。即使通过，仍须额外证据来描述真实优化器的内部公式。","",
        "[预登记](protocol.md) · [补充未见行动](fresh-protocol.md) · [主评分](results.json) · [八个新增干预结果](fresh-results.json) · [新干预四维原始响应](fresh-interventions.npz) · [拟合复核](verify_fit.py)"]
    structure=base["A"]["structure"]
    counts=[sum(1 for x in structure["confirm_seeds"] for y in structure["confirm_episodes"]) for _ in (2,3)]
    nums=[int(round(structure["per_family"][str(i)]["detected"]["value"]*n)) for i,n in zip((2,3),counts)]
    o+=["","普通 A 组对两类未知过程的响应不同。阈值筛选有 %d/%d 条确认轨迹触发残差阈值，带动量的预条件更新为 %d/%d。不能把总体50%%触发率转述为对每一类机制都有检测力。"%(nums[0],counts[0],nums[1],counts[1]),"", 
        "从确认批中固定选排序首个种子、首个情节和首个公共 logit，以下曲线比较两个机制在同一索引下的实际干预。黑实点为已执行并用于拟合的五个条件，空心点为全流程均未用于开发的八个新条件。该图是个例，统计以表中全部轨迹为准。","", "![两个留出机制的实测与预测响应](curves.svg)"]
    (P/"结果.md").write_text("\n".join(o)+"\n")


if __name__=="__main__":
    main()
