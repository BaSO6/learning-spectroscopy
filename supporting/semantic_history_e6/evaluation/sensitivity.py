"""Post-reveal, fixed-reader sensitivity checks on the frozen 64-step endpoints."""
import itertools
import json

import numpy as np

from keys import ARMS, ROOT, SCHEDULES, load, sha
from score import EDGES, N_BOOT, histories

AXES = ("伙伴距离", "隐藏能量", "类别权重")
METRICS = ("mae", "native_nll")
PAIRS = EDGES + (("C", "E"),)


def cells(group, keys, shape):
    assert sorted(group) == keys
    def grid(field):
        array = np.asarray([group[k][field] for k in keys])
        return array.reshape(*shape, *array.shape[1:])
    y = grid("beta")
    loss = np.abs(grid("pred") - y)
    sign = np.where(y > .5, -1., 1.)
    nll = np.logaddexp(0, sign * grid("high_logodds"))
    return np.stack((loss, nll), axis=-1).mean(axis=2)


def audit():
    groups = histories()
    primary = load(ROOT / "results.json")
    ids = sorted(groups["pre", "A", 64])
    dimensions = [sorted({row[k] for row in ids}) for k in range(3)]
    assert ids == list(itertools.product(*dimensions))
    inits, episodes, variants = dimensions
    shape = tuple(map(len, dimensions))
    assert shape == (8, 16, 8)
    drop = [("init", i) for i in inits] + [("episode", e) for e in episodes]
    result = {}
    for s in SCHEDULES:
        arm = {a: cells(groups[s, a, 64], ids, shape) for a in ARMS}
        # [initialization, episode, pair, semantic axis, metric], positive means lower loss.
        differences = np.stack([arm[b] - arm[a] for a, b in PAIRS], axis=2)
        pairs = {}
        main = differences.mean(axis=(0, 1))
        for j, (a, b) in enumerate(PAIRS):
            key = f"{a}-{b}"
            pairs[key] = {}
            for k, m in enumerate(METRICS):
                avg = float(main[j, :, k].mean())
                if (a, b) in EDGES:
                    assert abs(avg-primary["comparisons"][s][key][m]["value"]) < 1e-11
                pairs[key][m] = dict(overall=avg, axes=main[j, :, k].tolist(),
                                     leave_init=[], leave_episode=[])
        thresholds = np.array([.025, .035])
        gates = []
        for kind, dropped in drop:
            i = [j for j, x in enumerate(inits) if kind != "init" or x != dropped]
            e = [j for j, x in enumerate(episodes) if kind != "episode" or x != dropped]
            arr = differences[np.ix_(i,e)].mean(axis=3)
            ni, ne = arr.shape[:2]
            # Use the same crossed bootstrap family, seed and quantiles as score.py.
            rng = np.random.default_rng(616372)
            wi = rng.multinomial(ni, np.ones(ni)/ni, N_BOOT)
            we = rng.multinomial(ne, np.ones(ne)/ne, N_BOOT)
            w = (wi[:,:,None]*we[:,None,:]).reshape(N_BOOT, -1)/(ni*ne)
            boot = np.einsum("bg,gpm->bpm",w,arr.reshape(ni*ne,len(PAIRS),len(METRICS)),optimize=False)
            assert np.isfinite(boot).all()
            means = arr.mean(axis=(0, 1))
            lower = np.quantile(boot, .05/(4*len(EDGES)), axis=0)
            upper = np.quantile(boot, 1-.05/(4*len(EDGES)), axis=0)
            for j, (a, b) in enumerate(PAIRS):
                for k, m in enumerate(METRICS):
                    pairs[f"{a}-{b}"][m][f"leave_{kind}"].append(dict(dropped=dropped,
                        delta=float(means[j,k]), simultaneous=[float(lower[j,k]),float(upper[j,k])]))
            # Direction for the margin tests is C error minus E error.
            ce_upper = np.quantile(-boot[:, -1, :], 1-.05/3, axis=0)
            gates.append(dict(kind=kind,dropped=dropped,
                              C_over_A_B=bool((lower[:2] > 0).all()),
                              E_over_A_B=bool((lower[2:4] > 0).all()),
                              D_over_controls_both=bool((lower[4:6] > 0).all()),
                              C_E_loss_noninferiority=(ce_upper < thresholds).tolist()))
        result[s] = dict(pairs=pairs, gates=gates)
    return dict(results_sha=sha(ROOT/"results.json"), prediction_sha=sha(ROOT/"predictions.jsonl.gz"),
                axes=AXES, regimes=result, interpretation="Post-reveal, descriptive repeat of pooled tests after dropping one cluster; no new fitting. Per-axis values are point estimates. Intervals retain both cluster dimensions and the original multiplicity adjustment for the 12 primary contrasts per regime. C-E additional descriptive intervals are outside that family.")


def document(result):
    lines = ["# 64 步终点的留一与分轴复核", "",
             "冻结所有预测和读出后，分别去掉 1 个初始化（8 次）或 1 个训练情节（16 次）。保留同一格内全部系数和所有实验组。以下是对原盲测的描述性敏感性检查。在每个子集内独立重抽两种簇 2,400 次，对每种制度原有 12 个比较沿用双侧 Bonferroni 校正。各次删减高度重叠。表中三轴按伙伴距离、隐藏能量、类别权重排列，分轴数字均为点估计。", ""]
    shares = []
    for schedule in SCHEDULES:
        axes = result["regimes"][schedule]["pairs"]["C-B"]["native_nll"]["axes"]
        shares.append(axes[1]/sum(axes))
    lines.extend([
        f"C 对同库均匀问答 B 的语义改善中，隐藏能量轴在事前和混入制度分别占 {shares[0]:.1%} 和 {shares[1]:.1%}，按该轴的 NLL 改善除以三轴改善之和计算。C 相对普通 A 的连续改善主要来自伙伴距离。两项平均改善在每种制度的全部 24 次删减中都通过原来的校正规则。",
        "",
        "直接参数准备 E 在混入制度下的四个比较点估计，每次删减后都保持改善方向。完整双指标双对照门槛在删去一个初始化时通过 0/8 次，在删去一个情节时通过 4/16 次。数字续写的原序—打乱语义差对两种删减均稳定，未准备 Teacher 的语义误差始终更低。",
        ""])
    def leave(rows):
        values = [x["delta"] for x in rows]
        return f"[{min(values):+.4f}, {max(values):+.4f}]"
    for s in SCHEDULES:
        title = "事前数据准备" if s=="pre" else "数据混入早期更新"
        lines.extend([f"## {title}", "", "| 比较 | 改善指标 | 完整数据 | 留一初始化的范围 | 留一情节的范围 | 各轴改善 | 删减后同时区间仍严格为正 |",
                      "|---|---|---:|---|---|---|---:|"])
        rr = result["regimes"][s]
        for a,b in PAIRS:
            pair = f"{a}-{b}"
            for m in METRICS:
                entry = rr["pairs"][pair][m]
                init = entry["leave_init"]; eps=entry["leave_episode"]
                pos = sum(z["simultaneous"][0]>0 for z in init+eps)
                axes = " / ".join(f"{x:+.4f}" for x in entry["axes"])
                gate = f"{pos}/24" if (a,b) in EDGES else "另列差值"
                lines.append(f"| {a} 相对 {b} | {m} | {entry['overall']:+.4f} | {leave(init)} | {leave(eps)} | {axes} | {gate} |")
        lines.append("")
        for flag, title in (("C_over_A_B","C 对 A、B 双指标"),
                            ("E_over_A_B","E 对 A、B 双指标"),
                            ("D_over_controls_both","D 对两个 Teacher 对照双指标")):
            cuts = rr["gates"]
            init = sum(x[flag] for x in cuts if x["kind"]=="init")
            eps = sum(x[flag] for x in cuts if x["kind"]=="episode")
            lines.append(f"- {title}的校正规则在留一初始化时通过 {init}/8 次，在留一情节时通过 {eps}/16 次。")
        lines.append("")
    lines.extend(["各比较均为对照误差减被检验组误差。负数对应被检验组误差较高。原判据、区间和全样本统计保存在 [原评分](results.json) 中。"
                  "本复核程序保存在 [sensitivity.py](sensitivity.py)，每次删减的估计、区间和判定见 [逐项记录](sensitivity.json)。", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    result = audit()
    encoded = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)+"\n"
    for name, data in (("sensitivity.json",encoded),("敏感性复核.md",document(result))):
        path=ROOT/name
        if not path.exists() or path.read_text()!=data:
            path.write_text(data)
    print(sha(ROOT/"sensitivity.json"))
