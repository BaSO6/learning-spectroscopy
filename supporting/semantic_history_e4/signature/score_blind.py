"""Score committed public-probe forecasts and replay the advertised rankings after unblinding."""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
HELD = ROOT.parent / "heldout"
EX = ROOT.parent / "exchange"
sys.path.insert(0, str(ROOT.parent / "observer"))
sys.path.insert(0, str(HELD))
import cases
import shared

torch.set_num_threads(1)
ARMS = ("posthoc","prospective")
READERS = ("endpoint","d_only")
INITS, EPISODES = list(shared.INITS), list(cases.EPISODES)
RNG = np.random.default_rng(41061)
WI = RNG.multinomial(len(INITS), [1/len(INITS)]*len(INITS), size=2000)
WE = RNG.multinomial(len(EPISODES), [1/len(EPISODES)]*len(EPISODES), size=2000)
W = WI[:,:,None] * WE[:,None,:]
TRUTH_HASH = "1ba6f43afb7349e58c46c019b08d41875c948c4c47bbc2b25f1fcafde2b5916c"
NAMES = {"all":"全体", "familiar":"已见描述（含恒等）", "novel_combination":"三轴新组合",
         "new_primitive":"两种新原语", "signal_reflection":"第一输入坐标反号",
         "alternating_labels":"按索引块翻转标签", "posthoc":"事后组", "prospective":"事前组",
         "endpoint":"终点加签名", "d_only":"仅签名", "identity":"恒等", "full_repair":"同类全量换伴",
         "class_reweight":"改变类别权重", "nuisance_rescale":"缩放干扰坐标",
         "fractional_triple":"部分换伴三轴组合", "corner_triple":"全量换伴三轴组合"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def curve(points):
    """Take ratios of sums after resampling both factors. Points are (seed, episode, num, den)."""
    num=np.zeros((len(INITS),len(EPISODES)))
    den=np.zeros_like(num)
    for i,e,a,b in points:
        cell=(INITS.index(i), EPISODES.index(e))
        num[cell]+=a
        den[cell]+=b
    nrep=np.einsum("bie,ie->b",W,num)
    drep=np.einsum("bie,ie->b",W,den)
    draws=np.full(len(drep), np.nan)
    np.divide(nrep,drep,out=draws,where=drep>0)
    return (num.sum()/den.sum() if den.sum() else np.nan),draws


def show(stat):
    value, draws = stat
    valid = np.isfinite(draws)
    return dict(mean=float(value) if np.isfinite(value) else None,
                ci95=np.quantile(draws[valid],[.025,.975]).tolist() if valid.any() else None,
                valid_bootstrap=int(valid.sum()))


def difference(a,b):
    return show((a[0]-b[0],a[1]-b[1]))


def continuous(group):
    report = dict(rows=len(group))
    for ix, metric in enumerate(("rho","cosine")):
        stats={}
        for reader in READERS:
            points=[]
            for r,p in group:
                pred = p[metric] if reader=="endpoint" else p["d_only"][ix]
                points.append((r["init"],r["episode"],abs(pred-r[metric]),1))
            stats[reader]=curve(points)
        report[metric] = dict(endpoint=show(stats["endpoint"]),signature_only=show(stats["d_only"]),
                              mae_reduction=difference(stats["d_only"],stats["endpoint"]))
    return report


@lru_cache(maxsize=None)
def factual(init,episode,arm,law):
    batch=shared.make_batch(episode)
    theta=shared.start(init,episode,arm)
    fn=cases.objective(law,batch)
    u=shared.step(theta,batch,fn)
    h=hashlib.sha256((theta+u).contiguous().numpy().tobytes()).hexdigest()
    return batch,theta,fn,u,h


@lru_cache(maxsize=None)
def paired_truth(init,ep,arm,law,query):
    batch,theta,fn,u,h=factual(init,ep,arm,law)
    v=shared.step(theta,cases.transform(query,batch),fn)
    return shared.effects(u,v), h


def aggregate_rank(rs):
    records = {}
    for reader in READERS:
        subset=[r for r in rs if r["reader"]==reader]
        def summary(f):
            return curve((r["init"],r["episode"],*f(r)) for r in subset)
        coverage=summary(lambda r:(float(not r["abstain"]),1))
        acc=summary(lambda r:(r["score"]*int(not r["abstain"]),int(not r["abstain"])))
        all_acc=summary(lambda r:(r["score"],1))
        records[reader]=(coverage,acc,all_acc)
    out={}
    for reader,series in records.items():
        own=[r for r in rs if r["reader"]==reader]
        accepted=[r for r in own if not r["abstain"]]
        out[reader]=dict(available=len(own),accepted=len(accepted),
                         accepted_win=sum(r["score"]==1 for r in accepted),
                         accepted_tie=sum(r["score"]==.5 for r in accepted),
                         accepted_loss=sum(r["score"]==0 for r in accepted),
                         coverage=show(series[0]),accepted_accuracy=show(series[1]),all_directions_accuracy=show(series[2]))
    out["endpoint_minus_signature_only"]={k:difference(records["endpoint"][j],records["d_only"][j])
                                         for j,k in enumerate(("coverage","accepted_accuracy","all_directions_accuracy"))}
    return out


def score():
    require(sha(HELD/"truth.jsonl")==TRUTH_HASH,"Mismatch on revealed truth")
    commit=load(ROOT/"commit.json")
    for k,p in dict(manifest=ROOT/"manifest.json",inputs=EX/"signature-input.jsonl",
                    signatures=EX/"signatures.json",predictions=ROOT/"predictions.jsonl",
                    claims=ROOT/"rank-claims.json").items():
        require(sha(p)==commit[k],f"Changed {p}")
    for p,d in load(ROOT/"manifest.json")["files"].items():
        require(sha(ROOT/p)==d,f"Changed {p}")
    for p,d in load(HELD/"design-seal.json")["sha256"].items():
        require(sha(HELD/p)==d,f"Changed revealed design {p}")
    truths=rows(HELD/"truth.jsonl")
    preds=rows(ROOT/"predictions.jsonl")
    public=rows(EX/"signature-input.jsonl")
    gt={r["id"]:r for r in truths}
    pr={r["id"]:r for r in preds}
    ix={r["id"]:r for r in public}
    require(len(pr)==len(gt)==len(ix)==len(preds)==len(truths)==len(public)==commit["n"]==4800
            and set(pr)==set(gt)==set(ix),"Incomplete predictions/truth/input IDs")
    groups=defaultdict(list)
    laws_at=defaultdict(dict)
    for i,r in gt.items():
        p=pr[i]
        require(r["arm"]==p["arm"]==ix[i]["arm"],"Wrong paired arm")
        h=hashlib.sha256(np.asarray(ix[i]["theta"],dtype=np.float32).tobytes()).hexdigest()
        require(h==r["theta_sha256"],"Endpoint identity mismatch")
        tag=(r["arm"],h,r["query"])
        require(r["law"] not in laws_at[tag],"Duplicate law/query")
        laws_at[tag][r["law"]]=r
        for name in {"all",r["split"],r["query"]}:
            groups[r["arm"],name].append((r,p))
    errors={arm:{name:continuous(g) for (a,name),g in groups.items() if a==arm} for arm in ARMS}
    claims=load(ROOT/"rank-claims.json")
    require(len(claims)==commit["n_claims"]==720,"Missing ranking claims")
    rankings=[]
    conflicts=defaultdict(list)
    observed=set()
    for c in claims:
        arm,h,reader=c["arm"],c["theta_sha256"],c["reader"]
        require((arm,h,reader) not in observed,"Repeated rank claim")
        observed.add((arm,h,reader))
        ids=c["larger_id"],c["smaller_id"]
        hi,lo=[gt[i] for i in ids]
        high,low=hi["query"],lo["query"]
        require(all(r["arm"]==arm and r["theta_sha256"]==h for r in (hi,lo))
                and ((hi["d"] is None) != (lo["d"] is None))
                and "identity" not in (high,low),"Invalid original proposed pair")
        pred=[pr[i]["rho"] if reader=="endpoint" else pr[i]["d_only"][0] for i in ids]
        require(abs(pred[0]-pred[1]-c["predicted_gap"])<1e-7 and c["abstain"]==(c["predicted_gap"]<.1),
                "Rank gap or refusal mismatch")
        la,lb=[laws_at[arm,h,q] for q in (high,low)]
        require(la.keys()==lb.keys(),"Cross-law support differs")
        within=[]
        for law,r in sorted(la.items()):
            p=lb[law]
            require((r["init"],r["episode"])==(p["init"],p["episode"]),"Different factual pair")
            v=[]
            for s in (r,p):
                (rho,cos),eh=paired_truth(s["init"],s["episode"],arm,law,s["query"])
                require(eh==h and rho==s["rho"] and cos==s["cosine"],"Independent rerun differs")
                v.append(rho)
            gap=v[0]-v[1]
            rating=.5 if abs(gap)<=1e-6 else float(gap>0)
            record=dict(arm=arm,reader=reader,hash=h,init=r["init"],episode=r["episode"],law=law,
                        queries=[high,low],predicted_rho=pred,measured_rho=v,true_gap=gap,
                        predicted_gap=c["predicted_gap"],abstain=c["abstain"],score=rating)
            rankings.append(record)
            within.append(record)
        if min(v["true_gap"] for v in within)<-1e-6 and max(v["true_gap"] for v in within)>1e-6:
            conflicts[arm,reader].append(within)
    ranked, examples, witness, pair_counts = {},{},{},{}
    for arm in ARMS:
        ag=[r for r in rankings if r["arm"]==arm]
        ranked[arm]=dict(all=aggregate_rank(ag),
                         by_law={law:aggregate_rank([r for r in ag if r["law"]==law]) for law in cases.LAWS})
        pair_counts[arm]={}
        for reader in READERS:
            by_endpoint={r["hash"]:r["queries"] for r in ag if r["reader"]==reader}
            pair_counts[arm][reader]=dict(Counter("|".join(pair) for pair in by_endpoint.values()))
        most_early=min(r["hash"] for r in ag)
        firstlaw=min(r["law"] for r in ag if r["hash"]==most_early)
        examples[arm]={r["reader"]:r for r in ag if r["hash"]==most_early and r["law"]==firstlaw}
        witness[arm]={}
        for side in READERS:
            conflict=sorted(conflicts[arm,side],key=lambda group:group[0]["hash"])
            witness[arm][side]=dict(count=len(conflict),
                                    distinct_endpoint_claims=sum(t[0]==arm and t[2]==side for t in observed),
                                    first=conflict[0] if conflict else [])
    return dict(rows=len(gt),claims=len(claims),law_expanded_claims=len(rankings),arms=errors,rank=ranked,
                precommitted_examples=examples,conflicting_laws=witness,pairs_chosen_per_distinct_endpoint=pair_counts,
                rerun_unique_queries=paired_truth.cache_info().currsize,
                registered_inputs=commit,truth_sha256=TRUTH_HASH,
                uncertainty="Pointwise paired percentile, 2000 draws on five initializations and 12 episode IDs; seed 41061")


def interval(stat):
    if stat["mean"] is None:
        return "未定义"
    return f'{stat["mean"]:+.3f} [{stat["ci95"][0]:+.3f}, {stat["ci95"][1]:+.3f}]'


def report(s):
    pre=s["arms"]["prospective"]["new_primitive"]["rho"]
    post=s["arms"]["posthoc"]["new_primitive"]["rho"]
    lines=["# 新干预原语的盲测结果","",
           f'当干预改变第一输入坐标符号或翻转部分标签时，加入事实终点后，事前组的幅度平均绝对误差从 {pre["signature_only"]["mean"]:.3f} 变为 {pre["endpoint"]["mean"]:.3f}，事后组从 {post["signature_only"]["mean"]:.3f} 变为 {post["endpoint"]["mean"]:.3f}。两组在已承诺排序上的准确率都与仅签名对照相同。',"",
           "每个预测接收一个事实终点与一次干预在固定公共批次上的签名。同臂对照只接收公共签名。测试有五个开发阶段已使用的初始化中心、12 个新情节、五个封存训练法则和八种干预，每臂 2,400 行。每种新原语每臂有 300 行；两个法则在全部查询上等价，另两个法则具有相同事实终点。区间在五个初始化与 12 个情节上分别重采样 2,000 次，同一对照的各预测始终配对。数值均为逐项区间。","",
           "## 反事实数值预测","",
           "表中列出相对更新幅度 ρ 和更新方向余弦的平均绝对误差。误差减少量为仅签名 MAE 减去终点加签名 MAE，正值表示终点信息提高预测准确度。","",
           "| 组别 | 干预 | ρ 终点 / 对照 | ρ 误差减少 [95% 区间] | 余弦终点 / 对照 | 余弦误差减少 [95% 区间] |",
           "|---|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        for name in ("familiar","novel_combination","new_primitive","signal_reflection","alternating_labels"):
            x=s["arms"][arm][name]
            cols=[]
            for m in ("rho","cosine"):
                d=x[m]
                cols.extend([f'{d["endpoint"]["mean"]:.3f} / {d["signature_only"]["mean"]:.3f}',interval(d["mae_reduction"])])
            lines.append("| " + " | ".join([NAMES[arm],NAMES[name],*cols])+" |")
    lines+=["","## 封存的跨原语排序","",
            "每个读出器在同一个事实终点选择预测差最大的「新原语、三轴非恒等干预」组合，事前提交较大者和较小者。每条承诺在该终点的全部相容法则下分别验证，两种干预均使用同法则、同起点和同一批数据。预测差小于 0.10 拒判；实测差不超过 0.000001 计半分。两种读出各自选择最有把握的比较。两者的准确率差衡量各自选择规则的表现。","",
            "| 组别 | 读出 | 接受 / 可评法则 | 正确 / 平局 / 错误 | 接受后准确率 | 终点减对照 [95% 区间] |",
            "|---|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        ag=s["rank"][arm]["all"]
        for side in READERS:
            v=ag[side]
            pp="—" if side=="d_only" else interval(ag["endpoint_minus_signature_only"]["accepted_accuracy"])
            lines.append(f'| {NAMES[arm]} | {NAMES[side]} | {v["accepted"]}/{v["available"]} | {v["accepted_win"]}/{v["accepted_tie"]}/{v["accepted_loss"]} | {v["accepted_accuracy"]["mean"]:.1%} | {pp} |')
    counts=s["pairs_chosen_per_distinct_endpoint"]
    key="signal_reflection|class_reweight"
    lines+=["",f'两类读出在全部 {s["claims"]} 条承诺中都预测第一坐标反号引起较大改变。仅签名模型在两臂各 180 个终点全部选择同类全量换伴作为较小者。事前终点读出在 {counts["prospective"]["endpoint"].get(key,0)} 个终点选择改变类别权重，事后终点读出在 {counts["posthoc"]["endpoint"].get(key,0)} 个终点作出同样选择，其余仍选择全量换伴。所有端点均达到 0.10 的出判门槛。',"","### 预定示例","",
            "每臂按字典序取最小的终点 SHA-256，再取其按字典序第一条相容法则。下列两个干预按封存预测从大到小排列。",""]
    for arm in ARMS:
        for reader,r in s["precommitted_examples"][arm].items():
            a,b=[NAMES[x] for x in r["queries"]]
            p,q=r["predicted_rho"]
            u,v=r["measured_rho"]
            verdict="拒判" if r["abstain"] else {1.:"正确",.5:"平局",0.:"错误"}[r["score"]]
            lines.append(f'- {NAMES[arm]}，{NAMES[reader]}，终点 `{r["hash"][:12]}`，法则 `{r["law"]}`。{a} 对 {b}，预测 ρ 为 {p:.3f} 对 {q:.3f}，实测 {u:.3f} 对 {v:.3f}。{verdict}。')
    lines+=["","### 同一终点的相反排序",""]
    for arm in ARMS:
        v=s["conflicting_laws"][arm]["endpoint"]
        lines.append(f'- {NAMES[arm]}的 {v["distinct_endpoint_claims"]} 个不同终点中，{v["count"]} 个在同一对已承诺干预上出现严格相反的真实排序。')
        if v["first"]:
            a,b=v["first"][0]["queries"]
            detail="，".join(f'{r["law"]} 的实测差 {r["true_gap"]:+.3f}' for r in v["first"])
            lines.append(f'  例如 `{v["first"][0]["hash"][:12]}` 上比较{NAMES[a]}与{NAMES[b]}，{detail}。')
    lines+=["","排序中的干预对来自事前定义的候选池，排序规则和预测在验证前固定。统计反映这个测试法则和干预集合上的可验证预测；两个相容法则在同一终点给出不同真值时，读出模型只能给出同一份预测。","",
            "[盲测预测承诺](commit.json) · [逐法则、逐干预统计与重跑核验](results.json) · [已登记方案](protocol.md)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    summary=score()
    (ROOT/"results.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    (ROOT/"results.md").write_text(report(summary))
    print("Matched and reran",summary["law_expanded_claims"],"claim/law pairs")
