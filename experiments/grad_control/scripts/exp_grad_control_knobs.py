"""4-Knob Real-LLM Gradient Control Benchmark:
Tests all 4 analytical gradient-control knobs on semantically equivalent math solutions
(identical problem (18+7)-5=20, identical true math steps, identical final answer 20!):
  Knob 1 (Surprisal 1-p_t):        Common phrasing vs rare/literary phrasing (same semantics)
  Knob 2 (Attention Variance):     Sharp single-step context vs competing-distractor context
  Knob 3 (RoPE / Clause Order):    Permuting semantically equivalent clauses & relative distance (t-j)
  Knob 4 (Multi-Position Repeat):  Stating the key step once vs restating/verifying it 2x or 3x

Measures separately on W_Q, W_K, W_V, W_O, MLP, and FULL layer:
  - Amplitude ratio ||g(y2)|| / ||g(y1)||
  - Direction cosine cos(g(y1), g(y2))  (high cos + large ratio = clean amplitude scaling; low cos = clean rotation!)
  - Surprisal law correlation r(||g||, mean(1-p_t)) across 12 equivalent paraphrases
  - On Ouro-1.4B: full Loop r=1..4 composite rotation T_r profile!
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

PROMPT = "Compute (18 + 7) - 5.\n"
BASE_Y = "18 + 7 = 25, 25 - 5 = 20. Answer: 20"

# All completions are 100% semantically equivalent: (18+7)=25, 25-5=20, Answer=20!
KNOB_SETS = {
    "knob1_surprisal": [
        ("common_high_p",   "18 + 7 = 25, 25 - 5 = 20. Answer: 20"),
        ("moderate_p",      "Adding 18 and 7 gives 25; subtracting 5 yields 20. Answer: 20"),
        ("rare_literary_p", "Combining eighteen with seven produces twenty-five; deducting five leaves twenty. Answer: 20"),
        ("rare_symbolic_p", "Sum(18,7)->25; Diff(25,5)->20; Result=>20. Answer: 20"),
    ],
    "knob2_attn_variance": [
        ("sharp_direct",    "18 + 7 = 25, 25 - 5 = 20. Answer: 20"),
        ("mild_competing",  "Note: 10+5=15 is unrelated. Now 18 + 7 = 25, 25 - 5 = 20. Answer: 20"),
        ("multi_competing", "Reference table: 12+3=15, 14+6=20, 19+2=21. For our task: 18 + 7 = 25, 25 - 5 = 20. Answer: 20"),
    ],
    "knob3_rope_order": [
        ("order_fwd",       "First 18 + 7 = 25, then 25 - 5 = 20. Answer: 20"),
        ("order_rev_clause","We get 20 because 25 - 5 = 20 after computing 18 + 7 = 25. Answer: 20"),
        ("order_dist_pad",  "First 18 + 7 = 25. Keeping this intermediate value carefully in mind for the next arithmetic step, we compute 25 - 5 = 20. Answer: 20"),
        ("order_swap_add",  "First 7 + 18 = 25, then -5 + 25 = 20. Answer: 20"),
    ],
    "knob4_repeat_cite": [
        ("cite_1x",         "18 + 7 = 25, 25 - 5 = 20. Answer: 20"),
        ("cite_2x",         "18 + 7 = 25, 25 - 5 = 20. Confirming: 18 + 7 = 25, 25 - 5 = 20. Answer: 20"),
        ("cite_3x",         "18 + 7 = 25, 25 - 5 = 20. Check 1: 18 + 7 = 25, 25 - 5 = 20. Check 2: 18 + 7 = 25, 25 - 5 = 20. Answer: 20"),
    ],
}

# 12 equivalent paraphrases for testing exact Surprisal Law: ||g|| vs sum/mean(1-p_t)
SURPRISAL_12 = [
    "18 + 7 = 25, 25 - 5 = 20. Answer: 20",
    "18 + 7 = 25. 25 - 5 = 20. Answer: 20",
    "Step 1: 18 + 7 = 25. Step 2: 25 - 5 = 20. Answer: 20",
    "First, 18 + 7 = 25. Next, 25 - 5 = 20. Answer: 20",
    "Adding 18 and 7 gives 25, then minus 5 is 20. Answer: 20",
    "18 plus 7 equals 25, and 25 minus 5 equals 20. Answer: 20",
    "The sum of 18 and 7 is 25; subtracting 5 gives 20. Answer: 20",
    "Compute 18+7->25, then 25-5->20. Answer: 20",
    "Eighteen plus seven is twenty-five; minus five is twenty. Answer: 20",
    "Summing 18 with 7 yields 25; deducting 5 leaves 20. Answer: 20",
    "Value A = 18+7 = 25; Value B = A-5 = 20. Answer: 20",
    "Total(18,7)=25 => Reduce(25,5)=20. Answer: 20",
]


def get_layer_param_groups(layer):
    groups = {"q": [], "k": [], "v": [], "o": [], "mlp": []}
    for name, p in layer.named_parameters():
        p.requires_grad_(True)
        if "q_proj" in name:
            groups["q"].append(p)
        elif "k_proj" in name:
            groups["k"].append(p)
        elif "v_proj" in name:
            groups["v"].append(p)
        elif "o_proj" in name:
            groups["o"].append(p)
        elif "mlp" in name:
            groups["mlp"].append(p)
    all_p = [p for ps in groups.values() for p in ps]
    return groups, all_p


def grad_by_group(scalar, groups, retain=False):
    all_p = [p for ps in groups.values() for p in ps]
    gs = torch.autograd.grad(scalar, all_p, retain_graph=retain, allow_unused=True)
    out = {}
    idx = 0
    full = []
    for gname, ps in groups.items():
        vecs = []
        for p in ps:
            g = gs[idx]; idx += 1
            vecs.append((torch.zeros_like(p) if g is None else g.detach()).reshape(-1))
        v = torch.cat(vecs)
        out[gname] = v
        full.append(v)
    out["all"] = torch.cat(full)
    return out


def seq_stats_qwen(model, tok, prompt, comp, groups):
    p_ids = tok(prompt, return_tensors="pt").to(DEVICE)["input_ids"]
    f_ids = tok(prompt + comp, return_tensors="pt").to(DEVICE)["input_ids"]
    plen = p_ids.shape[1]
    lg = model(input_ids=f_ids, use_cache=False).logits[0, plen - 1 : -1, :]
    tgt = f_ids[0, plen:]
    probs = lg.softmax(-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    lps = lg.log_softmax(-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    # Use SUM log-prob (exact RL trajectory log-prob sum_t log p(y_t|x,<t)) AND also track mean(1-p_t) & sum(1-p_t)
    lp_sum = lps.sum()
    lp_mean = lps.mean()
    g_sum = grad_by_group(lp_sum, groups, retain=True)
    g_mean = grad_by_group(lp_mean, groups, retain=False)
    return {
        "n_tok": int(tgt.numel()),
        "mean_1_minus_p": float((1.0 - probs).mean().detach()),
        "sum_1_minus_p": float((1.0 - probs).sum().detach()),
        "nll_mean": float((-lps).mean().detach()),
        "g_sum": g_sum,
        "g_mean": g_mean,
    }


def seq_stats_ouro(model, tok, prompt, comp, groups):
    p_ids = tok(prompt, return_tensors="pt").to(DEVICE)["input_ids"]
    f_ids = tok(prompt + comp, return_tensors="pt").to(DEVICE)["input_ids"]
    plen = p_ids.shape[1]
    m = model.model
    x = m.embed_tokens(f_ids)
    B, T, _ = x.shape
    pos_emb = m.rotary_emb(x, torch.arange(T, device=x.device)[None, :].expand(B, T))
    h = x
    tgt = f_ids[0, plen:]
    g_sum_loops, g_mean_loops = [], []
    probs_fin, lps_fin = None, None
    for r in range(4):
        for layer in m.layers:
            out = layer(h, position_embeddings=pos_emb, use_cache=False)
            h = out[0] if isinstance(out, tuple) else out
        lg = model.lm_head(m.norm(h))[0, plen - 1 : -1, :]
        lps = lg.log_softmax(-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        g_sum_loops.append(grad_by_group(lps.sum(), groups, retain=True))
        g_mean_loops.append(grad_by_group(lps.mean(), groups, retain=(r < 3)))
        if r == 3:
            probs_fin = lg.softmax(-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            lps_fin = lps
    return {
        "n_tok": int(tgt.numel()),
        "mean_1_minus_p": float((1.0 - probs_fin).mean().detach()),
        "sum_1_minus_p": float((1.0 - probs_fin).sum().detach()),
        "nll_mean": float((-lps_fin).mean().detach()),
        "g_sum": g_sum_loops[3],
        "g_mean": g_mean_loops[3],
        "g_sum_loops": g_sum_loops,
        "g_mean_loops": g_mean_loops,
    }


def compare_pair(g1, g2):
    out = {}
    for k in ("all", "q", "k", "v", "o", "mlp"):
        n1 = float(g1[k].norm())
        n2 = float(g2[k].norm())
        cos = float(torch.dot(g1[k], g2[k]) / max(1e-12, n1 * n2))
        out[k] = {"ratio": round(n2 / max(1e-12, n1), 3), "cos": round(cos, 4)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen", "ouro"], required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()

    if args.model == "qwen":
        mdir = "/dev/shm/fish_models/Qwen2.5-1.5B"
        tok = AutoTokenizer.from_pretrained(mdir)
        model = AutoModelForCausalLM.from_pretrained(mdir, torch_dtype=torch.float32).to(DEVICE)
        layer = model.model.layers[-1]
        stat_fn = seq_stats_qwen
    else:
        mdir = "/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B"
        tok = AutoTokenizer.from_pretrained(mdir, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(mdir, torch_dtype=torch.float32, trust_remote_code=True).to(DEVICE)
        layer = model.model.layers[-1]
        stat_fn = seq_stats_ouro

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    groups, _ = get_layer_param_groups(layer)

    # 1. Measure all 4 knobs (both SUM log-prob = true RL gradient, and MEAN log-prob = length-normalized)
    knob_res = {}
    for kname, pairs in KNOB_SETS.items():
        stats = [stat_fn(model, tok, PROMPT, txt, groups) for _, txt in pairs]
        base_st = stats[0]
        rows = []
        for idx in range(1, len(pairs)):
            label = pairs[idx][0]
            cmp_sum = compare_pair(base_st["g_sum"], stats[idx]["g_sum"])
            cmp_mean = compare_pair(base_st["g_mean"], stats[idx]["g_mean"])
            row = {
                "variant": label,
                "n_tok_ratio": round(stats[idx]["n_tok"] / base_st["n_tok"], 3),
                "surprisal_mean_ratio": round(stats[idx]["mean_1_minus_p"] / max(1e-8, base_st["mean_1_minus_p"]), 3),
                "surprisal_sum_ratio": round(stats[idx]["sum_1_minus_p"] / max(1e-8, base_st["sum_1_minus_p"]), 3),
                "sum_logp_grad": cmp_sum,
                "mean_logp_grad": cmp_mean,
            }
            if args.model == "ouro":
                row["by_loop_sum_all"] = [
                    compare_pair(base_st["g_sum_loops"][r], stats[idx]["g_sum_loops"][r])["all"] for r in range(4)
                ]
            rows.append(row)
            print(
                f"[{args.model.upper()} | {kname:19s} | {label:15s}] "
                f"SUM: ratio={cmp_sum['all']['ratio']:.2f}x cos={cmp_sum['all']['cos']:.3f} "
                f"(Q:{cmp_sum['q']['ratio']:.2f}x/{cmp_sum['q']['cos']:.2f} V:{cmp_sum['v']['ratio']:.2f}x/{cmp_sum['v']['cos']:.2f}) | "
                f"MEAN: ratio={cmp_mean['all']['ratio']:.2f}x cos={cmp_mean['all']['cos']:.3f}",
                flush=True,
            )
        knob_res[kname] = rows

    # 2. Surprisal Law correlation across 12 equivalent paraphrases
    s12 = [stat_fn(model, tok, PROMPT, txt, groups) for txt in SURPRISAL_12]
    g_sum_norms = np.array([float(st["g_sum"]["all"].norm()) for st in s12])
    g_mean_norms = np.array([float(st["g_mean"]["all"].norm()) for st in s12])
    surp_sum = np.array([st["sum_1_minus_p"] for st in s12])
    surp_mean = np.array([st["mean_1_minus_p"] for st in s12])
    r_sum = float(np.corrcoef(g_sum_norms, surp_sum)[0, 1])
    r_mean = float(np.corrcoef(g_mean_norms, surp_mean)[0, 1])

    # Pairwise gradient cosine matrix across 12 equivalent paraphrases
    G12 = torch.stack([st["g_sum"]["all"] for st in s12])
    G12n = G12 / G12.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    C12 = (G12n @ G12n.T).cpu().numpy()
    np.fill_diagonal(C12, np.nan)
    surp_law = {
        "r_sum_grad_vs_sum_1mp": round(r_sum, 4),
        "r_mean_grad_vs_mean_1mp": round(r_mean, 4),
        "norm_range_sum_max_over_min": round(float(g_sum_norms.max() / g_sum_norms.min()), 2),
        "norm_range_mean_max_over_min": round(float(g_mean_norms.max() / g_mean_norms.min()), 2),
        "paraphrase12_mean_cos": round(float(np.nanmean(C12)), 4),
        "paraphrase12_min_cos": round(float(np.nanmin(C12)), 4),
    }
    print(f"[{args.model.upper()} | Surprisal Law 12 paraphrases] {json.dumps(surp_law)}", flush=True)

    out = {"elapsed_s": round(time.time() - t0, 1), "model": args.model, "knobs": knob_res, "surprisal_law_12": surp_law}
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"GRAD_CONTROL_{args.model.upper()}_COMPLETE elapsed={out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
