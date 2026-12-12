"""One-step full shared output-projection AdamW in Ouro, with predictions frozen before both updates."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


PROMPT = "Compute (18 + 7) - 5.\n"
BASE = "18 + 7 = 25, 25 - 5 = 20."
AX = (1.5, 0.5, 1.5)
AY = (1.5, 1.5, 0.5)
ORIGINAL = (BASE + " Answer: 20", "18 + 7 = 24, 24 - 5 = 20. Answer: 20",
            "7 - 5 = 2, 18 + 2 = 20. Answer: 20")
REWRITES = (
    BASE + " Confirming: " + BASE + " Answer: 20",
    BASE + " Check 1: " + BASE + " Check 2: " + BASE + " Answer: 20")
PROBES = (BASE + " Answer: 20", "18 + 7 = 25, 25 - 5 = 19. Answer: 19",
          "18 + 7 = 24, 24 - 5 = 20. Answer: 20",
          "First add 18 and 7 to get 25, then subtract 5 to get 20. Answer: 20")


def save(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(4133)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    lr, wd, eps = 1e-5, 0.1, 1e-8
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    net = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32,
                                               trust_remote_code=True, local_files_only=True).cuda().eval()
    net.requires_grad_(False)
    param = net.model.layers[-1].self_attn.o_proj.weight
    param.requires_grad_(True)
    w0 = param.detach().clone()
    prefix = tok(PROMPT, return_tensors="pt").input_ids.cuda()

    def scores(text):
        ids = tok(PROMPT + text, return_tensors="pt").input_ids.cuda()
        length = prefix.shape[1]
        assert torch.equal(ids[:, :length], prefix)
        states = net.model(input_ids=ids, use_cache=False)[1]
        next_ids = ids[:, length:].unsqueeze(-1)
        return torch.stack([net.lm_head(h[:, length-1:-1]).log_softmax(-1).gather(-1, next_ids).sum()
                            for h in states])

    def gradient(loss, retain=False):
        return torch.autograd.grad(loss, param, retain_graph=retain)[0].detach().flatten()

    def measure():
        with torch.no_grad():
            return torch.cat([scores(p) for p in PROBES]).double()

    def weighted(g, a):
        return sum(v * x for v, x in zip(a, g))

    def step(g):
        return lr * (g.double() / (g.double().abs() + eps) - wd * w0.flatten().double())

    original_g = [gradient(scores(s)[-1]) for s in ORIGINAL]
    q0x, q0y = weighted(original_g, AX), weighted(original_g, AY)
    J = []
    for probe in PROBES:
        s = scores(probe)
        J.extend(gradient(s[r], retain=(r < 3)) for r in range(4))
    J = torch.stack(J).double()
    initial = measure()
    c_norms = torch.linalg.vector_norm(J, dim=0)
    best = None
    summaries = []
    # Optional more restrictive reader uses the candidate pair's predicted dense nuisance vector.
    # Its performance is conditional on that candidate pair; the primary reader removes only three coordinates.
    for ri, text in enumerate(REWRITES):
        gr = [gradient(scores(text)[-1])] + original_g[1:]
        qx, qy = weighted(gr, AX), weighted(gr, AY)
        d = step(qx) - step(qy)
        fullpred = J @ d
        margin = torch.minimum(torch.minimum(-q0x, -q0y), torch.minimum(qx, -qy))
        eligible = ((margin > 1e-6) & (c_norms > 1e-6)).nonzero().flatten()
        summaries.append({"rewrite":ri, "eligible":int(eligible.numel())})
        if eligible.numel() < 4:
            continue
        # Search a predeclared 256-coordinate shortlist using only base-state forward/backward.
        rank = margin[eligible].double() * c_norms[eligible]
        short = eligible[torch.topk(rank, min(256, len(rank))).indices]
        confs = torch.topk(d.abs() * c_norms, 4).indices.tolist()
        for j in short.tolist():
            conf = [k for k in confs if k != j][:3]
            c = J[:, j]
            B = J[:, conf]
            cp = c - B @ (torch.linalg.pinv(B) @ c)
            if float(cp.norm()) < 1e-8:
                continue
            v = cp / cp.square().sum()
            dj = float(d[j])
            pred = float(v @ fullpred)
            # Prefer correct sign and near-unit recovery, without seeing either actual endpoint.
            score = (pred > 0, -abs(pred/dj - 1), float(margin[j]))
            if best is None or score > best[0]:
                best = (score, ri, j, conf, v.clone(), d.clone(), fullpred.clone(), margin[j].item(),
                        [float(x[j]) for x in (q0x,q0y,qx,qy)], float(cp.norm()/c.norm()))
    if best is None:
        save(out/"prediction.json", {"eligible":summaries,"outcome":"no candidate qualified"})
        return
    _, ri, j, conf, v, d, fullpred, margin, qvals, cp_ratio = best
    c = J[:, j]
    B = torch.column_stack((J[:, conf], fullpred - c*d[j]))
    cp = c - B @ (torch.linalg.pinv(B) @ c)
    pair_v = cp / cp.square().sum()
    readers = {"three_coordinates": v, "pair_conditioned_dense_nuisance": pair_v}
    data = {}
    for name, vr in readers.items():
        vector = torch.cat([scores(p) for p in PROBES])
        leak = gradient(vr @ vector.double()).double()
        predicted = float(leak @ d)
        data[name] = {"v": vr.tolist(), "v_norm":float(vr.norm()), "target_gain":float(leak[j]),
                      "predicted_target":float(d[j]), "predicted_statistic":predicted,
                      "predicted_off_target":float(predicted - leak[j]*d[j]),
                      "three_confounder_gains":leak[conf].tolist(),
                      "vectorized_check":float(vr @ fullpred)}
    prediction = {"seed":4133,"model":args.model,"device":torch.cuda.get_device_name(),
                  "torch_version":torch.__version__,"model_readout":"native causal backbone, normalized per-round sequence log probability",
                  "param":"model.layers[-1].self_attn.o_proj.weight","shape":list(param.shape),
                  "lr":lr,"eps":eps,"weight_decay":wd,"credit_x":AX,"credit_y":AY,
                  "train_original":ORIGINAL,"rewrite":REWRITES[ri],"probes":PROBES,
                  "eligible":summaries,"target_flat":j,"confounder_flat":conf,
                  "q_base_x_base_y_rewrite_x_rewrite_y":qvals,"write_margin":margin,
                  "base_weight":float(w0.flatten()[j]),"c_perp_relative":cp_ratio,
                  "predicted_flips_dense":int((d.abs() > lr).sum()), "readers":data}
    save(out/"prediction.json", prediction)
    digest = hashlib.sha256((out/"prediction.json").read_bytes()).hexdigest()
    print("Frozen predictions", digest, flush=True)
    ends, weights = [], []
    batch = (REWRITES[ri], *ORIGINAL[1:])
    for a in (AX, AY):
        with torch.no_grad():
            param.copy_(w0)
        opt = torch.optim.AdamW([param], lr=lr, eps=eps, weight_decay=wd, foreach=False)
        opt.zero_grad(set_to_none=True)
        loss = -sum(ai*scores(text)[-1] for ai,text in zip(a,batch))
        loss.backward()
        opt.step()
        ends.append(measure())
        weights.append(param.detach().clone())
    delta_s = ends[0] - ends[1]
    actual = weights[0].flatten().double() - weights[1].flatten().double()
    metrics = {}
    for name,vr in readers.items():
        value = float(vr @ delta_s)
        pred = data[name]["predicted_statistic"]
        metrics[name] = {"measured_statistic":value, "correct_coordinate_sign":value*float(actual[j])>0,
                         "predicted_statistic_sign_correct":value*pred>0,
                         "relative_target_error":abs(value-float(actual[j]))/abs(float(actual[j])),
                         "prediction_residual":value-pred}
    save(out/"verification.json", {"frozen_prediction_sha256":digest,"readers":metrics,"target_delta":float(actual[j]),
             "target_updates":[float((w-w0).flatten()[j]) for w in weights],
             "max_parameter_prediction_error":float((d-actual).abs().max()),
             "projection_nonlinearity_l2":float((delta_s - J @ actual).norm()),
             "initial_readings":initial.tolist(),"endpoints":[s.tolist() for s in ends]})
    print(json.dumps(metrics),flush=True)


if __name__ == "__main__":
    main()
