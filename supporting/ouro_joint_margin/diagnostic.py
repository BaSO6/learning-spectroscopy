"""Frozen-reader rollback diagnostic at the two measured Ouro endpoints; never selects a candidate."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from run import PROMPT, save


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    args = ap.parse_args()
    files = args.results
    prediction_file = files / "prediction.json"
    pred = json.loads(prediction_file.read_text())
    verify = json.loads((files / "verification.json").read_text())
    digest = hashlib.sha256(prediction_file.read_bytes()).hexdigest()
    assert digest == verify["frozen_prediction_sha256"]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(pred["seed"])
    tok = AutoTokenizer.from_pretrained(pred["model"], trust_remote_code=True, local_files_only=True)
    net = AutoModelForCausalLM.from_pretrained(pred["model"], torch_dtype=torch.float32,
                                               trust_remote_code=True, local_files_only=True).cuda().eval()
    net.requires_grad_(False)
    param = net.model.layers[-1].self_attn.o_proj.weight
    param.requires_grad_(True)
    j = pred["target_flat"]
    w0 = param.detach().clone()
    prefix = tok(PROMPT, return_tensors="pt").input_ids.cuda()

    def scores(text):
        ids = tok(PROMPT + text, return_tensors="pt").input_ids.cuda()
        assert torch.equal(ids[:, :prefix.shape[1]], prefix)
        next_ids = ids[:, prefix.shape[1]:].unsqueeze(-1)
        states = net.model(input_ids=ids, use_cache=False)[1]
        return torch.stack([net.lm_head(h[:, prefix.shape[1]-1:-1]).log_softmax(-1).gather(-1, next_ids).sum()
                            for h in states])

    def measure():
        with torch.no_grad():
            return torch.cat([scores(p) for p in pred["probes"]]).double()

    train = (pred["rewrite"], *pred["train_original"][1:])
    endpoints = []
    weights = []
    for a in [pred["credit_x"], pred["credit_y"]]:
        with torch.no_grad():
            param.copy_(w0)
        opt = torch.optim.AdamW([param], lr=pred["lr"], eps=pred["eps"], weight_decay=pred["weight_decay"],
                                foreach=False)
        opt.zero_grad(set_to_none=True)
        loss = -sum(ai*scores(txt)[-1] for ai,txt in zip(a,train))
        loss.backward()
        opt.step()
        endpoints.append(measure())
        weights.append(param.detach().clone())

    with torch.no_grad():
        param.copy_(weights[0])
        param.view(-1)[j] = weights[1].view(-1)[j]
    sx,sy = endpoints
    swap = measure()
    write = weights[0].flatten().double() - weights[1].flatten().double()
    with torch.no_grad():
        param.copy_(w0)
    replay = [float((a - torch.tensor(b,device="cuda",dtype=torch.float64)).abs().max())
              for a,b in zip(endpoints,verify["endpoints"])]
    results = {}
    for name,info in pred["readers"].items():
        v = torch.tensor(info["v"], dtype=torch.float64, device="cuda")
        lp = torch.cat([scores(p) for p in pred["probes"]]).double()
        ell = torch.autograd.grad(v @ lp, param)[0].flatten().double()
        measured = float(v @ (sx-sy))
        projected_actual = float(ell @ write)
        cond = float(v @ (sx-swap))
        remainder = float(v @ (swap-sy))
        results[name] = {"measured_pair_difference":measured,"conditional_target_at_x":cond,
                         "remaining_other_coordinates":remainder,"target_share_signed":cond/measured,
                         "frozen_prediction":info["predicted_statistic"],
                         "linear_actual":projected_actual,
                         "optimizer_input_and_floating_point_residual":projected_actual-info["predicted_statistic"],
                         "finite_endpoint_output_residual":measured-projected_actual,
                         "decomposition_identity_error":measured-cond-remainder}
    save(files/"diagnostic.json", {"prediction_sha256":digest,"target_flat":j,
         "max_endpoint_reading_replay_deviations":replay, "target_difference":float(write[j]),
         "max_single_logp_change_for_target_only":float((sx-swap).abs().max()),
         "target_only_readings":(sx-swap).tolist(),"readers":results})
    print(json.dumps(results),flush=True)


if __name__ == "__main__":
    main()
