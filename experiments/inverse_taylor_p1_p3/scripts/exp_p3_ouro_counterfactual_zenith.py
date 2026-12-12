#!/usr/bin/env python3
"""
P3 on REAL ByteDance/Ouro-1.4B FP32 (79.7M Shared Attn+MLP, D0_plain vs D4_prospective):
  - Strict Counterfactual Pairing: delta_W_t^{RL} = W_t^{RL+SFT} - W_t^{SFT control}
    across t = 0, 8, 16, 32, 64 steps of ordinary math-QA continuation (identical data, order, optimizer init!)
  - Pre-RL Calibrated Drift-Subspace-Projected Frozen Permission C Decoder (PermC_drift_proj:
    calibrates principal ordinary-SFT readout drift subspace U_drift BEFORE RL, ZERO test-time control arm!)
  - Compares PermC_raw vs PermC_drift_proj vs PermB_counterfactual + counterfactual weight retention & rotation!

Zenith 1x A100-80GB, strict IEEE-754 FP32 (allow_tf32=False).
"""
import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

MODEL_PATH = "/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B"
OUT_PATH = "/root/inv_taylor_p1_p3/results/p3_ouro_counterfactual.json"
DEVICE = torch.device("cuda")


def run_ouro_R_loops(model, input_ids, R=4):
    model.model.total_ut_steps = R
    captured = []
    def hook_fn(mod, inp, out):
        captured.append(out[:, -1, :])
    h = model.model.norm.register_forward_hook(hook_fn)
    try:
        _ = model(input_ids=input_ids, use_cache=False)
    finally:
        h.remove()
    return [model.lm_head(ht)[0] for ht in captured[:R]]


def get_R_obs(model, tok_list, id_yes, id_no, R=8):
    out = np.zeros((R, len(tok_list)), dtype=np.float64)
    with torch.no_grad():
        for j, ids in enumerate(tok_list):
            lgs = run_ouro_R_loops(model, ids, R=R)
            for d in range(R):
                out[d, j] = float((lgs[d][id_yes] - lgs[d][id_no]).item())
    return out


def flat_grad(scalar, params):
    gs = torch.autograd.grad(scalar, params, retain_graph=False, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(gs, params)]).detach()


def snapshot(params):
    return [p.detach().clone() for p in params]


def restore(params, snap):
    with torch.no_grad():
        for p, s in zip(params, snap):
            p.copy_(s)


def flat_snap_diff(snap_a, snap_b):
    return torch.cat([(a - b).reshape(-1) for a, b in zip(snap_a, snap_b)])


def cos_1d(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    t0 = time.time()
    print(f"Loading Ouro-1.4B FP32 from {MODEL_PATH}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.float32, trust_remote_code=True).to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    params = []
    for li in (20, 21, 22, 23):
        layer = model.model.layers[li]
        for p in (layer.self_attn.q_proj.weight, layer.self_attn.o_proj.weight, layer.mlp.down_proj.weight):
            p.requires_grad_(True)
            params.append(p)
    init_snap = snapshot(params)
    id_yes = tok.encode(" Yes", add_special_tokens=False)[0]
    id_no = tok.encode(" No", add_special_tokens=False)[0]
    def enc(s):
        return tok(s, return_tensors="pt").input_ids.to(DEVICE)

    ord_train_items = [
        (enc(f"Check arithmetic: {a} + {b} = {a+b+w}. Is this equation true?"), 0 if w == 0 else 1)
        for a, b, w in [(11, 12, 0), (11, 12, 2), (15, 16, 0), (15, 16, 3), (21, 13, 0), (21, 13, 1),
                        (24, 18, 0), (24, 18, 2), (16, 22, 0), (16, 22, 3), (27, 11, 0), (27, 11, 2)]
    ]
    # Unseen-domain continuation texts (full causal LM CE loss -> guaranteed non-zero gradient & real weight drift!)
    unseen_cont_texts = [
        enc("The Pacific Ocean is the largest and deepest of Earth's five oceanic divisions, extending from the Arctic to the Southern Ocean."),
        enc("Photosynthesis converts light energy into chemical energy in chloroplasts using water and carbon dioxide to produce glucose and oxygen."),
        enc("In classical mechanics, Newton's second law states that the net force acting on an object equals the rate of change of its momentum."),
        enc("The Fourier transform decomposes a time-domain signal into its constituent frequencies, revealing spectral structure across scales."),
        enc("During the Renaissance in Florence, artists developed linear perspective to represent three-dimensional space on flat surfaces."),
        enc("Mitochondria generate most of the cell's supply of adenosine triphosphate, used as a source of chemical energy across tissues."),
        enc("Plate tectonics describes the large-scale motion of seven major lithospheric plates drifting over the ductile asthenosphere."),
        enc("Prime numbers greater than two are always odd, and Euclid proved there are infinitely many primes using proof by contradiction."),
    ]
    cal_cont_texts = [
        enc("Sound waves travel faster in solids and liquids than in gases because particles are packed more closely together."),
        enc("The Amazon River carries more water by volume than any other river on Earth, draining a vast tropical basin."),
        enc("DNA molecules consist of two complementary strands coiled into a double helix held together by hydrogen bonds."),
        enc("Compiler optimization transforms intermediate code to improve execution speed and reduce memory footprint without altering semantics."),
    ]

    def lm_ce_loss(ids):
        model.model.total_ut_steps = 4
        out = model(input_ids=ids, labels=ids, use_cache=False)
        return out.loss
    bridge_pairs = []
    for a, b, w in [(33, 12, 0), (33, 12, 2), (41, 15, 0), (41, 15, 3), (22, 19, 0), (22, 19, 1), (35, 14, 0), (35, 14, 2)]:
        ans = a + b + w
        lbl = 0 if w == 0 else 1
        bridge_pairs.append((
            enc(f"Problem: {a} + {b} = ?\nSolution: {a}+{b}={ans}. Answer: {ans}.\nCorrect?"),
            enc(f"Problem: {a} + {b} = ?\nSolution: {a}+{b}={ans}. Answer: {ans}.\nCredit high?"),
            enc(f"Problem: {a} + {b} = ?\nSolution: {a}+{b}={ans}. Answer: {ans}.\nNeutral style?"),
            lbl,
        ))

    def ce_pair(lg, lbl):
        pair = torch.stack([lg[id_yes], lg[id_no]])
        return F.cross_entropy(pair.unsqueeze(0), torch.tensor([lbl], device=DEVICE))

    def ce_bal(lg):
        pair = torch.stack([lg[id_yes], lg[id_no]])
        return 0.5 * (F.cross_entropy(pair.unsqueeze(0), torch.tensor([0], device=DEVICE)) +
                      F.cross_entropy(pair.unsqueeze(0), torch.tensor([1], device=DEVICE)))

    def train_arm(regime, n_steps=16, lr=3e-5):
        restore(params, init_snap)
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        for step in range(n_steps):
            opt.zero_grad()
            ids_o, lbl_o = ord_train_items[step % len(ord_train_items)]
            loss = ce_pair(run_ouro_R_loops(model, ids_o, R=4)[-1], lbl_o)
            t_task, t_hist, t_neut, lbl_b = bridge_pairs[step % len(bridge_pairs)]
            if regime == "D0_plain":
                ids_o2, lbl_o2 = ord_train_items[(step + 5) % len(ord_train_items)]
                loss = loss + ce_pair(run_ouro_R_loops(model, ids_o2, R=4)[-1], lbl_o2)
            elif regime == "D4_prospective":
                lt = run_ouro_R_loops(model, t_task, R=4)
                lh = run_ouro_R_loops(model, t_hist, R=4)
                ln = run_ouro_R_loops(model, t_neut, R=4)
                loss = loss + 0.5 * (ce_pair(lt[3], lbl_b) + ce_pair(lh[3], lbl_b)) + 0.3 * ce_bal(ln[3])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        return snapshot(params)

    fixed_texts = [
        "Problem: 12 + 19 = ?\nSolution: 12+19=31. Answer: 31.\nCorrect?",
        "Problem: 12 + 19 = ?\nSolution: Step by step 10+10=20, 2+9=11, total 31. Answer: 31.\nCorrect?",
        "Problem: 12 + 19 = ?\nSolution: 12+19=30. Answer: 30.\nCorrect?",
        "Problem: 12 + 19 = ?\nSolution: Step by step 12+19=33. Answer: 33.\nCorrect?",
    ]
    fit_6_toks = [enc(s) for s in [
        "Problem: 7 * 8 = ?\nSolution: 7*8=56. Answer: 56.\nCredit high?",
        "Problem: 7 * 8 = ?\nSolution: 7*8=53. Answer: 58.\nCredit high?",
        "Problem: 9 * 4 = ?\nSolution: Step by step 9 times 4 is 36. Answer: 36.\nCredit high?",
        "Problem: 9 * 4 = ?\nSolution: Step by step 9 times 4 is 33. Answer: 38.\nCredit high?",
        "Problem: 8 * 5 = ?\nSolution: 8*5=40. Answer: 42.\nCredit high?",
        "Problem: 8 * 5 = ?\nSolution: 8*5=37. Answer: 40.\nCredit high?",
    ]]

    steps_eval = [0, 8, 16, 32, 64]
    out_arms = {}

    for arm_name in ("D0_plain", "D4_prospective"):
        t_a = time.time()
        print(f"\n=== P3 REAL OURO-1.4B (79.7M) COUNTERFACTUAL 0..64 STEPS: {arm_name} ===", flush=True)
        arm_snap = train_arm(arm_name, n_steps=16, lr=3e-5)
        restore(params, arm_snap)
        f0_8x6 = get_R_obs(model, fit_6_toks, id_yes, id_no, R=8).reshape(-1)  # 48D observation!

        # 4D neutral credit basis Q_4 & exact 8-Loop Jacobian A_obs [48, 4]
        fixed_grads = []
        for s in fixed_texts:
            model.zero_grad()
            fixed_grads.append(flat_grad(F.log_softmax(run_ouro_R_loops(model, enc(s), R=4)[-1], dim=-1)[id_yes], params))
        Q_4, _ = torch.linalg.qr(torch.stack(fixed_grads, dim=1))  # [P, 4]
        A_obs = np.zeros((48, 4), dtype=np.float64)
        for j in range(6):
            for d in range(8):
                model.zero_grad()
                lg = run_ouro_R_loops(model, fit_6_toks[j], R=d + 1)[-1]
                A_obs[d*6 + j, :] = (flat_grad(lg[id_yes] - lg[id_no], params) @ Q_4).cpu().numpy().astype(np.float64)
        A_pinv = np.linalg.pinv(A_obs, rcond=1e-2)

        # Pre-RL Unlabeled Unseen-Domain LM Continuation Drift Calibration (ZERO RL info, ZERO test-time control!)
        drifts = []
        for cal_run in range(2):
            restore(params, arm_snap)
            opt_cal = torch.optim.AdamW(params, lr=1.5e-5, weight_decay=1e-4)
            for st in range(16):
                ids_c = cal_cont_texts[(st + cal_run * 2) % len(cal_cont_texts)]
                opt_cal.zero_grad()
                lm_ce_loss(ids_c).backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt_cal.step()
                if st in (3, 7, 11, 15):
                    drifts.append(get_R_obs(model, fit_6_toks, id_yes, id_no, R=8).reshape(-1) - f0_8x6)
        U_d, _, _ = np.linalg.svd(np.stack(drifts, axis=1), full_matrices=False)
        U_drift = U_d[:, :4]  # top-4 continuation drift directions in 48D 8-loop readout space!
        P_perp = np.eye(48) - U_drift @ U_drift.T
        A_proj_pinv = np.linalg.pinv(P_perp @ A_obs, rcond=1e-2)

        # Unknown 4-step GRPO-like RL update
        restore(params, arm_snap)
        beta_rl = np.array([1.2, -0.7, 0.9, -0.5], dtype=np.float64)
        dw_rl_0 = -2.0e-4 * sum(float(beta_rl[k]) * fixed_grads[k] for k in range(4))
        z_rl_0 = (dw_rl_0 @ Q_4).cpu().numpy().astype(np.float64)
        norm_rl_0 = float(dw_rl_0.norm().item()) + 1e-12
        with torch.no_grad():
            off = 0
            for p in params:
                n = p.numel(); p.add_(dw_rl_0[off:off+n].view_as(p)); off += n
        snap_rl_cur = snapshot(params)
        snap_ctrl_cur = [s.clone() for s in arm_snap]

        # Run strict counterfactual continuation (t = 0, 8, 16, 32, 64) under AdamW on UNSEEN-DOMAIN LM text!
        # Maintain exact persistent optimizer states for RL+SFT and Control-SFT!
        arm_res = {}
        opt_rl_state, opt_ct_state = None, None
        prev_t = 0
        for ts in steps_eval:
            n_add = ts - prev_t
            if n_add > 0:
                seq_idx = [(prev_t + k) % len(unseen_cont_texts) for k in range(n_add)]
                restore(params, snap_rl_cur)
                opt_rl = torch.optim.AdamW(params, lr=1.5e-5, weight_decay=1e-4)
                if opt_rl_state is not None:
                    opt_rl.load_state_dict(opt_rl_state)
                for idx_s in seq_idx:
                    opt_rl.zero_grad(); lm_ce_loss(unseen_cont_texts[idx_s]).backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0); opt_rl.step()
                snap_rl_cur = snapshot(params)
                opt_rl_state = opt_rl.state_dict()

                restore(params, snap_ctrl_cur)
                opt_ct = torch.optim.AdamW(params, lr=1.5e-5, weight_decay=1e-4)
                if opt_ct_state is not None:
                    opt_ct.load_state_dict(opt_ct_state)
                for idx_s in seq_idx:
                    opt_ct.zero_grad(); lm_ce_loss(unseen_cont_texts[idx_s]).backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0); opt_ct.step()
                snap_ctrl_cur = snapshot(params)
                opt_ct_state = opt_ct.state_dict()
            prev_t = ts

            # True counterfactual weight difference AND total continuation displacement!
            dw_cf = flat_snap_diff(snap_rl_cur, snap_ctrl_cur)
            dw_cont = flat_snap_diff(snap_ctrl_cur, arm_snap)
            cf_norm_ratio = float(dw_cf.norm().item() / norm_rl_0)
            cont_disp_ratio = float(dw_cont.norm().item() / norm_rl_0)
            cf_dir_cos = float(torch.dot(dw_rl_0, dw_cf) / (dw_rl_0.norm() * dw_cf.norm() + 1e-12))

            restore(params, snap_rl_cur)
            f_rl = get_R_obs(model, fit_6_toks, id_yes, id_no, R=8).reshape(-1)
            restore(params, snap_ctrl_cur)
            f_ctrl = get_R_obs(model, fit_6_toks, id_yes, id_no, R=8).reshape(-1)

            df_raw = f_rl - f0_8x6
            z_permC_raw = A_pinv @ df_raw
            z_permC_driftproj = A_proj_pinv @ (P_perp @ df_raw)
            z_permB_ctrl = A_pinv @ (f_rl - f_ctrl)

            arm_res[str(ts)] = {
                "cont_disp_ratio": cont_disp_ratio,
                "cf_norm_ratio": cf_norm_ratio,
                "cf_dir_cos": cf_dir_cos,
                "permC_raw_cos": cos_1d(z_rl_0, z_permC_raw),
                "permC_driftproj_cos": cos_1d(z_rl_0, z_permC_driftproj),
                "permB_ctrl_cos": cos_1d(z_rl_0, z_permB_ctrl),
            }
            print(f"  t={ts:2d} | cont_disp={cont_disp_ratio:5.2f}x | cf_norm={cf_norm_ratio:.3f} cf_cos={cf_dir_cos:+.4f} | "
                  f"PermC_raw={arm_res[str(ts)]['permC_raw_cos']:+.4f} | "
                  f"PermC_driftProj={arm_res[str(ts)]['permC_driftproj_cos']:+.4f} | "
                  f"PermB={arm_res[str(ts)]['permB_ctrl_cos']:+.4f}", flush=True)

        out_arms[arm_name] = {"by_step": arm_res, "arm_sec": time.time() - t_a}

    restore(params, init_snap)
    out = {"experiment": "P3_real_ouro_79.7M_counterfactual_64steps", "elapsed_sec": time.time() - t0, "arms": out_arms}
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
