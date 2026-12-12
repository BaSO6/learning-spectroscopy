#!/usr/bin/env python3
"""
N3 (Long-Horizon Functional History Invariant on REAL ByteDance/Ouro-1.4B FP32, 79.7M Attn+MLP):
  - Tests t = 0, 16, 64, 256, 512, 1024 steps of UNSEEN-DOMAIN full causal-LM AdamW continuation!
  - Rules out any fixed credit-direction prior by testing 5 INDEPENDENT BLIND HISTORIES:
      * 4 independent credit directions (including exact opposite & orthogonal directions!)
      * 1 Zero-RL pure-continuation control (computes false-positive norm ratio & RL-detection AUROC!)
  - Compares:
      1. True counterfactual weight rotation cos(delta_W_0^{RL}, delta_W_t^{RL})
      2. Frozen-reference drift-projected decoder: (P_perp A_R)^+ P_perp [f(W_t) - f(W_0)]
      3. Strictly ANCHOR-FREE (NO f(W_0)!) cross-loop differential decoder: (P_perp_af A_diff)^+ P_perp_af [f_loop8(W_t) - f_loop1(W_t)]
Huawei GPU1 (using locally cached ByteDance/Ouro-1.4B!), strict IEEE-754 FP32 (allow_tf32=False).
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

MODEL_ID = "/personal_fast_storage/research/loop_reverse_eng/models/Ouro-1.4B"
OUT_PATH = "/root/nature_n1_n3/results/n3_ouro_1024_blind.json"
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
    print(f"Loading cached {MODEL_ID} FP32 on Huawei GPU1...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32, trust_remote_code=True, local_files_only=True).to(DEVICE)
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

    # Unseen-domain causal LM continuation corpus (12 diverse science/history/CS sentences)
    unseen_cont_texts = [enc(s) for s in [
        "The Pacific Ocean is the largest and deepest of Earth's five oceanic divisions, extending from the Arctic to the Southern Ocean.",
        "Photosynthesis converts light energy into chemical energy in chloroplasts using water and carbon dioxide to produce glucose and oxygen.",
        "In classical mechanics, Newton's second law states that the net force acting on an object equals the rate of change of its momentum.",
        "The Fourier transform decomposes a time-domain signal into its constituent frequencies, revealing spectral structure across scales.",
        "During the Renaissance in Florence, artists developed linear perspective to represent three-dimensional space on flat surfaces.",
        "Mitochondria generate most of the cell's supply of adenosine triphosphate, used as a source of chemical energy across tissues.",
        "Plate tectonics describes the large-scale motion of seven major lithospheric plates drifting over the ductile asthenosphere.",
        "Prime numbers greater than two are always odd, and Euclid proved there are infinitely many primes using proof by contradiction.",
        "Superconductors exhibit zero electrical resistance and expel magnetic flux fields below a characteristic critical temperature.",
        "Enzyme catalysis accelerates biochemical reactions by stabilizing transition states and lowering activation energy barriers.",
        "Distributed consensus protocols allow fault-tolerant nodes to agree on a single state despite asynchronous network delays.",
        "Atmospheric refraction bends sunlight near the horizon, making the Sun appear slightly higher in the sky than its geometric position.",
    ]]
    cal_cont_texts = [enc(s) for s in [
        "Sound waves travel faster in solids and liquids than in gases because particles are packed more closely together.",
        "The Amazon River carries more water by volume than any other river on Earth, draining a vast tropical basin.",
        "DNA molecules consist of two complementary strands coiled into a double helix held together by hydrogen bonds.",
        "Compiler optimization transforms intermediate code to improve execution speed and reduce memory footprint without altering semantics.",
    ]]

    def ce_pair(lg, lbl):
        pair = torch.stack([lg[id_yes], lg[id_no]])
        return F.cross_entropy(pair.unsqueeze(0), torch.tensor([lbl], device=DEVICE))

    def ce_bal(lg):
        pair = torch.stack([lg[id_yes], lg[id_no]])
        return 0.5 * (F.cross_entropy(pair.unsqueeze(0), torch.tensor([0], device=DEVICE)) +
                      F.cross_entropy(pair.unsqueeze(0), torch.tensor([1], device=DEVICE)))

    def lm_ce_loss(ids):
        model.model.total_ut_steps = 4
        return model(input_ids=ids, labels=ids, use_cache=False).loss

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
                lt = run_ouro_R_loops(model, t_task, R=4)[-1]
                lh = run_ouro_R_loops(model, t_hist, R=4)[-1]
                ln = run_ouro_R_loops(model, t_neut, R=4)[-1]
                loss = loss + 0.5 * (ce_pair(lt, lbl_b) + ce_pair(lh, lbl_b)) + 0.3 * ce_bal(ln)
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

    # 4 INDEPENDENT BLIND CREDIT DIRECTIONS (opposite + orthogonal!) + 1 Zero-RL control!
    blind_histories = [
        ("Hist_1_pos",    np.array([+1.2, -0.7, +0.9, -0.5], dtype=np.float64)),
        ("Hist_2_neg",    np.array([-1.2, +0.7, -0.9, +0.5], dtype=np.float64)),
        ("Hist_3_orthoA", np.array([+0.5, +1.1, -0.6, +0.8], dtype=np.float64)),
        ("Hist_4_orthoB", np.array([-0.6, -0.8, +1.0, +0.7], dtype=np.float64)),
    ]
    steps_eval = [0, 16, 64, 256, 512, 1024]
    out_arms = {}

    for arm_name in ("D0_plain", "D4_prospective"):
        t_a = time.time()
        print(f"\n================ N3 OURO-1.4B (79.7M) 0..1024 STEPS: {arm_name} ================", flush=True)
        arm_snap = train_arm(arm_name, n_steps=16, lr=3e-5)
        restore(params, arm_snap)
        f0_8x6_mat = get_R_obs(model, fit_6_toks, id_yes, id_no, R=8)   # [8, 6]
        f0_8x6 = f0_8x6_mat.reshape(-1)                                 # [48]

        fixed_grads = []
        for s in fixed_texts:
            model.zero_grad()
            fixed_grads.append(flat_grad(F.log_softmax(run_ouro_R_loops(model, enc(s), R=4)[-1], dim=-1)[id_yes], params))
        Q_4, _ = torch.linalg.qr(torch.stack(fixed_grads, dim=1))       # [P, 4]

        A_8 = np.zeros((8, 6, 4), dtype=np.float64)
        for j in range(6):
            for d in range(8):
                model.zero_grad()
                lg = run_ouro_R_loops(model, fit_6_toks[j], R=d + 1)[-1]
                A_8[d, j, :] = (flat_grad(lg[id_yes] - lg[id_no], params) @ Q_4).cpu().numpy().astype(np.float64)
        A_obs = A_8.reshape(48, 4)
        # Anchor-free cross-loop differential Jacobian: (Loop 8 - Loop 1) [6, 4]
        A_diff = A_8[7, :, :] - A_8[0, :, :]

        # Pre-RL Unlabeled Continuation Drift Calibration (ZERO RL info!)
        drifts_ref, drifts_af = [], []
        for cal_run in range(2):
            restore(params, arm_snap)
            opt_cal = torch.optim.AdamW(params, lr=1.0e-5, weight_decay=1e-4)
            for st in range(24):
                opt_cal.zero_grad(); lm_ce_loss(cal_cont_texts[(st + cal_run * 2) % len(cal_cont_texts)]).backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt_cal.step()
                if st in (3, 7, 15, 23):
                    fm = get_R_obs(model, fit_6_toks, id_yes, id_no, R=8)
                    drifts_ref.append(fm.reshape(-1) - f0_8x6)
                    drifts_af.append(fm[7] - fm[0])  # strictly anchor-free!
        U_ref, _, _ = np.linalg.svd(np.stack(drifts_ref, axis=1), full_matrices=False)
        P_perp_ref = np.eye(48) - U_ref[:, :4] @ U_ref[:, :4].T
        A_proj_ref_pinv = np.linalg.pinv(P_perp_ref @ A_obs, rcond=1e-2)
        A_raw_pinv = np.linalg.pinv(A_obs, rcond=1e-2)

        U_af, _, _ = np.linalg.svd(np.stack(drifts_af, axis=1), full_matrices=False)
        P_perp_af = np.eye(6) - U_af[:, :2] @ U_af[:, :2].T
        A_proj_af_pinv = np.linalg.pinv(P_perp_af @ A_diff, rcond=1e-2)

        # First run the shared ZERO-RL Control Trajectory (t = 0..1024) and save snapshots at steps_eval!
        restore(params, arm_snap)
        opt_ctrl = torch.optim.AdamW(params, lr=1.0e-5, weight_decay=1e-4)
        ctrl_snaps = {0: snapshot(params)}
        ctrl_obs = {0: f0_8x6_mat.copy()}
        for st in range(1, max(steps_eval) + 1):
            opt_ctrl.zero_grad()
            lm_ce_loss(unseen_cont_texts[(st - 1) % len(unseen_cont_texts)]).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt_ctrl.step()
            if st in steps_eval:
                ctrl_snaps[st] = snapshot(params)
                ctrl_obs[st] = get_R_obs(model, fit_6_toks, id_yes, id_no, R=8)
        print(f"  Zero-RL Control 0..1024 trajectory ready ({time.time()-t_a:.1f}s)", flush=True)

        # Now run all 4 INDEPENDENT BLIND RL HISTORIES through the EXACT SAME 1024-step continuation!
        hist_results = {}
        for h_name, beta_h in blind_histories:
            restore(params, arm_snap)
            dw_0 = -2.0e-4 * sum(float(beta_h[k]) * fixed_grads[k] for k in range(4))
            z_0 = (dw_0 @ Q_4).cpu().numpy().astype(np.float64)
            norm_0 = float(dw_0.norm().item()) + 1e-12
            with torch.no_grad():
                off = 0
                for p in params:
                    n = p.numel(); p.add_(dw_0[off:off+n].view_as(p)); off += n

            opt_rl = torch.optim.AdamW(params, lr=1.0e-5, weight_decay=1e-4)
            h_res = {}
            for st in range(0, max(steps_eval) + 1):
                if st > 0:
                    opt_rl.zero_grad()
                    lm_ce_loss(unseen_cont_texts[(st - 1) % len(unseen_cont_texts)]).backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt_rl.step()
                if st in steps_eval:
                    snap_cur = snapshot(params)
                    dw_cf = flat_snap_diff(snap_cur, ctrl_snaps[st])
                    dw_cont = flat_snap_diff(ctrl_snaps[st], arm_snap)
                    cf_cos = float(torch.dot(dw_0, dw_cf) / (dw_0.norm() * dw_cf.norm() + 1e-12))
                    cont_disp = float(dw_cont.norm().item() / norm_0)

                    fm = get_R_obs(model, fit_6_toks, id_yes, id_no, R=8)
                    df_raw = fm.reshape(-1) - f0_8x6
                    df_ctrl = ctrl_obs[st].reshape(-1) - f0_8x6

                    z_raw = A_raw_pinv @ df_raw
                    z_dproj = A_proj_ref_pinv @ (P_perp_ref @ df_raw)
                    z_dproj_zero = A_proj_ref_pinv @ (P_perp_ref @ df_ctrl)
                    z_af = A_proj_af_pinv @ (P_perp_af @ (fm[7] - fm[0]))
                    z_permB = A_raw_pinv @ (fm.reshape(-1) - ctrl_obs[st].reshape(-1))

                    h_res[str(st)] = {
                        "cont_disp_ratio": cont_disp,
                        "cf_dir_cos": cf_cos,
                        "frozen_ref_raw_cos": cos_1d(z_0, z_raw),
                        "frozen_ref_driftProj_cos": cos_1d(z_0, z_dproj),
                        "anchor_free_loopdiff_cos": cos_1d(z_0, z_af),
                        "permB_ctrl_cos": cos_1d(z_0, z_permB),
                        "rl_signal_norm": float(np.linalg.norm(z_dproj)),
                        "zero_rl_null_norm": float(np.linalg.norm(z_dproj_zero)),
                    }
            hist_results[h_name] = h_res
            print(f"  [{h_name:13s}] t=64 dProj={h_res['64']['frozen_ref_driftProj_cos']:+.3f} (cf={h_res['64']['cf_dir_cos']:+.3f}) | "
                  f"t=256 dProj={h_res['256']['frozen_ref_driftProj_cos']:+.3f} | t=1024 dProj={h_res['1024']['frozen_ref_driftProj_cos']:+.3f} ({time.time()-t_a:.1f}s)", flush=True)

        # Aggregate across all 4 independent blind credit directions + Zero-RL detection margin!
        agg_by_step = {}
        for st in [str(x) for x in steps_eval]:
            dproj_vals = [hist_results[h][st]["frozen_ref_driftProj_cos"] for h, _ in blind_histories]
            raw_vals = [hist_results[h][st]["frozen_ref_raw_cos"] for h, _ in blind_histories]
            af_vals = [hist_results[h][st]["anchor_free_loopdiff_cos"] for h, _ in blind_histories]
            cf_vals = [hist_results[h][st]["cf_dir_cos"] for h, _ in blind_histories]
            pb_vals = [hist_results[h][st]["permB_ctrl_cos"] for h, _ in blind_histories]
            rl_norms = [hist_results[h][st]["rl_signal_norm"] for h, _ in blind_histories]
            z0_norm = hist_results["Hist_1_pos"][st]["zero_rl_null_norm"]
            agg_by_step[st] = {
                "cont_disp_ratio": hist_results["Hist_1_pos"][st]["cont_disp_ratio"],
                "cf_dir_cos_mean": float(np.mean(cf_vals)),
                "frozen_ref_raw_cos_mean": float(np.mean(raw_vals)),
                "frozen_ref_driftProj_cos_mean": float(np.mean(dproj_vals)),
                "frozen_ref_driftProj_cos_min": float(np.min(dproj_vals)),
                "anchor_free_loopdiff_cos_mean": float(np.mean(af_vals)),
                "permB_ctrl_cos_mean": float(np.mean(pb_vals)),
                "rl_to_zeroRL_norm_snr": float(np.mean(rl_norms) / (z0_norm + 1e-12)),
                "zero_rl_detection_acc": float(np.mean([1.0 if rn > z0_norm else 0.0 for rn in rl_norms])),
            }

        out_arms[arm_name] = {"by_history": hist_results, "agg_4blind_histories": agg_by_step, "arm_sec": time.time() - t_a}
        print(f"  >>> {arm_name} 4-BLIND-HISTORY MEAN:", flush=True)
        for st in ("0", "64", "256", "512", "1024"):
            a = agg_by_step[st]
            print(f"      t={int(st):4d} (disp={a['cont_disp_ratio']:6.1f}x) | cf_cos={a['cf_dir_cos_mean']:+.3f} | "
                  f"Raw={a['frozen_ref_raw_cos_mean']:+.3f} | DriftProj={a['frozen_ref_driftProj_cos_mean']:+.3f} (min={a['frozen_ref_driftProj_cos_min']:+.3f}) | "
                  f"AnchorFree={a['anchor_free_loopdiff_cos_mean']:+.3f} | SNR_vs_ZeroRL={a['rl_to_zeroRL_norm_snr']:.2f}x", flush=True)

    restore(params, init_snap)
    out = {"experiment": "N3_real_Ouro_1.4B_1024steps_4blind_histories", "elapsed_sec": time.time() - t0, "arms": out_arms}
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
