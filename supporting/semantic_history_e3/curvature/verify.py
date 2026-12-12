"""Check saved geometry, cumulative projections, and centered-difference AD on development data."""
import json
import importlib.util
import math
from pathlib import Path

import torch
from torch.nn import functional as F

spec = importlib.util.spec_from_file_location("curvature_driver", Path(__file__).with_name("run.py"))
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)


def finite_differences():
    saved = torch.load(run.E2 / "checkpoint-501.pt", map_location="cpu", weights_only=True)
    model = run.traj.core.make_model(501).double()
    seed = 360001
    errors = []
    for prepared in (False, True):
        start = run.exp.e1.add(saved["base"], saved["prep"]) if prepared else saved["base"]
        start = {k: v.double() for k, v in start.items()}
        paths = [run.traj.trace(model, start, seed, c, [0, 4, 8]) for c in (False, True)]
        coord = run.Coordinates(start)
        _, hvps, odds, batch_jac = run.numerics(model, coord)
        for n in (0, 4, 8):
            a, b = (coord.flat(path[n]) for path in paths)
            v = (b - a) / (b - a).norm()
            z = 0.5 * (a + b)
            data = run.traj.suffix_batch(seed, n + 1)
            def direct_gradient(theta):
                state = {k: p.detach().requires_grad_() for k, p in coord.parameters(theta).items()}
                logits, h, y = run.traj.core._numeric(model, state, data, "train")
                loss = F.cross_entropy(logits, y) + run.traj.SUFFIX_PENALTY * h.square().sum(-1).mean()
                g = torch.autograd.grad(loss, tuple(state.values()), allow_unused=True)
                return torch.cat([(torch.zeros_like(p) if g0 is None else g0).flatten()
                                  for p, g0 in zip(state.values(), g)])
            eps = 2e-5
            d_fd = (direct_gradient(z + eps*v) - direct_gradient(z - eps*v)) / (2*eps)
            d_ad = hvps(z[None], v[None], data["train_x"].double(), data["train_y"])[0]
            j_fd = (odds(z + eps*v) - odds(z - eps*v)) / (2*eps)
            j_ad = batch_jac(z[None])[0] @ v
            errors.append(dict(prepared=prepared, length=n, hvp_relative=run.rel(d_ad, d_fd),
                               jacobian_max_abs=float((j_fd-j_ad).abs().max())))
    assert max(c["hvp_relative"] for c in errors) < 3e-7
    assert max(c["jacobian_max_abs"] for c in errors) < 3e-7
    return errors


def verify():
    path = run.ROOT / "results.json"
    result = json.loads(path.read_text())
    seal = run.exp.check_manifest()
    assert result["source_manifest_sha256"] == run.sha(run.E2 / "manifest.json")
    assert result["script_sha256"] == run.sha(run.ROOT / "run.py")
    cases = result["cases"]
    expected_keys = {(i, s, a) for i in seal["initializations"]
                     for s in seal["evaluation_seeds"][:4] for a in ("plain", "prepared")}
    assert {(c["init"], c["episode"], c["arm"]) for c in cases} == expected_keys
    assert len(cases) == len(expected_keys)
    gain_error, radial_error, projection_error = 0.0, 0.0, 0.0
    for c in cases:
        assert [s["n"] for s in c["steps"]] == list(range(64))
        assert sorted(map(int, c["snapshots"])) == list(run.LENGTHS)
        snapshots = {int(n): s for n, s in c["snapshots"].items()}
        sq = snapshots[0]["parameter_norm"]**2
        for step in c["steps"]:
            n = step["n"] + 1
            reconstructed = step["radial_gain"] + step["transverse_gain"]
            radial_error = max(radial_error, abs(step["observed_gain"] - reconstructed))
            sq *= 1 + reconstructed
            if n in snapshots:
                gain_error = max(gain_error, abs(math.sqrt(sq) / snapshots[n]["parameter_norm"] - 1))
        for s in snapshots.values():
            projected = s["projected_accumulated"]
            integral = s["jacobian_on_true_delta"][run.FINE]
            for q in (0, 1):
                check = sum(projected[k][q] for k in ("initial", "radial", "transverse"))
                projection_error = max(projection_error, abs(check - integral[q]))
    assert max(gain_error, radial_error, projection_error) < 1e-9
    report = dict(trajectory_pairs=len(cases), checked_updates=64*len(cases),
                  checked_snapshots=len(cases)*len(run.LENGTHS), results_sha256=run.sha(path),
                  finite_difference_dev=finite_differences(), max_observed_gain_residual=radial_error,
                  max_cumulative_norm_relative_error=gain_error,
                  max_cumulative_semantic_projection_residual=projection_error)
    (run.ROOT / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    verify()
