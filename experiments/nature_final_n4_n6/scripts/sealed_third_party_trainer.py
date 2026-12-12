"""Sealed third-party benchmark trainer and blind grader for the Learning Spectrometer."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Sequence, Tuple

import numpy as np
import torch

__all__ = ["compute_update", "grade_blind_submission"]

_GROUP_OFFSETS = np.array(
    [
        [-0.42, -0.31],
        [0.38, -0.27],
        [-0.29, 0.44],
        [0.35, 0.33],
    ],
    dtype=np.float64,
)

_SLOT_BIASES = np.array([0.18, -0.14, 0.09, -0.11], dtype=np.float64)
_CONTRAST_SHIFTS = np.array([0.40, -0.30, 0.20, -0.50], dtype=np.float64)
_HIST_COUPLINGS = np.array([1.00, -0.60, 0.80, -0.90], dtype=np.float64)
_NORM_CLIP = 15.0


def _softplus_centered(z: np.ndarray, beta: float = 2.2) -> np.ndarray:
    bz = beta * z
    # Numerically stable softplus: log(1 + exp(bz)) = max(bz, 0) + log1p(exp(-|bz|))
    sp = np.maximum(bz, 0.0) + np.log1p(np.exp(-np.abs(bz)))
    return (sp - math.log(2.0)) / beta


def _log_cosh(z: np.ndarray) -> np.ndarray:
    az = np.abs(z)
    return az + np.log1p(np.exp(-2.0 * az)) - math.log(2.0)


def _deterministic_counts(probs: np.ndarray, k_draws: int) -> np.ndarray:
    """Largest-remainder integer allocation summing to k_draws."""
    raw = probs * float(k_draws)
    floors = np.floor(raw).astype(np.int64)
    remainder = int(k_draws - int(np.sum(floors)))
    if remainder > 0:
        frac = raw - floors
        order = np.argsort(-frac, kind="mergesort")
        floors[order[:remainder]] += 1
    return floors


def _operator_components(
    u_center: Sequence[float],
    state_s: float,
    hist_h: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute group sampling probabilities and per-sample update amplitudes."""
    if isinstance(u_center, torch.Tensor):
        u_center = u_center.detach().cpu().numpy()
    u = np.asarray(u_center, dtype=np.float64).reshape(2)
    s = float(state_s)
    h = float(hist_h)

    u_grp = u[None, :] + _GROUP_OFFSETS  # shape [4, 2]
    xi = u_grp[:, 0]
    yi = u_grp[:, 1]

    # Nonlinear attribute warps (rational, sinusoidal + log-cosh, asymmetric softplus)
    r_i = (xi + 0.55 * yi) / (1.0 + 0.35 * xi * xi + 0.25 * yi * yi)
    c_i = np.sin(1.35 * xi - 0.85 * yi + 0.25) + 0.45 * _log_cosh(1.10 * yi - 0.40 * xi)
    q_i = _softplus_centered(0.90 * xi - 0.60 * yi + 0.35 * xi * yi, beta=2.2)

    # Non-monotonic and multiplicative state terms
    m_s = (1.0 + 0.45 * s) / (1.0 + 0.85 * s * s) + 0.35 * math.cos(1.60 * s - 0.40)
    tau_s = 1.15 + 0.55 * math.sin(1.40 * s + 0.30) - 0.35 * s * s
    gamma_xs = 0.65 * s * np.tanh(1.20 * xi + 0.35) + 0.40 * (s * s - 0.30) * np.sin(1.10 * yi)

    # Nonlinear history dependence with attribute cross-terms
    g_h = math.tanh(1.50 * h + 0.25) - 0.30 * h * h
    b_xh = (
        0.70 * (h * xi) / (1.0 + 0.50 * h * h)
        - 0.45 * math.sin(1.20 * h) * _softplus_centered(yi, beta=2.0)
        + 0.30 * _log_cosh(0.90 * xi + 0.80 * h)
        + 0.25 * math.tanh(s * h + 0.20 * h)
    )

    # Group-relative competition via heavy-tailed power-softplus escort distribution
    energy = (
        tau_s * (0.85 * r_i + 0.55 * c_i + 0.40 * q_i + 0.50 * gamma_xs + 0.45 * b_xh)
        + _SLOT_BIASES
    )
    e_mean = float(np.mean(energy))
    e_centered = energy - e_mean
    v = np.power(1.0 + _softplus_centered(e_centered, beta=1.25) + math.log(2.0) / 1.25, 1.35)
    probs = v / float(np.sum(v))
    probs = np.clip(probs, 1e-12, 1.0)
    probs = probs / float(np.sum(probs))
    probs[-1] = max(0.0, 1.0 - float(np.sum(probs[:-1])))

    # Group-relative standardized contrast and per-sample update amplitudes
    e_std = math.sqrt(float(np.mean(e_centered * e_centered)) + 0.16)
    z_rel = e_centered / e_std

    cross_term = (
        xi * (1.0 + 0.60 * s)
        + 0.50 * h * (1.0 + 0.70 * xi)
        + 0.35 * xi * yi * (1.0 - 0.30 * s)
    ) / (1.0 + 0.40 * yi * yi)

    amps = (
        m_s
        * (
            1.20 * np.tanh(0.85 * z_rel + 0.25 * _CONTRAST_SHIFTS)
            + 0.55 * cross_term
            + 0.45 * g_h * _HIST_COUPLINGS
        )
        + 0.35 * (yi - 0.50 * s) / (1.0 + 0.60 * h * h)
    )

    return probs, amps


def compute_update(
    u_center: Sequence[float],
    state_s: float,
    hist_h: float,
    grad_basis: Sequence[torch.Tensor],
    eta: float = 1e-4,
    stoch_rng: Any = None,
    K: int | None = 64,
) -> torch.Tensor:
    """Compute a single parameter update dw in R^P for the sealed third-party operator."""
    if len(grad_basis) != 4:
        raise ValueError(f"grad_basis must have length 4, got {len(grad_basis)}")

    probs, amps = _operator_components(u_center, state_s, hist_h)

    if K is None:
        freqs = probs
    else:
        k_int = int(K)
        if k_int <= 0:
            raise ValueError(f"K must be positive or None, got {K}")
        if stoch_rng is not None:
            counts = stoch_rng.multinomial(k_int, probs)
            freqs = np.asarray(counts, dtype=np.float64) / float(k_int)
        else:
            counts = _deterministic_counts(probs, k_int)
            freqs = counts.astype(np.float64) / float(k_int)

    weights = 4.0 * freqs * amps

    ref = grad_basis[0]
    g_tot = torch.zeros_like(ref)
    for i in range(4):
        g_tot = g_tot + float(weights[i]) * grad_basis[i]

    g_norm = torch.linalg.vector_norm(g_tot.to(torch.float32))
    if float(g_norm.item()) > _NORM_CLIP:
        g_tot = g_tot * (_NORM_CLIP / float(g_norm.item()))

    dw = (-float(eta)) * g_tot
    return dw.to(device=ref.device, dtype=ref.dtype)


def _project_update(dw: torch.Tensor, Q_sub: torch.Tensor) -> np.ndarray:
    z = torch.matmul(dw.to(device=Q_sub.device, dtype=Q_sub.dtype), Q_sub)
    return z.detach().cpu().numpy().astype(np.float64)


def _compute_r2(z_pred: np.ndarray, z_true: np.ndarray) -> float:
    ss_res = float(np.sum((z_pred - z_true) ** 2))
    ss_tot = float(np.sum((z_true - np.mean(z_true, axis=0, keepdims=True)) ** 2))
    return float(1.0 - ss_res / (ss_tot + 1e-30))


def _cos_and_rel_mag(v_pred: np.ndarray, v_true: np.ndarray) -> Tuple[float, float]:
    n_pred = float(np.linalg.norm(v_pred))
    n_true = float(np.linalg.norm(v_true))
    cos = float(np.dot(v_pred, v_true) / (n_pred * n_true + 1e-30))
    rel_mag = float(abs(n_pred - n_true) / (n_true + 1e-30))
    return cos, rel_mag


def grade_blind_submission(
    pred_fn: Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]],
    grad_basis: Sequence[torch.Tensor],
    Q_sub: torch.Tensor,
    eta: float = 1e-4,
    seed: int = 202612,
) -> Dict[str, Any]:
    """Grade a blind surrogate submission against the sealed third-party operator."""
    rng = np.random.default_rng(int(seed))
    state_slices = [(-0.7, "s_-0.7"), (0.0, "s_0.0"), (0.7, "s_+0.7")]

    # 1. 24 unseen (x, y, s, h) points spanning 3 unseen state slices
    x_rows = []
    slice_indices: Dict[str, list[int]] = {label: [] for _, label in state_slices}
    for s_val, label in state_slices:
        for _ in range(8):
            idx = len(x_rows)
            xyh = rng.uniform(-0.85, 0.85, size=3)
            x_rows.append([float(xyh[0]), float(xyh[1]), float(s_val), float(xyh[2])])
            slice_indices[label].append(idx)

    X_test = np.asarray(x_rows, dtype=np.float64)  # [24, 4]
    Z_pred_raw, Z_std_raw = pred_fn(X_test)
    Z_pred = np.asarray(Z_pred_raw, dtype=np.float64)
    Z_std = np.asarray(Z_std_raw, dtype=np.float64)

    d_sub = int(Q_sub.shape[1])
    if Z_pred.shape != (24, d_sub) or Z_std.shape != (24, d_sub):
        raise ValueError(
            f"pred_fn returned shapes {Z_pred.shape}, {Z_std.shape}; expected ({24}, {d_sub})"
        )

    Z_true = np.zeros((24, d_sub), dtype=np.float64)
    for i in range(24):
        dw_true = compute_update(
            X_test[i, :2],
            float(X_test[i, 2]),
            float(X_test[i, 3]),
            grad_basis,
            eta=eta,
            stoch_rng=None,
            K=None,
        )
        Z_true[i] = _project_update(dw_true, Q_sub)

    param_r2 = _compute_r2(Z_pred, Z_true)
    cos_list = []
    rel_mag_list = []
    for i in range(24):
        c_i, rm_i = _cos_and_rel_mag(Z_pred[i], Z_true[i])
        cos_list.append(c_i)
        rel_mag_list.append(rm_i)
    dir_cos = float(np.mean(cos_list))
    rel_mag_err = float(np.mean(rel_mag_list))

    per_state_r2: Dict[str, float] = {}
    for _, label in state_slices:
        idxs = slice_indices[label]
        per_state_r2[label] = _compute_r2(Z_pred[idxs], Z_true[idxs])

    # 2. Exact finite-difference derivatives (h_fd = 0.12) at (0, 0, 0, 0)
    h_fd = 0.12
    stencil_defs = {
        "dx": (
            [
                ([+h_fd, 0.0, 0.0, 0.0], +1.0),
                ([-h_fd, 0.0, 0.0, 0.0], -1.0),
            ],
            2.0 * h_fd,
        ),
        "dy": (
            [
                ([0.0, +h_fd, 0.0, 0.0], +1.0),
                ([0.0, -h_fd, 0.0, 0.0], -1.0),
            ],
            2.0 * h_fd,
        ),
        "ds": (
            [
                ([0.0, 0.0, +h_fd, 0.0], +1.0),
                ([0.0, 0.0, -h_fd, 0.0], -1.0),
            ],
            2.0 * h_fd,
        ),
        "dh": (
            [
                ([0.0, 0.0, 0.0, +h_fd], +1.0),
                ([0.0, 0.0, 0.0, -h_fd], -1.0),
            ],
            2.0 * h_fd,
        ),
        "dxy": (
            [
                ([+h_fd, +h_fd, 0.0, 0.0], +1.0),
                ([+h_fd, -h_fd, 0.0, 0.0], -1.0),
                ([-h_fd, +h_fd, 0.0, 0.0], -1.0),
                ([-h_fd, -h_fd, 0.0, 0.0], +1.0),
            ],
            4.0 * h_fd * h_fd,
        ),
        "dxh": (
            [
                ([+h_fd, 0.0, 0.0, +h_fd], +1.0),
                ([+h_fd, 0.0, 0.0, -h_fd], -1.0),
                ([-h_fd, 0.0, 0.0, +h_fd], -1.0),
                ([-h_fd, 0.0, 0.0, -h_fd], +1.0),
            ],
            4.0 * h_fd * h_fd,
        ),
        "dxs": (
            [
                ([+h_fd, 0.0, +h_fd, 0.0], +1.0),
                ([+h_fd, 0.0, -h_fd, 0.0], -1.0),
                ([-h_fd, 0.0, +h_fd, 0.0], -1.0),
                ([-h_fd, 0.0, -h_fd, 0.0], +1.0),
            ],
            4.0 * h_fd * h_fd,
        ),
    }

    fd_points = []
    fd_slices: Dict[str, Tuple[list[Tuple[int, float]], float]] = {}
    for name, (terms, denom) in stencil_defs.items():
        indexed_terms = []
        for pt, coeff in terms:
            indexed_terms.append((len(fd_points), coeff))
            fd_points.append(pt)
        fd_slices[name] = (indexed_terms, denom)

    X_fd = np.asarray(fd_points, dtype=np.float64)
    Z_fd_pred_raw, _ = pred_fn(X_fd)
    Z_fd_pred = np.asarray(Z_fd_pred_raw, dtype=np.float64)

    Z_fd_true = np.zeros((len(fd_points), d_sub), dtype=np.float64)
    for i, pt in enumerate(fd_points):
        dw_fd = compute_update(
            pt[:2],
            float(pt[2]),
            float(pt[3]),
            grad_basis,
            eta=eta,
            stoch_rng=None,
            K=None,
        )
        Z_fd_true[i] = _project_update(dw_fd, Q_sub)

    derivatives: Dict[str, Dict[str, float]] = {}
    for name, (indexed_terms, denom) in fd_slices.items():
        d_pred = np.zeros(d_sub, dtype=np.float64)
        d_true = np.zeros(d_sub, dtype=np.float64)
        for idx, coeff in indexed_terms:
            d_pred += coeff * Z_fd_pred[idx]
            d_true += coeff * Z_fd_true[idx]
        d_pred /= denom
        d_true /= denom
        d_cos, d_rm = _cos_and_rel_mag(d_pred, d_true)
        derivatives[name] = {
            "cos": float(d_cos),
            "rel_mag_err": float(d_rm),
        }

    # 3. Stochastic calibration on 8 fresh K=128 draws per test point
    n_draws = 8
    stoch_rng = np.random.default_rng(int(seed) + 7919)
    Z_draws = np.zeros((24, n_draws, d_sub), dtype=np.float64)
    for i in range(24):
        for r in range(n_draws):
            dw_s = compute_update(
                X_test[i, :2],
                float(X_test[i, 2]),
                float(X_test[i, 3]),
                grad_basis,
                eta=eta,
                stoch_rng=stoch_rng,
                K=128,
            )
            Z_draws[i, r] = _project_update(dw_s, Q_sub)

    Z_std_safe = np.maximum(Z_std, 1e-12)
    err = Z_draws - Z_pred[:, None, :]
    in_ci95 = np.abs(err) <= (1.96 * Z_std_safe[:, None, :])
    cov95 = float(np.mean(in_ci95))

    emp_std = np.std(Z_draws, axis=1, ddof=1)  # [24, d_sub]
    width_to_true_std = float(np.mean(Z_std_safe) / (np.mean(emp_std) + 1e-30))

    nll = 0.5 * (
        np.log(2.0 * math.pi * (Z_std_safe[:, None, :] ** 2))
        + (err / Z_std_safe[:, None, :]) ** 2
    )
    gaussian_nll = float(np.mean(nll))

    return {
        "param_R2": float(param_r2),
        "dir_cos": float(dir_cos),
        "rel_mag_err": float(rel_mag_err),
        "per_state_R2": per_state_r2,
        "derivatives": derivatives,
        "cov95": float(cov95),
        "width_to_true_std": float(width_to_true_std),
        "gaussian_nll": float(gaussian_nll),
    }
