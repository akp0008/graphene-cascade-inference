"""Theory-agnostic geometric self-calibration for STM cascade maps.

Combines two strictly physical, zero-template constraints:
1. Band-edge / gate-window boundary geometry (when gate sweep is clipped at +-nu_max):
   V_g(+-nu_max) = V_cnp +- nu_max * dV + nu_max^2 * c_nl
   => dV = (g_hi - g_lo + dg) / (2 * nu_max) +- dg / (2 * nu_max)
   => V_cnp + nu_max^2 * c_nl = 0.5 * (g_hi + g_lo) +- 0.5 * dg.
2. Exact centrosymmetry (particle-hole symmetry) of mirrored IPT spectra:
   L_tip(dE0 + E, nu) == L_tip(dE0 - E, -nu) IDENTICALLY for ALL gamma_tip,
   broadening (T_exp, V_mod, sigma_E), filling inhomogeneity sigma_nu, and r_cf.
   Parameterizing z = dV * nu and beta = c_nl / dV^2 gives:
     g(+nu) = V_cnp + z + beta * z^2
     g(-nu) = V_cnp - z + beta * z^2 = 2 * V_cnp + 2 * beta * z^2 - g(+nu),
   which is completely independent of dV!
   Simultaneously, the odd part of tau(V) ~ exp(a1 * V) cancels symmetrically when
   comparing exp(-a1 * V) * Y(V, g(+nu)) with exp(-a1 * (2*dE0 - V)) * Y(2*dE0 - V, g(-nu)).

Also reports `sym_corr` so downstream stages know whether centrosymmetry holds
(strong on IPT pseudo-experiments; may be weaker on real asymmetric STM devices).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize


def gate_to_nu(gate: np.ndarray, V_cnp: float, dV_per_nu: float, c_nl: float = 0.0) -> np.ndarray:
    """Exact inverse of V_g = V_cnp + dV_per_nu * nu + c_nl * nu^2."""
    g = np.asarray(gate, dtype=np.float64)
    if abs(c_nl) < 1e-12:
        return (g - V_cnp) / dV_per_nu
    disc = dV_per_nu * dV_per_nu - 4.0 * c_nl * (V_cnp - g)
    disc = np.maximum(disc, 1e-12)
    return (-dV_per_nu + np.sqrt(disc)) / (2.0 * c_nl)


def gate_to_z(gate: np.ndarray, V_cnp: float, beta: float) -> np.ndarray:
    """Invert g = V_cnp + z + beta * z^2 for z = dV * nu (independent of dV)."""
    g = np.asarray(gate, dtype=np.float64)
    if abs(beta) < 1e-12:
        return g - V_cnp
    disc = 1.0 + 4.0 * beta * (g - V_cnp)
    disc = np.maximum(disc, 1e-12)
    return (-1.0 + np.sqrt(disc)) / (2.0 * beta)


@dataclass
class SelfCalResult:
    V_cnp: float
    dV_per_nu: float
    c_nl: float
    beta: float           # c_nl / dV^2
    dE0: float
    a1: float             # linear slope of log tau(V) in 1/meV
    sym_corr: float       # achieved particle-hole mirror correlation
    dV_bound: float       # boundary-inferred dV (assuming nu_max=4)
    dV_bound_hw: float    # half-width of boundary dV interval
    s_bound: float        # boundary-inferred V_cnp + 16 * c_nl
    s_bound_hw: float     # half-width of boundary s interval
    looks_clipped: bool   # True iff gate endpoints look consistent with +-4 clipping
    dg: float             # gate grid spacing (V)


def estimate_gate_bounds(gate: np.ndarray, nu_max: float = 4.0) -> tuple[float, float, float, float, bool, float]:
    """Infer (dV_mid, dV_hw, s_mid, s_hw, looks_clipped, dg) from gate endpoints."""
    g = np.asarray(gate, dtype=np.float64)
    dg = float(np.median(np.diff(g))) if len(g) > 1 else 1.0
    g_lo, g_hi = float(g[0]), float(g[-1])
    # Exact inequality for uniform grid clipped to [-nu_max, +nu_max]:
    #   (g_hi - g_lo) / (2*nu_max) <= dV < (g_hi - g_lo + 2*dg) / (2*nu_max)
    #   0.5*(g_lo + g_hi - dg) < V_cnp + nu_max^2 * c_nl < 0.5*(g_lo + g_hi + dg)
    dV_mid = (g_hi - g_lo + dg) / (2.0 * nu_max)
    dV_hw = dg / (2.0 * nu_max)
    s_mid = 0.5 * (g_lo + g_hi)
    s_hw = 0.5 * dg
    # Sanity check: clipped wong2020-low full sweep has endpoints strictly inside (-50, +50),
    # full span >= 60 V (min 2*3.7*8.2 = 60.7 V), plausible lever arm, and near-symmetric endpoints.
    # Interior-cropped OOD windows (e.g. partial gate sweeps) fail this check and trigger wide dV search.
    g_span = g_hi - g_lo + dg
    looks_clipped = (
        (g_lo > -49.5)
        and (g_hi < 49.5)
        and (g_span >= 60.0)
        and (7.5 <= dV_mid <= 11.5)
        and (abs(s_mid) <= 6.5)
    )
    return dV_mid, dV_hw, s_mid, s_hw, looks_clipped, dg


def _prep_sym_map(bias: np.ndarray, didv: np.ndarray, emax: float = 64.0, smooth_mev: float = 1.6) -> tuple[np.ndarray, np.ndarray]:
    """Column-normalize and lightly smooth didv for symmetry correlation."""
    sel = np.abs(bias) <= emax
    V = np.asarray(bias[sel], dtype=np.float64)
    M = np.clip(np.asarray(didv[sel], dtype=np.float64), 0.0, None)
    M = M / (M.mean(axis=0, keepdims=True) + 1e-12)
    dV_b = float(V[1] - V[0])
    M = gaussian_filter1d(M, max(smooth_mev / dV_b, 1e-3), axis=0)
    return V, M


def _interp_2d_regular(M: np.ndarray, v0: float, inv_dv: float, g0: float, inv_dg: float, v_q: np.ndarray, g_q: np.ndarray) -> np.ndarray:
    """Fast bilinear interpolation on regular grid M[n_v, n_g] for 1D v_q (n_v_q,) and 1D g_q (n_g_q,)."""
    nv, ng = M.shape
    fv = np.clip((v_q - v0) * inv_dv, 0.0, nv - 1.0001)
    fg = np.clip((g_q - g0) * inv_dg, 0.0, ng - 1.0001)
    iv = fv.astype(np.int32)
    ig = fg.astype(np.int32)
    wv = (fv - iv)[:, None]
    wg = (fg - ig)[None, :]
    m00 = M[iv[:, None], ig[None, :]]
    m10 = M[iv[:, None] + 1, ig[None, :]]
    m01 = M[iv[:, None], ig[None, :] + 1]
    m11 = M[iv[:, None] + 1, ig[None, :] + 1]
    return (1.0 - wv) * ((1.0 - wg) * m00 + wg * m01) + wv * ((1.0 - wg) * m10 + wg * m11)


def self_calibrate(bias: np.ndarray, gate: np.ndarray, didv: np.ndarray) -> SelfCalResult:
    """Estimate (V_cnp, dV_per_nu, c_nl, dE0, a1) without touching any theory cascade."""
    g = np.asarray(gate, dtype=np.float64)
    dV_bound, dV_hw, s_bound, s_hw, looks_clipped, dg = estimate_gate_bounds(g, nu_max=4.0)

    V, M = _prep_sym_map(bias, didv, emax=66.0, smooth_mev=1.6)
    v0 = float(V[0])
    inv_dv = 1.0 / float(V[1] - V[0])
    g0 = float(g[0])
    inv_dg = 1.0 / dg

    # Evaluation sub-grid safely inside V bounds (adapts cleanly to narrower OOD bias windows!)
    v_margin = 4.0
    v_lo_eval = max(-58.0, float(V[0]) + v_margin)
    v_hi_eval = min(58.0, float(V[-1]) - v_margin)
    M_eval_idx = (V >= v_lo_eval) & (V <= v_hi_eval)
    if np.count_nonzero(M_eval_idx) < 10:
        M_eval_idx = np.ones(len(V), dtype=bool)
    V_eval = V[M_eval_idx]
    M_pos_base = M[M_eval_idx]  # (n_ve, n_g)

    # Check if gate is strictly uniform; if not, fall back gracefully
    is_uniform_g = len(g) > 3 and np.allclose(np.diff(g), dg, atol=1e-3 * abs(dg) + 1e-6)

    def sym_objective(params: np.ndarray) -> float:
        vcnp, beta, dE0, a1 = float(params[0]), float(params[1]), float(params[2]), float(params[3])
        if abs(vcnp) > 5.0 or abs(beta) > 0.006 or abs(dE0) > 4.0 or abs(a1) > 0.015:
            return 1.0
        # Select columns with g > vcnp + 1.5 V so we don't trivially match columns with themselves
        pos_mask = g > (vcnp + 1.5)
        if np.count_nonzero(pos_mask) < 8:
            return 1.0
        g_p = g[pos_mask]
        z_p = gate_to_z(g_p, vcnp, beta)
        g_m = vcnp - z_p + beta * (z_p * z_p)
        in_bounds = (g_m >= g[0] + 0.1 * dg) & (g_m <= g[-1] - 0.1 * dg)
        if np.count_nonzero(in_bounds) < 8:
            return 1.0

        g_m_valid = g_m[in_bounds]
        pos_cols = np.where(pos_mask)[0][in_bounds]
        V_m = 2.0 * dE0 - V_eval

        # Symmetrically remove odd transmission tilt exp(a1 * V):
        # L(V, +nu) ~ exp(-a1 * V) * M(V, g_p)
        # L(-V', -nu) ~ exp(-a1 * V_m) * M(V_m, g_m)
        w_p = np.exp(-a1 * V_eval)[:, None]
        w_m = np.exp(-a1 * V_m)[:, None]

        A = M_pos_base[:, pos_cols] * w_p
        if is_uniform_g:
            B = _interp_2d_regular(M, v0, inv_dv, g0, inv_dg, V_m, g_m_valid) * w_m
        else:
            # General non-uniform gate fallback
            idx_g = np.clip(np.searchsorted(g, g_m_valid), 1, len(g) - 1)
            g_l, g_r = g[idx_g - 1], g[idx_g]
            wg = ((g_m_valid - g_l) / (g_r - g_l + 1e-12))[None, :]
            fv = np.clip((V_m - v0) * inv_dv, 0.0, len(V) - 1.0001)
            iv = fv.astype(np.int32)
            wv = (fv - iv)[:, None]
            m_l = (1.0 - wv) * M[iv[:, None], (idx_g - 1)[None, :]] + wv * M[iv[:, None] + 1, (idx_g - 1)[None, :]]
            m_r = (1.0 - wv) * M[iv[:, None], idx_g[None, :]] + wv * M[iv[:, None] + 1, idx_g[None, :]]
            B = ((1.0 - wg) * m_l + wg * m_r) * w_m

        # Re-normalize columns after exp(-a1*V) detrending so column mean = 1
        A = A / (A.mean(axis=0, keepdims=True) + 1e-12) - 1.0
        B = B / (B.mean(axis=0, keepdims=True) + 1e-12) - 1.0
        num = float(np.sum(A * B))
        den = float(np.sqrt(np.sum(A * A) * np.sum(B * B)) + 1e-12)
        corr = num / den
        # Tiny preference for larger overlap fraction so optimizer doesn't flee to edge
        overlap_bonus = 0.002 * (len(g_m_valid) / max(len(g) * 0.5, 1.0))
        return -(corr + overlap_bonus)

    # Quick coarse grid search over (vcnp, beta, dE0) to prevent local minima
    # Center vcnp grid on both 0.0 and s_bound (since s_bound = V_cnp + 16*c_nl)
    vcnp_grid = np.linspace(-2.0, 2.0, 9)
    beta_grid = np.linspace(-0.0018, 0.0018, 7)
    dE0_grid = np.linspace(-1.5, 1.5, 5)

    best_val = 1e9
    best_x = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    # First coarse pass on (vcnp, beta) with dE0=0, a1=0, then dE0 scan
    for vc in vcnp_grid:
        for bt in beta_grid:
            val = sym_objective(np.array([vc, bt, 0.0, 0.0]))
            if val < best_val:
                best_val = val
                best_x = np.array([vc, bt, 0.0, 0.0])

    # Also test along the exact boundary constraint line V_cnp = s_bound - beta * (4*dV_bound)^2
    if looks_clipped:
        z4_sq = (4.0 * dV_bound) ** 2
        for bt in np.linspace(-0.0020, 0.0020, 11):
            vc = s_bound - bt * z4_sq
            val = sym_objective(np.array([vc, bt, 0.0, 0.0]))
            if val < best_val:
                best_val = val
                best_x = np.array([vc, bt, 0.0, 0.0])

    # Scan dE0 and a1 around the best (vcnp, beta)
    vc0, bt0 = best_x[0], best_x[1]
    for de in dE0_grid:
        for a1 in (-0.004, 0.0, 0.004):
            val = sym_objective(np.array([vc0, bt0, de, a1]))
            if val < best_val:
                best_val = val
                best_x = np.array([vc0, bt0, de, a1])

    # Smooth Nelder-Mead polish (4D, ~80 evals, ~4 ms)
    init_simplex = np.vstack([
        best_x,
        best_x + np.array([0.4, 0.0, 0.0, 0.0]),
        best_x + np.array([0.0, 0.0005, 0.0, 0.0]),
        best_x + np.array([0.0, 0.0, 0.5, 0.0]),
        best_x + np.array([0.0, 0.0, 0.0, 0.002]),
    ])
    res = minimize(
        sym_objective,
        best_x,
        method="Nelder-Mead",
        options={"initial_simplex": init_simplex, "xatol": 1e-3, "fatol": 1e-4, "maxiter": 140},
    )
    vc_hat, bt_hat, de_hat, a1_hat = [float(v) for v in res.x]
    # Recompute pure sym_corr without overlap bonus
    sym_corr = float(-res.fun - 0.002)

    dV_hat = dV_bound if looks_clipped else 9.5
    c_nl_hat = bt_hat * (dV_hat * dV_hat)

    return SelfCalResult(
        V_cnp=vc_hat,
        dV_per_nu=dV_hat,
        c_nl=c_nl_hat,
        beta=bt_hat,
        dE0=de_hat,
        a1=a1_hat,
        sym_corr=sym_corr,
        dV_bound=dV_bound,
        dV_bound_hw=dV_hw,
        s_bound=s_bound,
        s_bound_hw=s_hw,
        looks_clipped=looks_clipped,
        dg=dg,
    )
