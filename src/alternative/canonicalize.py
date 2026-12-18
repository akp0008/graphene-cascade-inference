"""Model-free group-equivariant self-canonicalization of distorted TBG STM cascade maps.

Eliminates instrumental distortions WITHOUT consulting the 86 theory templates:
  1. Multiplicative per-column gains (setpoint s(V_g), col_jitter, tip glitches) via
     robust integral/current normalization (never differentiating current at fine scales).
  2. (V_cnp, beta = c_nl / dV_per_nu^2, dE0, alpha1 = odd log-transmission slope) via
     exact particle-hole centrosymmetry L_tip(dE0 + E, nu) == L_tip(dE0 - E, -nu),
     which holds identically for ALL tip-induced gating gamma_tip, all broadenings,
     all r_cf, and all 86 mirrored IPT theories.
  3. Tip-induced gating gamma_tip via shear-equivariant central Radon transform along
     the Fermi-pinned ridge E = gamma * z: because argmax_gamma R(T_{-gamma} M) is
     equivariant under shear, T_{-hat_gamma} M cancels gamma_tip exactly even if a
     weakly correlated theory has a non-zero intrinsic Radon slope.
  4. Gate lever arm dV_per_nu handled in two complementary ways:
     - strictly scale-invariant features (Mellin transform + dimensionless ratios, in features.py);
     - dual canonical frames: unbiased band-edge span frame (when full [-4, 4] band is observed)
       AND endpoint-free nominal/interior-period frames for OOD cropped-window resilience.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize


DV_NOMINAL = 9.5  # V per unit nu (nominal reported calibration)


@dataclass
class CanonicalResult:
    """Output of model-free self-canonicalization for one STM map."""

    # Estimated calibration / nuisance parameters (purely model-free)
    v_cnp: float
    beta: float                 # c_nl / dV_per_nu^2  [1/V]
    dE0: float                  # bias offset [mV]
    alpha1: float               # odd log-transmission linear slope [1/mV]
    gamma_slope: float          # tip-gating shear [mV / V] (approx gamma_tip / dV_per_nu)
    dv_span: float              # unbiased band-edge scale estimate (z_hi - z_lo + dVg) / 8
    dv_eff: float               # effective scale used for primary canonical grid
    edges_look_full: bool       # heuristic check whether [-4, 4] edges appear uncropped

    # Label-free quality / symmetry diagnostics
    sym_corr: float             # Pearson corr between map and its PH reflection
    sym_resid: float            # RMS PH-antisymmetric residual (noise / PH-breaking proxy)
    radon_sharpness: float      # peak z-score of central Radon transform
    noise_hf: float             # high-frequency bias noise estimate (MAD of 2nd diff)
    glitch_frac: float          # fraction of columns with anomalous gain
    n_gate_raw: int
    z_lo: float
    z_hi: float

    # Canonical PH-symmetrized maps (half-plane z >= 0 carries 100% of PH-symmetric signal)
    E_grid: np.ndarray          # (nE,) e.g. [-66, 66] mV
    nu_grid: np.ndarray         # (nNu,) e.g. [0.0, 3.85]
    M_span: np.ndarray          # (2, nE, nNu): fine (1.5 meV) & coarse (4.0 meV) on span frame
    M_nom: np.ndarray           # (2, nE, nNu): fine & coarse on nominal z/9.5 frame (endpoint-free)
    M_core: np.ndarray          # (2, nE_c, nNu_c): interior core (|E|<=46 mV, nu<=2.8) partial-window safe
    I_span: np.ndarray          # (nE_I, nNu): PH-symmetrized cumulative current CDF on span frame
    I_nom: np.ndarray           # (nE_I, nNu): PH-symmetrized cumulative current CDF on nom frame
    E_grid_I: np.ndarray        # (nE_I,)
    E_grid_core: np.ndarray     # (nE_c,)
    nu_grid_core: np.ndarray    # (nNu_c,)

    # Un-rescaled desheared PH-symmetric map on physical z >= 0 (for Mellin & invariant geometry)
    z_pos_grid: np.ndarray      # (nZ,) uniform z in [0, z_max_avail]
    M_phys_fine: np.ndarray     # (nE, nZ)
    M_phys_coarse: np.ndarray   # (nE, nZ)
    I_phys: np.ndarray          # (nE_I, nZ)


def gate_to_z(gate: np.ndarray, v_cnp: float, beta: float) -> np.ndarray:
    """Invert V_g = V_cnp + z + beta * z^2 for z = dV_per_nu * nu."""
    dg = np.asarray(gate, dtype=np.float64) - v_cnp
    if abs(beta) < 1e-8:
        return dg
    disc = np.maximum(1.0 + 4.0 * beta * dg, 0.05)
    return (-1.0 + np.sqrt(disc)) / (2.0 * beta)


def z_to_gate(z: np.ndarray, v_cnp: float, beta: float) -> np.ndarray:
    """Forward V_g(z) = V_cnp + z + beta * z^2."""
    zz = np.asarray(z, dtype=np.float64)
    return v_cnp + zz + beta * (zz * zz)


def _bilinear_uniform(
    M: np.ndarray,
    x0: float,
    dx: float,
    y0: float,
    dy: float,
    xq: np.ndarray,
    yq: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fast vectorized bilinear interpolation on a uniform 2D grid M[ix, iy].

    Returns (values, in_bounds_mask) where out-of-bounds points are edge-clamped.
    """
    nx, ny = M.shape
    fx = (xq - x0) / dx
    fy = (yq - y0) / dy
    in_b = (fx >= 0.0) & (fx <= nx - 1.0) & (fy >= 0.0) & (fy <= ny - 1.0)

    fx_c = np.clip(fx, 0.0, nx - 1.0 - 1e-9)
    fy_c = np.clip(fy, 0.0, ny - 1.0 - 1e-9)
    ix = fx_c.astype(np.int64)
    iy = fy_c.astype(np.int64)
    tx = fx_c - ix
    ty = fy_c - iy

    v00 = M[ix, iy]
    v10 = M[ix + 1, iy]
    v01 = M[ix, iy + 1]
    v11 = M[ix + 1, iy + 1]
    val = (1.0 - tx) * ((1.0 - ty) * v00 + ty * v01) + tx * ((1.0 - ty) * v10 + ty * v11)
    return val, in_b


def _bilinear_general(
    M: np.ndarray,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    xq: np.ndarray,
    yq: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Bilinear interpolation supporting both uniform (fast path) and non-uniform sorted axes."""
    nx, ny = M.shape
    x_unif = nx > 1 and np.allclose(np.diff(x_axis), x_axis[1] - x_axis[0], rtol=1e-3, atol=1e-4)
    y_unif = ny > 1 and np.allclose(np.diff(y_axis), y_axis[1] - y_axis[0], rtol=1e-3, atol=1e-4)
    if x_unif and y_unif:
        return _bilinear_uniform(
            M, float(x_axis[0]), float(x_axis[1] - x_axis[0]),
            float(y_axis[0]), float(y_axis[1] - y_axis[0]), xq, yq,
        )

    in_b = (xq >= x_axis[0]) & (xq <= x_axis[-1]) & (yq >= y_axis[0]) & (yq <= y_axis[-1])
    xc = np.clip(xq, x_axis[0], x_axis[-1])
    yc = np.clip(yq, y_axis[0], y_axis[-1])
    ix = np.clip(np.searchsorted(x_axis, xc, side="right") - 1, 0, nx - 2)
    iy = np.clip(np.searchsorted(y_axis, yc, side="right") - 1, 0, ny - 2)
    tx = (xc - x_axis[ix]) / (x_axis[ix + 1] - x_axis[ix] + 1e-12)
    ty = (yc - y_axis[iy]) / (y_axis[iy + 1] - y_axis[iy] + 1e-12)
    v00 = M[ix, iy]
    v10 = M[ix + 1, iy]
    v01 = M[ix, iy + 1]
    v11 = M[ix + 1, iy + 1]
    val = (1.0 - tx) * ((1.0 - ty) * v00 + ty * v01) + tx * ((1.0 - ty) * v10 + ty * v11)
    return val, in_b


def _normalize_photometry(
    bias: np.ndarray,
    didv: np.ndarray,
    current: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Eliminate per-column gain (setpoint, col_jitter, glitches) and construct clean CDF.

    Note on scientific integrity: current is used ONLY for robust integral normalization and
    broad-scale CDF quantiles (never finite-differenced to replace didv).
    Returns (G_norm, F_cdf, noise_hf, glitch_frac).
    """
    V = np.asarray(bias, dtype=np.float64)
    G = np.asarray(didv, dtype=np.float64).copy()
    if not np.all(np.isfinite(G)):
        med = np.nanmedian(G)
        G = np.where(np.isfinite(G), G, med if np.isfinite(med) else 0.0)

    # Ensure bias is ascending
    G_pos = np.clip(G, 0.0, None)
    core = np.abs(V) <= min(68.0, float(np.max(np.abs(V))))
    col_mean_g = np.mean(G_pos[core], axis=0)
    col_mean_g = np.where(col_mean_g > 1e-12, col_mean_g, np.median(col_mean_g) + 1e-12)

    # Estimate glitch fraction from log-gain outliers across columns
    log_g = np.log(col_mean_g)
    med_lg = np.median(log_g)
    mad_lg = np.median(np.abs(log_g - med_lg)) + 1e-6
    glitch_frac = float(np.mean(np.abs(log_g - med_lg) > max(4.0 * 1.4826 * mad_lg, 0.35)))

    use_current = False
    F_cdf = None
    if current is not None and current.shape == G.shape and np.all(np.isfinite(current)):
        I = np.asarray(current, dtype=np.float64)
        # Window-averaged endpoints suppress white current noise by ~4x
        hi_mask = V >= V[-1] - 10.0
        lo_mask = V <= V[0] + 10.0
        I_hi = np.median(I[hi_mask], axis=0)
        I_lo = np.median(I[lo_mask], axis=0)
        dI = I_hi - I_lo
        if np.median(dI) > 1e-6:
            corr_gi = np.corrcoef(dI, col_mean_g)[0, 1] if len(dI) > 3 else 1.0
            if np.isfinite(corr_gi) and corr_gi > 0.65:
                use_current = True
                # Robust per-column gain: use dI where column gain isn't severely suppressed
                dI_rel = dI / (np.median(dI) + 1e-12)
                g_scale = np.where(
                    dI_rel > 0.25,
                    dI * (1e3 / max(float(V[-1] - V[0]), 1.0)),
                    col_mean_g,
                )
                G_norm = G_pos / (g_scale[None, :] + 1e-12)
                # Re-anchor global mean on core to ~1 (preserves pink-cancelled relative column gains)
                G_norm = G_norm / (np.mean(G_norm[core]) + 1e-12)

                # Smooth cumulative distribution function F(V, V_g) in [0, 1]
                dV = float(V[1] - V[0])
                I_sm = gaussian_filter1d(I, max(2.0 / dV, 0.5), axis=0)
                I_bot = I_sm[0:1, :]
                I_span = np.maximum(I_sm[-1:, :] - I_bot, 1e-9)
                F_cdf = np.clip((I_sm - I_bot) / I_span, 0.0, 1.0)
                # For extreme low-gain glitch columns, fall back to integrated G_norm for CDF
                low_gain = dI_rel <= 0.25
                if np.any(low_gain):
                    cg = np.cumsum(G_norm[:, low_gain], axis=0)
                    F_cdf[:, low_gain] = cg / (cg[-1:, :] + 1e-12)

    if not use_current:
        G_norm = G_pos / (col_mean_g[None, :] + 1e-12)
        cg = np.cumsum(G_norm, axis=0)
        F_cdf = cg / (cg[-1:, :] + 1e-12)

    # Label-free high-frequency noise estimate via 2nd finite difference along bias
    d2 = G_norm[2:, :] - 2.0 * G_norm[1:-1, :] + G_norm[:-2, :]
    noise_hf = float(np.median(np.abs(d2)) / (0.6745 * np.sqrt(6.0)))
    return G_norm, F_cdf, noise_hf, glitch_frac


def _fit_centrosymmetry(
    V: np.ndarray,
    gate: np.ndarray,
    G_norm: np.ndarray,
) -> Tuple[float, float, float, float, float, float]:
    """Model-free 4-parameter centrosymmetry alignment: (v_cnp, beta, dE0, alpha1).

    Uses Legendre-orthogonal coordinates (v0, beta) where v_cnp = v0 - (1/3)*beta*H^2,
    eliminating the collinear valley between v_cnp and quadratic gate curvature beta.
    Solves odd log-transmission slope alpha1 in closed form at every evaluation.
    Supports BOTH full symmetric windows AND strongly asymmetric / partial STM windows
    by evaluating PH reflection over the true symmetric overlap around v_cnp (requiring
    z_sym >= 6.5 V so tiny windows cannot cheat), plus automatic multi-start rescue
    whenever sym_corr < 0.93 (eliminating half-period +-4.8 V local minima).
    Returns (v_cnp, beta, dE0, alpha1, sym_corr, sym_resid).
    """
    dV = float(V[1] - V[0])
    Gs = gaussian_filter1d(G_norm, max(1.6 / dV, 0.5), axis=0)
    # Mild gate smoothing (0.4 col) inside symmetry search suppresses aliasing across sharp first-order resets
    Gs_sym = gaussian_filter1d(Gs, 0.4, axis=1)

    g_min, g_max = float(gate[0]), float(gate[-1])
    v_mid = 0.5 * (g_min + g_max)
    H_g = 0.5 * (g_max - g_min)
    e_lim = min(56.0, float(np.min(np.abs([V[0], V[-1]]))) - 3.5)
    e_lim = max(e_lim, 20.0)
    # Minimum symmetric overlap half-width [V] required so PH correlation cannot cheat on 2 columns
    z_min_req = min(6.5, 0.35 * H_g)

    # Pre-check axis uniformity ONCE (avoids 100s of repeated np.allclose checks)
    nx, ny = Gs_sym.shape
    is_unif = (
        nx > 1
        and ny > 1
        and bool(np.allclose(np.diff(V), V[1] - V[0], rtol=1e-3, atol=1e-4))
        and bool(np.allclose(np.diff(gate), gate[1] - gate[0], rtol=1e-3, atol=1e-4))
    )
    v0_g, dv_g = float(V[0]), float(V[1] - V[0])
    g0_g, dg_g = float(gate[0]), float(gate[1] - gate[0])
    Ls_sym = np.log(np.clip(Gs_sym, 0.0, None) + 0.08)

    def _sample_sep(src: np.ndarray, eq: np.ndarray, gq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Fast separable bilinear interpolation on 1D query vectors eq (nE,), gq (nZ,)."""
        if is_unif:
            fx = (eq - v0_g) / dv_g
            fy = (gq - g0_g) / dg_g
            in_x = (fx >= 0.0) & (fx <= nx - 1.0)
            in_y = (fy >= 0.0) & (fy <= ny - 1.0)
            fx_c = np.clip(fx, 0.0, nx - 1.0 - 1e-9)
            fy_c = np.clip(fy, 0.0, ny - 1.0 - 1e-9)
            ix = fx_c.astype(np.int64)
            iy = fy_c.astype(np.int64)
            tx = (fx_c - ix)[:, None]
            ty = (fy_c - iy)[None, :]
        else:
            in_x = (eq >= V[0]) & (eq <= V[-1])
            in_y = (gq >= gate[0]) & (gq <= gate[-1])
            xc = np.clip(eq, V[0], V[-1])
            yc = np.clip(gq, gate[0], gate[-1])
            ix = np.clip(np.searchsorted(V, xc, side="right") - 1, 0, nx - 2)
            iy = np.clip(np.searchsorted(gate, yc, side="right") - 1, 0, ny - 2)
            tx = ((xc - V[ix]) / (V[ix + 1] - V[ix] + 1e-12))[:, None]
            ty = ((yc - gate[iy]) / (gate[iy + 1] - gate[iy] + 1e-12))[None, :]
        R = (1.0 - tx) * src[ix] + tx * src[ix + 1]
        val = (1.0 - ty) * R[:, iy] + ty * R[:, iy + 1]
        return val, (in_x[:, None] & in_y[None, :])

    def _make_evaluator(n_e: int, n_z: int, exact_detilt: bool = False):
        E_eval = np.linspace(-e_lim, e_lim, n_e)
        u_eval = np.linspace(-1.0, 1.0, n_z)
        E_denom = 2.0 * float(np.sum(E_eval * E_eval))
        E_col = E_eval[:, None]

        def eval_loss(v0: float, beta: float, dE0: float, return_details: bool = False):
            v_cnp = v0 - (1.0 / 3.0) * beta * (H_g * H_g)
            # Compute actual symmetric overlap radius z_sym around v_cnp!
            # Works seamlessly for BOTH full symmetric windows AND strongly asymmetric partial windows!
            z_lo_c = float(gate_to_z(g_min, v_cnp, beta))
            z_hi_c = float(gate_to_z(g_max, v_cnp, beta))
            z_sym = min(-z_lo_c, z_hi_c)
            if z_sym < z_min_req:
                if return_details:
                    return 2.0, 0.0, 0.0, 1.0
                return 2.0 + 0.1 * (z_min_req - z_sym)

            z_span = 0.94 * z_sym
            z_eval = z_span * u_eval
            g_q = z_to_gate(z_eval, v_cnp, beta)
            src = Gs_sym if exact_detilt else Ls_sym
            A_raw, in_b = _sample_sep(src, E_eval + dE0, g_q)

            valid = in_b & in_b[::-1, ::-1]
            cov = float(valid.mean())
            if cov < 0.50:
                if return_details:
                    return 2.0, 0.0, 0.0, 1.0
                return 2.0 + (0.50 - cov)

            if exact_detilt:
                G_pos = np.maximum(A_raw, 0.0)
                L0 = np.log(G_pos + 0.08)
                d_bar = ((L0 - L0[::-1, ::-1]) * valid).sum(axis=1) / np.maximum(valid.sum(axis=1), 1.0)
                alpha1 = float(np.clip((E_eval * d_bar).sum() / (E_denom + 1e-12), -0.025, 0.025))
                G_c = G_pos * np.exp(-alpha1 * E_col)
                col_cnt = np.maximum(valid.sum(axis=0, keepdims=True), 1.0)
                col_mean = (G_c * valid).sum(axis=0, keepdims=True) / col_cnt
                Ac = np.log(G_c / (col_mean + 1e-12) + 0.08)
                Ac = Ac - (Ac * valid).sum(axis=0, keepdims=True) / col_cnt
            else:
                d_bar = ((A_raw - A_raw[::-1, ::-1]) * valid).sum(axis=1) / np.maximum(valid.sum(axis=1), 1.0)
                alpha1 = float(np.clip((E_eval * d_bar).sum() / (E_denom + 1e-12), -0.025, 0.025))
                Ac = A_raw - alpha1 * E_col
                col_cnt = np.maximum(valid.sum(axis=0, keepdims=True), 1.0)
                Ac = Ac - (Ac * valid).sum(axis=0, keepdims=True) / col_cnt
            Bc = Ac[::-1, ::-1]

            av = Ac[valid]
            bv = Bc[valid]
            av = av - av.mean()
            bv = bv - bv.mean()
            norm_a = float(np.dot(av, av))
            corr = float(np.dot(av, bv) / (norm_a + 1e-12))
            # Tiny preference for larger symmetric overlap ONLY when z_sym is small (< 12 V),
            # preventing edge shrinkage without pulling asymmetric windows away from true V_cnp=0
            pen = 0.008 * max(0.0, (12.0 - z_sym) / 12.0) ** 2
            loss = (1.0 - corr) + pen
            if return_details:
                resid = float(np.sqrt(np.mean((0.5 * (av - bv)) ** 2)) / (np.sqrt(norm_a / len(av)) + 1e-12))
                return loss, alpha1, corr, resid
            return loss

        return eval_loss

    eval_coarse = _make_evaluator(21, 21, exact_detilt=False)
    eval_fine = _make_evaluator(33, 31, exact_detilt=False)
    eval_exact = _make_evaluator(43, 41, exact_detilt=True)

    # Physical range of valid v0 keeping z_sym >= z_min_req
    v0_lo = g_min + z_min_req + 0.2
    v0_hi = g_max - z_min_req - 0.2

    # Stage 1: Factorized coarse search covering BOTH v_mid neighborhood AND V_cnp ~ 0 neighborhood!
    # Crucially handles asymmetric partial windows (e.g. [-8, +35] V where v_mid=+13.5 but true V_cnp~0)!
    cands_v0 = list(v_mid + np.linspace(-3.6, 3.6, 7))
    if abs(v_mid) > 2.0:
        cands_v0.extend(list(np.linspace(-3.6, 3.6, 7)))
    v0_grid = np.array(sorted(set(round(float(x), 2) for x in cands_v0 if v0_lo <= x <= v0_hi)))
    if len(v0_grid) == 0:
        v0_grid = np.array([v_mid])
    dE0_grid = np.linspace(-2.4, 2.4, 5)

    best_list = []
    for v0_c in v0_grid:
        for de_c in dE0_grid:
            best_list.append((eval_coarse(float(v0_c), 0.0, float(de_c)), float(v0_c), float(de_c)))
    best_list.sort(key=lambda t: t[0])

    beta_grid = np.linspace(-0.0032, 0.0032, 9)
    seeds = []
    for _, v0_s, de_s in best_list:
        if all(abs(v0_s - s[1]) > 1.0 or abs(de_s - s[3]) > 0.8 for s in seeds):
            b_scores = [(eval_coarse(v0_s, float(b), de_s), float(b)) for b in beta_grid]
            l_best, b_best = min(b_scores, key=lambda t: t[0])
            seeds.append((l_best, v0_s, b_best, de_s))
        if len(seeds) >= 2:
            break
    seeds.sort(key=lambda t: t[0])

    scales = np.array([1.0, 0.001, 0.5], dtype=np.float64)
    init_step = np.array([0.85, 0.75, 0.75], dtype=np.float64)

    def _polish(v0_s: float, b_s: float, de_s: float, maxiter: int = 55):
        x0 = np.array([v0_s, b_s, de_s], dtype=np.float64) / scales
        simplex = np.vstack([x0, x0 + np.diag(init_step)])

        def obj_u(u: np.ndarray) -> float:
            p = u * scales
            if p[0] < v0_lo - 1.0 or p[0] > v0_hi + 1.0 or abs(p[1]) > 0.0065 or abs(p[2]) > 6.5:
                return 2.0
            return eval_fine(float(p[0]), float(p[1]), float(p[2]))

        return minimize(
            obj_u,
            x0=x0,
            method="Nelder-Mead",
            options=dict(initial_simplex=simplex, xatol=8e-3, fatol=1e-4, maxiter=maxiter),
        )

    best_res = _polish(seeds[0][1], seeds[0][2], seeds[0][3], maxiter=55)
    p_opt = best_res.x * scales
    v0_opt, beta_opt, dE0_opt = float(p_opt[0]), float(p_opt[1]), float(p_opt[2])
    _, alpha1_opt, sym_corr, sym_resid = eval_exact(v0_opt, beta_opt, dE0_opt, return_details=True)

    # Automatic label-free rescue whenever sym_corr < 0.93 (eliminates +-4.8 V half-period local minima!)
    if sym_corr < 0.93:
        v_rescue_lo = max(v0_lo, min(-5.5, v_mid - 6.0))
        v_rescue_hi = min(v0_hi, max(5.5, v_mid + 6.0))
        v0_rgrid = np.linspace(v_rescue_lo, v_rescue_hi, max(9, int(round((v_rescue_hi - v_rescue_lo) / 1.1)) + 1))
        de_rgrid = np.linspace(-2.8, 2.8, 5)
        r_cands = []
        for bc in (-0.0018, 0.0, 0.0018):
            for v0_c in v0_rgrid:
                for de_c in de_rgrid:
                    r_cands.append((eval_coarse(float(v0_c), bc, float(de_c)), float(v0_c), bc, float(de_c)))
        r_cands.sort(key=lambda t: t[0])
        r_seeds = []
        for lv, v0_s, b_s, de_s in r_cands:
            if all(abs(v0_s - s[1]) > 1.5 for s in r_seeds):
                r_seeds.append((lv, v0_s, b_s, de_s))
            if len(r_seeds) >= 3:
                break
        for _, v0_s, b_s, de_s in r_seeds:
            res_r = _polish(v0_s, b_s, de_s, maxiter=65)
            pr = res_r.x * scales
            _, a1_r, sc_r, sr_r = eval_exact(float(pr[0]), float(pr[1]), float(pr[2]), return_details=True)
            if sc_r > sym_corr:
                v0_opt, beta_opt, dE0_opt = float(pr[0]), float(pr[1]), float(pr[2])
                alpha1_opt, sym_corr, sym_resid = a1_r, sc_r, sr_r

    v_cnp_opt = v0_opt - (1.0 / 3.0) * beta_opt * (H_g * H_g)
    return v_cnp_opt, beta_opt, dE0_opt, alpha1_opt, sym_corr, sym_resid


def _fit_radon_shear(
    E_grid: np.ndarray,
    z_pos: np.ndarray,
    M_ph: np.ndarray,
    gamma_max: float = 0.42,
    n_gamma: int = 141,
) -> Tuple[float, float]:
    """Shear-equivariant Radon transform along the Fermi-pinning line E = gamma * z.

    Uses peak-prominence enhanced conductance on z > 0.15 * z_max (lever-arm region).
    By the shear group-equivariance theorem, argmax_gamma R(gamma) shifts identically
    with gamma_tip, so deshearing by -gamma_hat removes gamma_tip even if an individual
    theory has a non-zero intrinsic Radon slope.
    """
    dE = float(E_grid[1] - E_grid[0])
    # Squared peak-prominence enhancement: emphasizes sharp Kondo ridges over smooth background
    m_fine = gaussian_filter1d(M_ph, max(2.2 / dE, 0.5), axis=0)
    m_bg = gaussian_filter1d(M_ph, max(14.0 / dE, 1.5), axis=0)
    prom = np.clip(m_fine - 0.85 * m_bg, 0.0, None) ** 2
    # Normalize each z column so every filling contributes fairly to pinning line integral
    col_norm = np.mean(prom, axis=0, keepdims=True) + 1e-6
    P = prom / col_norm

    # Use columns with meaningful lever arm (avoid z ~ 0 and outermost noisy edge)
    z_max = float(z_pos[-1])
    z_sel = (z_pos >= 0.10 * z_max) & (z_pos <= 0.88 * z_max)
    if np.sum(z_sel) < 5:
        return 0.0, 0.0
    zp = z_pos[z_sel]
    Pz = P[:, z_sel]  # (nE, nZp)
    # Weight slightly toward outer z where shear lever arm is strongest, tapering near band edge
    wz = np.sin(np.pi * (zp / z_max)) ** 0.5
    wz = wz / (np.sum(wz) + 1e-12)

    gammas = np.linspace(-gamma_max, gamma_max, n_gamma)
    # Evaluate P(gamma * z, z) linearly along E for all gammas simultaneously
    # E_q shape: (n_gamma, nZp)
    E_q = gammas[:, None] * zp[None, :]
    fE = (E_q - E_grid[0]) / dE
    fE = np.clip(fE, 0.0, len(E_grid) - 1.0001)
    iE = fE.astype(np.int64)
    tE = fE - iE
    col_idx = np.arange(len(zp))[None, :]
    vals = (1.0 - tE) * Pz[iE, col_idx] + tE * Pz[iE + 1, col_idx]
    R = vals @ wz  # (n_gamma,)

    # Smooth R very slightly (1 bin) to suppress interpolation ripple
    R_sm = gaussian_filter1d(R, 0.8)
    k = int(np.argmax(R_sm))
    # Parabolic sub-grid peak refinement
    if 0 < k < len(gammas) - 1:
        y0, y1, y2 = R_sm[k - 1], R_sm[k], R_sm[k + 1]
        denom = y0 - 2.0 * y1 + y2
        delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        delta = float(np.clip(delta, -0.5, 0.5))
        gamma_opt = float(gammas[k] + delta * (gammas[1] - gammas[0]))
    else:
        gamma_opt = float(gammas[k])

    sharpness = float((R_sm[k] - np.median(R_sm)) / (np.std(R_sm) + 1e-9))
    return gamma_opt, sharpness


def canonicalize_spectrum(
    bias: np.ndarray,
    gate: np.ndarray,
    didv: np.ndarray,
    current: Optional[np.ndarray] = None,
    n_E: int = 48,
    n_nu: int = 36,
    n_E_I: int = 24,
) -> CanonicalResult:
    """Run full model-free equivariant self-canonicalization on a single STM map."""
    V = np.asarray(bias, dtype=np.float64)
    G_axis = np.asarray(gate, dtype=np.float64)
    M = np.asarray(didv, dtype=np.float64)
    I_arr = None if current is None else np.asarray(current, dtype=np.float64)

    # Guarantee ascending bias and gate axes
    if V[1] < V[0]:
        V = V[::-1]
        M = M[::-1, :]
        if I_arr is not None:
            I_arr = I_arr[::-1, :]
    if G_axis[1] < G_axis[0]:
        G_axis = G_axis[::-1]
        M = M[:, ::-1]
        if I_arr is not None:
            I_arr = I_arr[:, ::-1]

    # Step 1: Photometric normalization & clean CDF
    G_norm, F_cdf, noise_hf, glitch_frac = _normalize_photometry(V, M, I_arr)

    # Step 2: Model-free centrosymmetry alignment -> (V_cnp, beta, dE0, alpha1)
    v_cnp, beta, dE0, alpha1, sym_corr, sym_resid = _fit_centrosymmetry(V, G_axis, G_norm)

    # Apply odd log-transmission correction exp(-alpha1 * (V - dE0)) and re-normalize columns
    tau_corr = np.exp(-alpha1 * (V - dE0))
    G_detilt = G_norm * tau_corr[:, None]
    core = np.abs(V - dE0) <= min(65.0, float(np.max(np.abs(V))) - 3.0)
    G_detilt = G_detilt / (np.mean(G_detilt[core], axis=0, keepdims=True) + 1e-12)

    # Also apply linear odd-transmission correction to CDF via density reweighting
    dV = float(V[1] - V[0])
    # Notice: we re-anchor F_cdf cleanly using smooth cumulative integral of G_detilt blended with F_cdf
    # Actually: F_cdf is already clean from current; to remove alpha1 without differentiating current,
    # apply integration-by-parts identity: int tau(u) dF(u) = tau(V) F(V) - int tau'(u) F(u) du!
    # That uses ZERO differentiation of current!
    tau_p = -alpha1 * tau_corr
    trap_term = np.concatenate(
        [
            np.zeros((1, F_cdf.shape[1])),
            np.cumsum(0.5 * (tau_p[1:, None] * F_cdf[1:, :] + tau_p[:-1, None] * F_cdf[:-1, :]) * np.diff(V)[:, None], axis=0),
        ],
        axis=0,
    )
    F_detilt = tau_corr[:, None] * F_cdf - trap_term
    F_detilt = F_detilt - F_detilt[0:1, :]
    F_detilt = np.clip(F_detilt / (F_detilt[-1:, :] + 1e-12), 0.0, 1.0)

    # Linearized gate bounds z_lo, z_hi
    z_lo = float(gate_to_z(G_axis[0], v_cnp, beta))
    z_hi = float(gate_to_z(G_axis[-1], v_cnp, beta))
    dVg = float(np.median(np.diff(G_axis))) if len(G_axis) > 1 else 1.0
    z_ov = min(abs(z_lo), abs(z_hi))
    z_max_avail = max(abs(z_lo), abs(z_hi))

    # Build intermediate PH-symmetrized map on physical z >= 0 (before deshearing)
    E_int = np.linspace(-68.0, 68.0, 137)  # 1.0 mV spacing
    z_pos = np.linspace(0.0, max(z_max_avail, 5.0), 64)
    g_pos = z_to_gate(z_pos, v_cnp, beta)
    g_neg = z_to_gate(-z_pos, v_cnp, beta)

    EE = np.broadcast_to(E_int[:, None], (len(E_int), len(z_pos)))
    G_p, in_p = _bilinear_general(G_detilt, V, G_axis, EE + dE0, np.broadcast_to(g_pos[None, :], EE.shape))
    G_n, in_n = _bilinear_general(G_detilt, V, G_axis, -EE + dE0, np.broadcast_to(g_neg[None, :], EE.shape))
    w_p = in_p.astype(np.float64)
    w_n = in_n.astype(np.float64)
    G_ph = (w_p * G_p + w_n * G_n) / np.maximum(w_p + w_n, 1.0)

    # Step 3: Shear-equivariant Radon deshearing -> gamma_slope [mV / V]
    gamma_slope, radon_sharpness = _fit_radon_shear(E_int, z_pos, G_ph)

    # Step 4: Scale estimation (band-edge span vs endpoint-free check)
    # Require both roughly symmetric edges AND physically plausible full-band span [7.7, 13.5] V/nu
    # so partial-window cropped scans fall back cleanly to nominal scale instead of false stretching!
    dv_span = float((z_hi - z_lo + dVg) / 8.0)
    sym_span_ratio = abs(z_hi + z_lo) / max(z_hi - z_lo, 1e-6)
    edges_look_full = bool((sym_span_ratio < 0.16) and (7.7 <= dv_span <= 13.5))
    dv_eff = dv_span if edges_look_full else DV_NOMINAL

    # Helper to sample desheared, PH-symmetrized maps on any target (E_tgt, z_tgt) grid
    # Pre-smooth G_detilt at fine (1.5 meV) and coarse (4.0 meV) scales BEFORE final interpolation
    G_fine = gaussian_filter1d(G_detilt, max(1.5 / dV, 0.5), axis=0)
    G_coarse = gaussian_filter1d(G_detilt, max(4.0 / dV, 0.5), axis=0)

    def sample_desheared_ph(
        E_tgt: np.ndarray,
        z_tgt: np.ndarray,
        src: np.ndarray,
        is_cdf: bool = False,
    ) -> np.ndarray:
        g_p = z_to_gate(z_tgt, v_cnp, beta)
        g_n = z_to_gate(-z_tgt, v_cnp, beta)
        EE_t = E_tgt[:, None] + gamma_slope * z_tgt[None, :]
        # Recall: for -z, shift is +gamma*(-z) = -gamma*z, so -(E_tgt) + gamma*(-z) = -(E_tgt + gamma*z)!
        V_p = EE_t + dE0
        V_n = -EE_t + dE0
        Gp, inp = _bilinear_general(src, V, G_axis, V_p, np.broadcast_to(g_p[None, :], EE_t.shape))
        Gn, inn = _bilinear_general(src, V, G_axis, V_n, np.broadcast_to(g_n[None, :], EE_t.shape))
        if is_cdf:
            Gn = 1.0 - Gn
        wp = inp.astype(np.float64)
        wn = inn.astype(np.float64)
        # Where both sides are out-of-bounds (narrower bias/gate partial window), smoothly edge-clamp
        # using nearest available side instead of hard zero-cliff!
        w_sum = wp + wn
        out = np.where(w_sum > 0.0, (wp * Gp + wn * Gn) / np.maximum(w_sum, 1.0), 0.5 * (Gp + Gn))
        return out

    E_grid = np.linspace(-66.0, 66.0, n_E)
    nu_grid = np.linspace(0.0, 3.85, n_nu)
    E_grid_I = np.linspace(-64.0, 64.0, n_E_I)
    E_grid_core = np.linspace(-46.0, 46.0, 36)
    nu_grid_core = np.linspace(0.0, 2.80, 28)

    # Frame 1: Band-edge span canonical frame (z = dv_eff * nu)
    z_span = dv_eff * nu_grid
    M_span = np.stack(
        [
            sample_desheared_ph(E_grid, z_span, G_fine, is_cdf=False),
            sample_desheared_ph(E_grid, z_span, G_coarse, is_cdf=False),
        ],
        axis=0,
    ).astype(np.float32)
    I_span = sample_desheared_ph(E_grid_I, z_span, F_detilt, is_cdf=True).astype(np.float32)

    # Frame 2: Endpoint-free nominal scale frame (z = 9.5 * nu)
    z_nom = DV_NOMINAL * nu_grid
    M_nom = np.stack(
        [
            sample_desheared_ph(E_grid, z_nom, G_fine, is_cdf=False),
            sample_desheared_ph(E_grid, z_nom, G_coarse, is_cdf=False),
        ],
        axis=0,
    ).astype(np.float32)
    I_nom = sample_desheared_ph(E_grid_I, z_nom, F_detilt, is_cdf=True).astype(np.float32)

    # Frame 3: Interior-Core endpoint-free partial-window-native frame (|E|<=46 mV, z/9.5 in [0, 2.80])
    z_core = DV_NOMINAL * nu_grid_core
    M_core = np.stack(
        [
            sample_desheared_ph(E_grid_core, z_core, G_fine, is_cdf=False),
            sample_desheared_ph(E_grid_core, z_core, G_coarse, is_cdf=False),
        ],
        axis=0,
    ).astype(np.float32)

    # Physical z >= 0 desheared map up to z_max_avail (folds one-sided/asymmetric windows via PH symmetry!)
    z_phys = np.linspace(0.0, max(z_max_avail, 5.0), 48)
    M_phys_fine = sample_desheared_ph(E_grid, z_phys, G_fine, is_cdf=False).astype(np.float32)
    M_phys_coarse = sample_desheared_ph(E_grid, z_phys, G_coarse, is_cdf=False).astype(np.float32)
    I_phys = sample_desheared_ph(E_grid_I, z_phys, F_detilt, is_cdf=True).astype(np.float32)

    return CanonicalResult(
        v_cnp=v_cnp,
        beta=beta,
        dE0=dE0,
        alpha1=alpha1,
        gamma_slope=gamma_slope,
        dv_span=dv_span,
        dv_eff=dv_eff,
        edges_look_full=edges_look_full,
        sym_corr=sym_corr,
        sym_resid=sym_resid,
        radon_sharpness=radon_sharpness,
        noise_hf=noise_hf,
        glitch_frac=glitch_frac,
        n_gate_raw=len(G_axis),
        z_lo=z_lo,
        z_hi=z_hi,
        E_grid=E_grid,
        nu_grid=nu_grid,
        M_span=M_span,
        M_nom=M_nom,
        M_core=M_core,
        I_span=I_span,
        I_nom=I_nom,
        E_grid_I=E_grid_I,
        E_grid_core=E_grid_core,
        nu_grid_core=nu_grid_core,
        z_pos_grid=z_phys,
        M_phys_fine=M_phys_fine,
        M_phys_coarse=M_phys_coarse,
        I_phys=I_phys,
    )
