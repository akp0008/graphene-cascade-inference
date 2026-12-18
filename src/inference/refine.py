"""Stage 2: Fast, high-resolution joint physical + instrumental nuisance profile-likelihood refinement.

Speed-engineered pure NumPy/SciPy implementation:
- Float32 vectorized analytical inner projection eliminating all ~83 linear/smooth intensity nuisances
  (per-column gains alpha_j, c/f weight r_cf in [0, 0.35], smooth tip/transmission polynomial tau(V)).
- Specialized zero-weight-multiply fast path when weight_mode == 'uniform'.
- Two-stage refinement across the shortlisted theories:
  * Stage 2a (smooth funnel on 2x bias-subsampled grid, 5-pt GH, n_alt=1) over all shortlisted theories.
  * Stage 2b/2c (exact full-resolution bias grid, exact 7-pt GH, n_alt=2, discrete coordinate polish)
    on top-10 theories from Stage 2a UNION all near-hit neighbors of the Stage-2a top-2 theories
    (with consistent full-resolution readout for every shortlisted theory).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linprog, minimize

from src.shared.theory_cache import TheoryBank
from .self_calibration import SelfCalResult, gate_to_nu


@dataclass
class RefineCandidateResult:
    th_idx: int
    name: str
    mse: float
    mse_didv: float
    mse_current: float
    r2_didv: float
    params: dict[str, float]


def _prepare_observation(
    bias: np.ndarray,
    gate: np.ndarray,
    didv: np.ndarray,
    current: np.ndarray | None,
    emax: float = 74.0,
    weight_mode: str = "uniform",
    hetero_c: float = 0.8,
    stride: int = 1,
) -> dict[str, Any]:
    """Extract evaluation slice, column-normalized float32 didv, weights, and optional current."""
    V_full = np.asarray(bias, dtype=np.float64)
    sel = np.abs(V_full) <= emax
    V = np.ascontiguousarray(V_full[sel][::stride], dtype=np.float64)
    g = np.ascontiguousarray(gate, dtype=np.float64)
    Y_raw = np.asarray(didv[sel][::stride], dtype=np.float64)

    col_mean = np.maximum(np.mean(np.clip(Y_raw, 0.0, None), axis=0), 1e-9)
    Y = np.ascontiguousarray(Y_raw / col_mean[None, :], dtype=np.float32)

    uniform_w = weight_mode != "heteroscedastic"
    if not uniform_w:
        dV_b = float(V[1] - V[0])
        Y_s = gaussian_filter1d(np.clip(Y.astype(np.float64), 0.0, None), max(1.5 / dV_b, 1e-3), axis=0)
        W64 = 1.0 / (Y_s * Y_s + hetero_c * hetero_c)
        W64 /= np.mean(W64)
        W = np.ascontiguousarray(W64, dtype=np.float32)
        WY = np.ascontiguousarray(W * Y, dtype=np.float32)
        w_sum = float(np.sum(W64))
        y_wmean = float(np.sum(W64 * Y) / w_sum)
        y_wvar = float(np.sum(W64 * (Y - y_wmean) ** 2) / w_sum) + 1e-12
    else:
        W = None
        WY = Y
        w_sum = float(Y.size)
        y_wmean = float(np.mean(Y))
        y_wvar = float(np.mean((Y - y_wmean) ** 2)) + 1e-12

    v_norm = (V / 75.0).astype(np.float32)
    v_norm2 = (v_norm * v_norm).astype(np.float32)

    cur_data = None
    if current is not None:
        I_sel = np.asarray(current[sel][::stride], dtype=np.float64)
        I_scaled = np.ascontiguousarray(I_sel / (col_mean[None, :] * 1e-3), dtype=np.float32)
        I_rms = np.maximum(np.sqrt(np.mean(I_scaled * I_scaled, axis=0)), np.float32(1.0))
        i_zero = int(np.searchsorted(V, 0.0))
        i_zero = max(1, min(i_zero, len(V) - 1))
        frac_zero = np.float32((0.0 - V[i_zero - 1]) / (V[i_zero] - V[i_zero - 1] + 1e-12))
        dV_arr = np.diff(V).astype(np.float32)[:, None]
        cur_data = {
            "I_scaled": I_scaled,
            "inv_I_rms": (np.float32(1.0) / I_rms)[None, :],
            "i_zero": i_zero,
            "frac_zero": frac_zero,
            "dV_arr": dV_arr,
        }

    return {
        "V": V,
        "g": g,
        "Y": Y,
        "W": W,
        "WY": WY,
        "uniform_w": uniform_w,
        "w_sum": w_sum,
        "inv_w_sum": 1.0 / w_sum,
        "y_wvar": y_wvar,
        "v_norm": v_norm,
        "v_norm2": v_norm2,
        "cur": cur_data,
    }


def project_intensity_nuisances(
    lf: np.ndarray,
    lc: np.ndarray,
    obs: dict[str, Any],
    lambda_I: float = 0.0,
    n_alt: int = 2,
    r_cf_max: float = 0.65,
    fit_tau: bool = True,
) -> tuple[float, float, float, float, float, float]:
    """Fast float32 closed-form elimination of (alpha_j, r_cf, tau_b1, tau_b2)."""
    Y = obs["Y"]
    W = obs["W"]
    WY = obs["WY"]
    uniform_w = obs["uniform_w"]
    inv_w_sum = obs["inv_w_sum"]
    w_sum = obs["w_sum"]
    v1 = obs["v_norm"]
    v2 = obs["v_norm2"]

    r_cf = np.float32(0.10)
    b1 = 0.0
    b2 = 0.0
    tau = np.ones_like(v1)
    eps32 = np.float32(1e-12)
    reg_b1 = 1e-3 * w_sum
    reg_b2 = 5e-3 * w_sum

    for _ in range(n_alt):
        L = lf + r_cf * lc
        F = tau[:, None] * L
        if uniform_w:
            num_a = (Y * F).sum(axis=0)
            den_a = (F * F).sum(axis=0) + eps32
        else:
            num_a = (WY * F).sum(axis=0)
            den_a = (W * F * F).sum(axis=0) + eps32
        alpha = np.maximum(num_a / den_a, np.float32(1e-6))

        # 1D projection for r_cf in [0, r_cf_max]
        ta = tau[:, None] * alpha[None, :]
        Af_s = lf * ta
        Ac_s = lc * ta
        if uniform_w:
            num_r = float(np.sum((Y - Af_s) * Ac_s))
            den_r = float(np.sum(Ac_s * Ac_s)) + 1e-12
        else:
            WAc = W * Ac_s
            num_r = float(np.sum((Y - Af_s) * WAc))
            den_r = float(np.sum(WAc * Ac_s)) + 1e-12
        r_cf = np.float32(np.clip(num_r / den_r, 0.0, r_cf_max))

        # 2x2 projection for tau(V) = 1 + b1 * v + b2 * v^2
        if fit_tau:
            La = (lf + r_cf * lc) * alpha[None, :]
            R0 = Y - La
            P1 = v1[:, None] * La
            P2 = v2[:, None] * La
            if uniform_w:
                H11 = float(np.sum(P1 * P1)) + reg_b1
                H12 = float(np.sum(P1 * P2))
                H22 = float(np.sum(P2 * P2)) + reg_b2
                g1 = float(np.sum(R0 * P1))
                g2 = float(np.sum(R0 * P2))
            else:
                WP1 = W * P1
                WP2 = W * P2
                H11 = float(np.sum(WP1 * P1)) + reg_b1
                H12 = float(np.sum(WP1 * P2))
                H22 = float(np.sum(WP2 * P2)) + reg_b2
                g1 = float(np.sum(WP1 * R0))
                g2 = float(np.sum(WP2 * R0))
            det = H11 * H22 - H12 * H12
            if det > 1e-12:
                b1 = float(np.clip((H22 * g1 - H12 * g2) / det, -0.65, 0.65))
                b2 = float(np.clip((H11 * g2 - H12 * g1) / det, -0.35, 0.35))
            tau = np.clip(np.float32(1.0) + np.float32(b1) * v1 + np.float32(b2) * v2, np.float32(0.20), np.float32(3.5))

    # Final exact alpha_j and residual
    F = tau[:, None] * (lf + r_cf * lc)
    if uniform_w:
        num_a = (Y * F).sum(axis=0)
        den_a = (F * F).sum(axis=0) + eps32
    else:
        num_a = (WY * F).sum(axis=0)
        den_a = (W * F * F).sum(axis=0) + eps32
    alpha = np.maximum(num_a / den_a, np.float32(1e-6))
    Y_hat = F * alpha[None, :]
    diff = Y - Y_hat
    if uniform_w:
        mse_didv = float(np.sum(diff * diff)) * inv_w_sum
    else:
        mse_didv = float(np.sum(W * diff * diff)) * inv_w_sum

    mse_I = 0.0
    if lambda_I > 0.0 and obs["cur"] is not None:
        cur = obs["cur"]
        inc = np.float32(0.5) * (Y_hat[1:] + Y_hat[:-1]) * cur["dV_arr"]
        I_hat = np.empty_like(Y_hat)
        I_hat[0] = np.float32(0.0)
        np.cumsum(inc, axis=0, out=I_hat[1:])
        iz = cur["i_zero"]
        fz = cur["frac_zero"]
        I_zero = (np.float32(1.0) - fz) * I_hat[iz - 1] + fz * I_hat[iz]
        I_hat -= I_zero[None, :]
        res_I = (cur["I_scaled"] - I_hat) * cur["inv_I_rms"]
        mse_I = float(np.mean(res_I * res_I))

    return mse_didv + lambda_I * mse_I, mse_didv, mse_I, float(r_cf), b1, b2


def _eval_theory_objective(
    bank: TheoryBank,
    th_idx: int,
    obs: dict[str, Any],
    vcnp: float,
    dV: float,
    c_nl: float,
    dE0: float,
    gamma_tip: float,
    sigma_eff: float,
    sigma_nu: float,
    lambda_I: float = 0.0,
    boundary_penalty: float = 0.02,
    fit_tau: bool = True,
    n_alt: int = 2,
    linear_nu: bool = False,
    fast_gh5: bool = False,
) -> tuple[float, float, float, float, float, float]:
    if not (
        -5.0 <= vcnp <= 5.0
        and 6.5 <= dV <= 12.8
        and -0.40 <= c_nl <= 0.40
        and -5.0 <= dE0 <= 5.0
        and -4.2 <= gamma_tip <= 4.2
        and 0.0 <= sigma_eff <= 7.0
        and 0.0 <= sigma_nu <= 0.15
    ):
        return 1e3, 1e3, 0.0, 0.1, 0.0, 0.0

    nu_true = gate_to_nu(obs["g"], vcnp, dV, c_nl)
    e = bank.entries[th_idx]

    pen = 0.0
    if boundary_penalty > 0.0:
        excess_lo = np.maximum(e.nu_min - 0.04 - nu_true, 0.0)
        excess_hi = np.maximum(nu_true - (e.nu_max + 0.04), 0.0)
        pen = boundary_penalty * float(np.mean(excess_lo * excess_lo + excess_hi * excess_hi))

    lf, lc = bank.eval_lf_lc(
        th_idx=th_idx,
        bias=obs["V"],
        nu_true=nu_true,
        dE0=dE0,
        gamma_tip=gamma_tip,
        sigma_eff=sigma_eff,
        sigma_nu=sigma_nu,
        linear_nu=linear_nu,
        fast_gh5=fast_gh5,
    )
    total_mse, mse_didv, mse_I, r_cf, b1, b2 = project_intensity_nuisances(
        lf, lc, obs, lambda_I=lambda_I, n_alt=n_alt, fit_tau=fit_tau
    )
    return total_mse + pen, mse_didv, mse_I, r_cf, b1, b2


def _coordinate_pattern_search(
    fn,
    x0: np.ndarray,
    steps: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    n_rounds: int = 3,
    shrink: float = 0.45,
) -> tuple[np.ndarray, float]:
    x = np.clip(x0.astype(np.float64).copy(), lo, hi)
    f_best = float(fn(x))
    s = steps.astype(np.float64).copy()
    dim = len(x)
    for _ in range(n_rounds):
        improved_any = False
        for d in range(dim):
            step = s[d]
            if step <= 1e-7:
                continue
            cand_p = min(hi[d], x[d] + step)
            if cand_p != x[d]:
                xp = x.copy()
                xp[d] = cand_p
                fp = float(fn(xp))
                if fp < f_best:
                    x, f_best = xp, fp
                    improved_any = True
                    continue
            cand_m = max(lo[d], x[d] - step)
            if cand_m != x[d]:
                xm = x.copy()
                xm[d] = cand_m
                fm = float(fn(xm))
                if fm < f_best:
                    x, f_best = xm, fm
                    improved_any = True
        s *= 0.65 if improved_any else shrink
    return x, f_best


def _stage2a_smooth_funnel(
    bank: TheoryBank,
    th_idx: int,
    obs_sub: dict[str, Any],
    init_warps: list[dict[str, float]],
    cal: SelfCalResult,
    lambda_I: float,
    boundary_penalty: float,
    fit_tau: bool,
    max_nm_iter: int,
) -> tuple[np.ndarray, float]:
    """Fast smooth-funnel optimization using 2-pt linear nu interpolation on 2x bias-subsampled grid."""
    lo = np.array([-4.5, 6.8, -0.35, -4.5, -3.8, 0.0, 0.0], dtype=np.float64)
    hi = np.array([4.5, 12.2, 0.35, 4.5, 3.8, 6.9, 0.14], dtype=np.float64)

    def eval_smooth(x: np.ndarray) -> float:
        return _eval_theory_objective(
            bank, th_idx, obs_sub,
            float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5]), 0.0,
            lambda_I=lambda_I, boundary_penalty=boundary_penalty, fit_tau=fit_tau,
            n_alt=1, linear_nu=True,
        )[0]

    candidates_x: list[np.ndarray] = []
    for w in init_warps:
        if not w:
            continue
        x = np.array([
            w.get("V_cnp", 0.0), w.get("dV_per_nu", 9.5), w.get("c_nl", 0.0),
            w.get("dE0", 0.0), w.get("gamma_tip", 0.0), w.get("sigma_eff", 1.2), 0.02,
        ], dtype=np.float64)
        candidates_x.append(np.clip(x, lo, hi))

    candidates_x.append(np.array([0.0, 9.5, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float64))
    e = bank.entries[th_idx]
    if cal.looks_clipped and e.nu_max > 3.0:
        g = obs_sub["g"]
        dV_m = (float(g[-1] - g[0]) + cal.dg) / (2.0 * e.nu_max)
        if 7.6 <= dV_m <= 11.4:
            cnl_m = cal.beta * (dV_m * dV_m)
            gm0 = init_warps[0].get("gamma_tip", 0.0) if init_warps and init_warps[0] else 0.0
            se0 = init_warps[0].get("sigma_eff", 1.2) if init_warps and init_warps[0] else 1.2
            candidates_x.append(
                np.clip(np.array([cal.V_cnp, dV_m, cnl_m, cal.dE0, gm0, se0, 0.02]), lo, hi)
            )

    best_x0, best_f0 = candidates_x[0], 1e9
    for xc in candidates_x:
        fc = eval_smooth(xc)
        if fc < best_f0:
            best_f0, best_x0 = fc, xc

    # Orthogonalize gate shift u0 = V_cnp + 8*c_nl vs curvature u2 = c_nl so Nelder-Mead
    # moves effortlessly along the V_cnp + M^2 * c_nl = const boundary valley!
    def fn6_orth(u6: np.ndarray) -> float:
        vc = float(u6[0] - 8.0 * u6[2])
        return eval_smooth(np.array([vc, u6[1], u6[2], u6[3], u6[4], u6[5], 0.0]))

    u0 = np.array([
        best_x0[0] + 8.0 * best_x0[2], best_x0[1], best_x0[2],
        best_x0[3], best_x0[4], best_x0[5],
    ], dtype=np.float64)
    init_step6 = np.array([0.28, 0.14, 0.035, 0.35, 0.30, 0.55], dtype=np.float64)
    simplex6 = np.vstack([u0] + [u0 + np.eye(6)[i] * init_step6[i] for i in range(6)])
    res6 = minimize(
        fn6_orth,
        u0,
        method="Nelder-Mead",
        options={"initial_simplex": simplex6, "xatol": 8e-3, "fatol": 3e-4, "maxiter": max_nm_iter},
    )
    u_opt = res6.x
    x_mid = np.clip(
        np.array([u_opt[0] - 8.0 * u_opt[2], u_opt[1], u_opt[2], u_opt[3], u_opt[4], u_opt[5], 0.02]),
        lo, hi,
    )
    return x_mid, float(res6.fun)


def _stage2b_exact_polish(
    bank: TheoryBank,
    th_idx: int,
    obs_full: dict[str, Any],
    x_mid: np.ndarray,
    lambda_I: float,
    boundary_penalty: float,
    fit_tau: bool,
    do_coord_polish: bool = True,
) -> RefineCandidateResult:
    """Exact full-resolution discrete evaluation + coordinate polish."""
    lo = np.array([-4.5, 6.8, -0.35, -4.5, -3.8, 0.0, 0.0], dtype=np.float64)
    hi = np.array([4.5, 12.2, 0.35, 4.5, 3.8, 6.9, 0.14], dtype=np.float64)

    def eval_exact_fast(x: np.ndarray) -> float:
        return _eval_theory_objective(
            bank, th_idx, obs_full,
            float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[5]), float(x[6]),
            lambda_I=lambda_I, boundary_penalty=boundary_penalty, fit_tau=fit_tau,
            n_alt=1, fast_gh5=False,
        )[0]

    best_x = x_mid.copy()
    best_f = 1e9
    for snu in (0.0, 0.015, 0.03, 0.05, 0.07):
        xt = x_mid.copy()
        xt[6] = snu
        ft = eval_exact_fast(xt)
        if ft < best_f:
            best_f, best_x = ft, xt

    # Check exact nominal frame too (zero regression on noisy-tip / warm-broad)
    for sig_e in (0.0, 0.6, 1.4, 2.4):
        x_nom = np.array([0.0, 9.5, 0.0, 0.0, 0.0, sig_e, 0.0], dtype=np.float64)
        f_nom = eval_exact_fast(x_nom)
        if f_nom < best_f:
            best_f, best_x = f_nom, x_nom

    if do_coord_polish:
        polish_steps = np.array([0.14, 0.06, 0.015, 0.18, 0.14, 0.30, 0.015], dtype=np.float64)
        best_x, _ = _coordinate_pattern_search(
            eval_exact_fast, best_x, polish_steps, lo, hi, n_rounds=3, shrink=0.45
        )

    # Final exact readout with n_alt=2 and exact 7-pt Gauss-Hermite
    total_mse, mse_didv, mse_I, r_cf, b1, b2 = _eval_theory_objective(
        bank, th_idx, obs_full,
        float(best_x[0]), float(best_x[1]), float(best_x[2]), float(best_x[3]),
        float(best_x[4]), float(best_x[5]), float(best_x[6]),
        lambda_I=lambda_I, boundary_penalty=boundary_penalty, fit_tau=fit_tau,
        n_alt=2, fast_gh5=False,
    )
    r2_didv = float(1.0 - mse_didv / obs_full["y_wvar"])
    params = {
        "V_cnp": float(best_x[0]),
        "dV_per_nu": float(best_x[1]),
        "c_nl": float(best_x[2]),
        "dE0": float(best_x[3]),
        "gamma_tip": float(best_x[4]),
        "sigma_eff": float(best_x[5]),
        "sigma_nu": float(best_x[6]),
        "r_cf": float(r_cf),
        "tau_b1": float(b1),
        "tau_b2": float(b2),
    }
    return RefineCandidateResult(
        th_idx=th_idx,
        name=bank.names[th_idx],
        mse=float(total_mse),
        mse_didv=float(mse_didv),
        mse_current=float(mse_I),
        r2_didv=r2_didv,
        params=params,
    )


def refine_theory(
    bank: TheoryBank,
    th_idx: int,
    obs: dict[str, Any],
    init_warps: list[dict[str, float]],
    cal: SelfCalResult,
    lambda_I: float = 0.0,
    boundary_penalty: float = 0.02,
    fit_tau: bool = True,
    max_nm_iter: int = 75,
) -> RefineCandidateResult:
    """Single-theory convenience entry point."""
    x_mid, _ = _stage2a_smooth_funnel(
        bank, th_idx, obs, init_warps, cal, lambda_I, boundary_penalty, fit_tau, max_nm_iter
    )
    return _stage2b_exact_polish(
        bank, th_idx, obs, x_mid, lambda_I, boundary_penalty, fit_tau, do_coord_polish=True
    )


def _chebyshev_lp_gate_snap(
    bank: TheoryBank,
    th_idx: int,
    obs_full: dict[str, Any],
    vc: float,
    dV: float,
    cnl: float,
    dE0: float,
    g_tip: float,
    sE: float,
    r_cf: float,
    b1: float,
    b2: float,
) -> tuple[float, float, float] | None:
    """Solve the exact Chebyshev-center interval LP for (V_cnp, dV, c_nl) under nearest-neighbor filling.

    For each observed gate column j, finds its best-matching theory filling tnu[k_j] within +-0.36
    and solves a fast (~1 ms HiGHS) linear program maximizing the safety margin inside all column
    Voronoi intervals [mid_lo_j, mid_hi_j] with sharpness-weighted L1 slacks.
    Completely escapes piecewise-constant nearest-neighbor plateaus and (V_cnp, c_nl) diagonal valleys!
    """
    e = bank.entries[th_idx]
    V, g, Y = obs_full["V"], obs_full["g"], obs_full["Y"]
    tnu = e.nu
    n_tnu = len(tnu)
    n_w = bank.n_w
    mids = 0.5 * (tnu[:-1] + tnu[1:])

    tau = np.clip(
        np.float32(1.0) + np.float32(b1) * obs_full["v_norm"] + np.float32(b2) * obs_full["v_norm2"],
        np.float32(0.20), np.float32(3.5),
    )
    sig = float(np.clip(sE, bank.sigma_grid[0], bank.sigma_grid[-1]))
    si = max(0, min(int(np.searchsorted(bank.sigma_grid, sig, side="right")) - 1, len(bank.sigma_grid) - 2))
    al = float((sig - bank.sigma_grid[si]) / (bank.sigma_grid[si + 1] - bank.sigma_grid[si] + 1e-12))
    rcf32 = np.float32(r_cf)
    L_tab = (
        np.float32(1.0 - al) * (e.af_bank[si] + rcf32 * e.ac_bank[si])
        + np.float32(al) * (e.af_bank[si + 1] + rcf32 * e.ac_bank[si + 1])
    ).astype(np.float32, copy=False)

    nu_cur = gate_to_nu(g, vc, dV, cnl)
    E_col = V[:, None] - (dE0 + g_tip * nu_cur)[None, :]
    fpos = np.clip((E_col - bank.w0) * bank.inv_dw, 0.0, n_w - 1.0001)
    i0 = fpos.astype(np.int32)
    fr = (fpos - i0).astype(np.float32)
    omf = np.float32(1.0) - fr

    n_g = len(g)
    lo_n = np.empty(n_g, dtype=np.float64)
    hi_n = np.empty(n_g, dtype=np.float64)
    wts = np.empty(n_g, dtype=np.float64)
    for j in range(n_g):
        cand_k = np.where(np.abs(tnu - nu_cur[j]) <= 0.36)[0]
        if len(cand_k) == 0:
            cand_k = np.array([int(np.argmin(np.abs(tnu - nu_cur[j])))])
        Lk = (
            omf[:, j][None, :] * L_tab[cand_k[:, None], i0[:, j][None, :]]
            + fr[:, j][None, :] * L_tab[cand_k[:, None], i0[:, j][None, :] + 1]
        ) * tau[None, :]
        yj = Y[:, j][None, :]
        al_k = np.maximum((yj * Lk).sum(axis=1) / ((Lk * Lk).sum(axis=1) + np.float32(1e-12)), np.float32(1e-6))
        mses = np.mean((yj - Lk * al_k[:, None]) ** 2, axis=1)
        order = np.argsort(mses)
        k_best = int(cand_k[order[0]])
        lo_n[j] = mids[k_best - 1] if k_best > 0 else tnu[0] - 0.1
        hi_n[j] = mids[k_best] if k_best < n_tnu - 1 else tnu[-1] + 0.1
        margin = float(mses[order[1]] - mses[order[0]]) if len(order) > 1 else 0.01
        wts[j] = np.clip(margin, 1e-3, 5.0)

    # vars = [vc, dV, cnl, margin_t, s_0..s_{n_g-1}]
    c_lp = np.concatenate([[0.0, 0.0, 0.0, -0.05], wts])
    A_ub = np.zeros((2 * n_g, 4 + n_g), dtype=np.float64)
    b_ub = np.zeros(2 * n_g, dtype=np.float64)
    rows_lo = 2 * np.arange(n_g)
    rows_hi = rows_lo + 1
    A_ub[rows_lo, 0] = 1.0
    A_ub[rows_lo, 1] = lo_n
    A_ub[rows_lo, 2] = lo_n * lo_n
    A_ub[rows_lo, 3] = 1.0
    A_ub[rows_lo, 4 + np.arange(n_g)] = -1.0
    b_ub[rows_lo] = g

    A_ub[rows_hi, 0] = -1.0
    A_ub[rows_hi, 1] = -hi_n
    A_ub[rows_hi, 2] = -hi_n * hi_n
    A_ub[rows_hi, 3] = 1.0
    A_ub[rows_hi, 4 + np.arange(n_g)] = -1.0
    b_ub[rows_hi] = -g

    bounds = [(-4.5, 4.5), (6.8, 12.2), (-0.35, 0.35), (0.0, 0.5)] + [(0.0, None)] * n_g
    lp = linprog(c_lp, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not lp.success:
        return None
    return float(lp.x[0]), float(lp.x[1]), float(lp.x[2])


def _stage2c_chebyshev_polish(
    bank: TheoryBank,
    obs_full: dict[str, Any],
    cand: RefineCandidateResult,
    lambda_I: float,
    boundary_penalty: float,
    fit_tau: bool,
    n_iters: int = 3,
) -> RefineCandidateResult:
    """Alternating exact energy polish + Chebyshev-center interval LP gate snapper (monotonic descent)."""
    th_idx = cand.th_idx
    p = cand.params
    vc, dV, cnl = p["V_cnp"], p["dV_per_nu"], p["c_nl"]
    dE0, g_tip, sE, snu = p["dE0"], p["gamma_tip"], p["sigma_eff"], p["sigma_nu"]
    best_eval = _eval_theory_objective(
        bank, th_idx, obs_full, vc, dV, cnl, dE0, g_tip, sE, snu,
        lambda_I=lambda_I, boundary_penalty=boundary_penalty, fit_tau=fit_tau, n_alt=2,
    )
    best_mse = best_eval[0]
    best_state = (vc, dV, cnl, dE0, g_tip, sE, snu)

    def eval_eg(u3: np.ndarray, vc_c: float, dV_c: float, cnl_c: float, snu_c: float) -> float:
        return _eval_theory_objective(
            bank, th_idx, obs_full, vc_c, dV_c, cnl_c,
            float(u3[0]), float(u3[1]), float(max(0.0, u3[2])), snu_c,
            lambda_I=lambda_I, boundary_penalty=boundary_penalty, fit_tau=fit_tau, n_alt=1,
        )[0]

    for it in range(n_iters):
        vc, dV, cnl, dE0, g_tip, sE, snu = best_state
        # 1. Exact energy-axis polish (dE0, gamma_tip, sigma_eff) at full w_step=0.25 resolution
        u0 = np.array([dE0, g_tip, sE], dtype=np.float64)
        st = np.array([0.14, 0.09, 0.14]) if it == 0 else np.array([0.04, 0.03, 0.05])
        simp = np.vstack([u0] + [u0 + np.eye(3)[i] * st[i] for i in range(3)])
        r_eg = minimize(
            lambda u: eval_eg(u, vc, dV, cnl, snu),
            u0, method="Nelder-Mead",
            options={"initial_simplex": simp, "xatol": 2e-3, "fatol": 5e-5, "maxiter": 65},
        )
        dE0_n, g_n, sE_n = float(r_eg.x[0]), float(r_eg.x[1]), float(np.clip(r_eg.x[2], 0.0, 6.9))
        ev_eg = _eval_theory_objective(
            bank, th_idx, obs_full, vc, dV, cnl, dE0_n, g_n, sE_n, snu,
            lambda_I=lambda_I, boundary_penalty=boundary_penalty, fit_tau=fit_tau, n_alt=2,
        )
        if ev_eg[0] < best_mse:
            best_mse = ev_eg[0]
            best_eval = ev_eg
            best_state = (vc, dV, cnl, dE0_n, g_n, sE_n, snu)

        # 2. Chebyshev interval-LP gate snap when nearest-neighbor discreteness dominates (snu small)
        vc, dV, cnl, dE0, g_tip, sE, snu = best_state
        if snu <= 0.016:
            _, _, _, r_cf_c, b1_c, b2_c = best_eval
            snapped = _chebyshev_lp_gate_snap(
                bank, th_idx, obs_full, vc, dV, cnl, dE0, g_tip, sE, r_cf_c, b1_c, b2_c
            )
            if snapped is not None:
                vc_n, dV_n, cnl_n = snapped
                # Check both current snu and exact snu=0.0
                improved_gate = False
                for snu_try in (0.0, snu) if snu > 0.0 else (0.0,):
                    ev_lp = _eval_theory_objective(
                        bank, th_idx, obs_full, vc_n, dV_n, cnl_n, dE0, g_tip, sE, snu_try,
                        lambda_I=lambda_I, boundary_penalty=boundary_penalty, fit_tau=fit_tau, n_alt=2,
                    )
                    if ev_lp[0] < best_mse - 1e-7:
                        best_mse = ev_lp[0]
                        best_eval = ev_lp
                        best_state = (vc_n, dV_n, cnl_n, dE0, g_tip, sE, snu_try)
                        improved_gate = True
                if not improved_gate and it >= 1:
                    break
        else:
            break

    vc, dV, cnl, dE0, g_tip, sE, snu = best_state
    total_mse, mse_didv, mse_I, r_cf, b1, b2 = best_eval
    r2_didv = float(1.0 - mse_didv / obs_full["y_wvar"])
    return RefineCandidateResult(
        th_idx=th_idx,
        name=cand.name,
        mse=float(total_mse),
        mse_didv=float(mse_didv),
        mse_current=float(mse_I),
        r2_didv=r2_didv,
        params={
            "V_cnp": vc, "dV_per_nu": dV, "c_nl": cnl, "dE0": dE0,
            "gamma_tip": g_tip, "sigma_eff": sE, "sigma_nu": snu,
            "r_cf": float(r_cf), "tau_b1": float(b1), "tau_b2": float(b2),
        },
    )


def refine_shortlist(
    bank: TheoryBank,
    bias: np.ndarray,
    gate: np.ndarray,
    didv: np.ndarray,
    current: np.ndarray | None,
    cal: SelfCalResult,
    shortlist: list[int],
    coarse_warps: list[dict[str, float]],
    global_best_warp: dict[str, float],
    emax: float = 74.0,
    weight_mode: str = "uniform",
    lambda_I: float = 0.0,
    boundary_penalty: float = 0.02,
    fit_tau: bool = True,
    max_nm_iter: int = 75,
    polish_top_k: int = 10,
    chebyshev_top_k: int = 6,
) -> list[RefineCandidateResult]:
    """Three-stage refinement: smooth funnel -> discrete coordinate polish -> Chebyshev-LP snap."""
    obs_sub = _prepare_observation(
        bias=bias, gate=gate, didv=didv, current=current if lambda_I > 0.0 else None,
        emax=emax, weight_mode=weight_mode, stride=2,
    )
    obs_full = _prepare_observation(
        bias=bias, gate=gate, didv=didv, current=current if lambda_I > 0.0 else None,
        emax=emax, weight_mode=weight_mode, stride=1,
    )

    stage2a: list[tuple[float, int, np.ndarray]] = []
    for th_idx in shortlist:
        init_list = [coarse_warps[th_idx]]
        if global_best_warp:
            init_list.append(global_best_warp)
        x_mid, f_mid = _stage2a_smooth_funnel(
            bank, th_idx, obs_sub, init_list, cal,
            lambda_I, boundary_penalty, fit_tau, max_nm_iter,
        )
        stage2a.append((f_mid, th_idx, x_mid))

    stage2a.sort(key=lambda t: t[0])
    polish_set = set(t[1] for t in stage2a[:polish_top_k])
    for _, ti, _ in stage2a[:2]:
        polish_set.update(int(n) for n in np.where(bank.near_hit[ti])[0])

    existing = {t[1] for t in stage2a}
    best_x_global = stage2a[0][2]
    for extra_ti in sorted(polish_set - existing):
        init_list = [coarse_warps[extra_ti], {
            "V_cnp": float(best_x_global[0]), "dV_per_nu": float(best_x_global[1]),
            "c_nl": float(best_x_global[2]), "dE0": float(best_x_global[3]),
            "gamma_tip": float(best_x_global[4]), "sigma_eff": float(best_x_global[5]),
        }]
        x_mid, f_mid = _stage2a_smooth_funnel(
            bank, extra_ti, obs_sub, init_list, cal,
            lambda_I, boundary_penalty, fit_tau, max_nm_iter,
        )
        stage2a.append((f_mid, extra_ti, x_mid))

    results: list[RefineCandidateResult] = []
    for _, th_idx, x_mid in stage2a:
        res = _stage2b_exact_polish(
            bank, th_idx, obs_full, x_mid,
            lambda_I=lambda_I, boundary_penalty=boundary_penalty, fit_tau=fit_tau,
            do_coord_polish=(th_idx in polish_set),
        )
        results.append(res)

    results.sort(key=lambda r: r.mse)

    # Stage 2c: Chebyshev-center interval LP + exact energy polish on top chebyshev_top_k candidates
    for i in range(min(chebyshev_top_k, len(results))):
        results[i] = _stage2c_chebyshev_polish(
            bank, obs_full, results[i],
            lambda_I=lambda_I, boundary_penalty=boundary_penalty, fit_tau=fit_tau,
            n_iters=3,
        )

    results.sort(key=lambda r: r.mse)
    return results
