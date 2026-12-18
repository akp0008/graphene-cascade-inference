"""Stage 1: Fast 2-pass Global 5D warp screening across all 86 theory cascades via BLAS SGEMM.

Never assumes baseline top-k contains the truth!
- Pass 1 (wide 5D search, ~80-120 ms): evaluates all 86 theories (single nominal template)
  over M-aware gate candidates (nu_max in {3.7, 3.8, 3.9, 4.0} + nominal + OOD fallback)
  and a 2D (dE0, gamma_tip) grid.
- Pass 2 (fine multi-template search, ~30 ms): re-scores ALL 86 theories x all 4 broadening/r_cf
  templates at the top unique gate warps from Pass 1 (plus exact nominal) with finer (dE0, gamma).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from src.shared.theory_cache import TheoryBank
from .self_calibration import SelfCalResult, gate_to_nu


@dataclass
class ScreenResult:
    coarse_scores: np.ndarray
    coarse_warps: list[dict[str, float]]
    shortlist: list[int]
    global_best_warp: dict[str, float]


def _build_gate_warp_candidates(
    cal: SelfCalResult,
    gate: np.ndarray,
    wide_fallback: bool = True,
) -> list[tuple[float, float, float]]:
    """Build compact (~20-30), comprehensive (V_cnp, dV_per_nu, c_nl) candidates."""
    cands: list[tuple[float, float, float]] = []
    g_span = float(gate[-1] - gate[0]) + cal.dg

    if cal.looks_clipped and cal.sym_corr > 0.65:
        # Exact M-aware lever arms for all actual theory nu_max in {3.7, 3.8, 3.9, 4.0}
        for M in (3.7, 3.8, 3.9, 4.0):
            dV_m = g_span / (2.0 * M)
            if 7.6 <= dV_m <= 11.4:
                c_base = cal.beta * (dV_m * dV_m)
                for d_dV in (-0.10, 0.0, 0.10):
                    dV = dV_m + d_dV
                    cands.append((cal.V_cnp, float(dV), float(cal.beta * dV * dV)))
                # Local perturbations around (V_cnp, c_nl) at exact dV_m
                for dvc in (-0.35, 0.35):
                    cands.append((cal.V_cnp + dvc, float(dV_m), float(c_base)))
                for dcnl in (-0.04, 0.04):
                    cands.append((cal.V_cnp, float(dV_m), float(c_base + dcnl)))
    elif cal.sym_corr > 0.65:
        # Unclipped or interior-cropped OOD with centrosymmetry: scan dV widely!
        for dV in np.linspace(7.6, 11.4, 15):
            c_base = cal.beta * (dV * dV)
            cands.append((cal.V_cnp, float(dV), float(c_base)))
            cands.append((cal.V_cnp - 0.5, float(dV), float(c_base)))
            cands.append((cal.V_cnp + 0.5, float(dV), float(c_base)))
    else:
        # Low symmetry (real STM, asymmetric OOD crop, or extreme warp): broad 3D sweep
        for dV in np.linspace(7.8, 11.2, 9):
            for vc in (-2.0, -0.7, 0.0, 0.7, 2.0):
                for cnl in (-0.10, 0.0, 0.10):
                    cands.append((float(vc), float(dV), float(cnl)))

    # Always include exact nominal calibration + boundary-constrained fallbacks
    cands.append((0.0, 9.5, 0.0))
    if wide_fallback and cal.looks_clipped:
        for M in (3.7, 3.8, 3.9, 4.0):
            dV_m = g_span / (2.0 * M)
            if 7.8 <= dV_m <= 11.2:
                for cnl in (-0.08, 0.0, 0.08):
                    vc_b = cal.s_bound - (M * M) * cnl
                    cands.append((float(vc_b), float(dV_m), float(cnl)))

    # Deduplicate close triplets
    dedup: list[tuple[float, float, float]] = []
    seen = set()
    for vc, dV, cnl in cands:
        key = (round(vc / 0.18), round(dV / 0.07), round(cnl / 0.025))
        if key not in seen:
            seen.add(key)
            dedup.append((vc, dV, cnl))
    return dedup


def _eval_batch_sgemm(
    M_obs: np.ndarray,
    V: np.ndarray,
    g: np.ndarray,
    E_scr: np.ndarray,
    vc: float,
    dV: float,
    cnl: float,
    dE0_arr: np.ndarray,
    gamma_arr: np.ndarray,
    T_bank: np.ndarray,
    T_col_norm2: np.ndarray,
    n_nu_screen: int,
) -> np.ndarray | None:
    """Return correlation matrix (n_eg, n_templates) for one (vc, dV, cnl), or None if invalid."""
    nu_j = gate_to_nu(g, vc, dV, cnl)
    valid = (nu_j >= -4.08) & (nu_j <= 4.08)
    n_val = int(np.count_nonzero(valid))
    if n_val < max(20, int(0.6 * len(g))):
        return None

    v0 = float(V[0])
    inv_dvb = 1.0 / float(V[1] - V[0])
    n_v = len(V)
    n_eg = len(dE0_arr)
    n_E_s = len(E_scr)

    nu_v = nu_j[valid]
    M_v = M_obs[:, valid]
    nu_idx = np.clip(np.round((nu_v + 4.0) * 10.0).astype(np.int32), 0, n_nu_screen - 1)

    shift = dE0_arr[:, None] + gamma_arr[:, None] * nu_v[None, :]
    V_q = E_scr[None, :, None] + shift[:, None, :]
    fpos = np.clip((V_q - v0) * inv_dvb, 0.0, n_v - 1.0001)
    i0 = fpos.astype(np.int32)
    frac = (fpos - i0).astype(np.float32)
    col_idx = np.arange(n_val, dtype=np.int32)[None, None, :]
    X = (np.float32(1.0) - frac) * M_v[i0, col_idx] + frac * M_v[i0 + 1, col_idx]

    X = X / (X.mean(axis=1, keepdims=True) + np.float32(1e-12)) - np.float32(1.0)
    X_flat = X.reshape(n_eg, n_E_s * n_val)
    X_flat /= np.linalg.norm(X_flat, axis=1, keepdims=True) + np.float32(1e-12)

    n_tot = T_bank.shape[0]
    T_sub = T_bank[:, :, nu_idx].reshape(n_tot, n_E_s * n_val)
    t_norms = np.sqrt(T_col_norm2[:, nu_idx].sum(axis=1)) + np.float32(1e-12)
    return (X_flat @ T_sub.T) / t_norms[None, :]


def screen_all_theories(
    bank: TheoryBank,
    bias: np.ndarray,
    gate: np.ndarray,
    didv: np.ndarray,
    cal: SelfCalResult,
    top_k: int = 16,
    neighbor_top_m: int = 3,
    wide_fallback: bool = True,
) -> ScreenResult:
    """Two-pass global 5D warp screening over all 86 theories."""
    V = np.asarray(bias, dtype=np.float64)
    g = np.asarray(gate, dtype=np.float64)
    dV_b = float(V[1] - V[0])

    M_obs = np.clip(np.asarray(didv, dtype=np.float64), 0.0, None)
    if abs(cal.a1) > 1e-5 and cal.sym_corr > 0.65:
        M_obs = M_obs * np.exp(-np.clip(cal.a1, -0.008, 0.008) * V)[:, None]
    M_obs = M_obs / (M_obs.mean(axis=0, keepdims=True) + 1e-12)
    M_obs = gaussian_filter1d(M_obs, max(bank.screen_obs_smooth / dV_b, 1e-3), axis=0).astype(np.float32)

    n_th = bank.n_theories
    n_tpl = bank.n_tpl
    # Adapt screening energy grid to narrower OOD bias windows without out-of-bounds clipping
    e_lim = min(bank.screen_emax, min(abs(float(V[0])), abs(float(V[-1]))) - 4.0)
    e_mask = np.abs(bank.E_screen) <= max(e_lim, 20.0)
    E_scr = bank.E_screen[e_mask]
    T_fast = bank.T_screen_fast[:, e_mask, :]
    T_fast_norm2 = np.sum(T_fast * T_fast, axis=1)
    T_full = bank.T_screen[:, e_mask, :]
    T_full_norm2 = np.sum(T_full * T_full, axis=1)
    dE0_center = float(np.clip(cal.dE0, -3.5, 3.5)) if cal.sym_corr > 0.65 else 0.0

    # --- Pass 1: fast single-template screen across all gate candidates & coarse (dE0, gamma) ---
    dE0_p1 = sorted(set([round(dE0_center + d, 3) for d in (-0.7, 0.0, 0.7)] + [0.0]))
    gamma_p1 = np.linspace(-2.4, 2.4, 13)
    eg_p1 = [(float(de), float(gm)) for de in dE0_p1 for gm in gamma_p1]
    dE0_arr1 = np.array([p[0] for p in eg_p1], dtype=np.float64)
    gamma_arr1 = np.array([p[1] for p in eg_p1], dtype=np.float64)

    gate_cands = _build_gate_warp_candidates(cal, g, wide_fallback=wide_fallback)
    best_scores = np.full(n_th, -1e9, dtype=np.float64)
    best_warps: list[dict[str, float]] = [{} for _ in range(n_th)]
    gate_peak_scores: list[tuple[float, tuple[float, float, float]]] = []

    for vc, dV, cnl in gate_cands:
        corr = _eval_batch_sgemm(
            M_obs, V, g, E_scr, vc, dV, cnl, dE0_arr1, gamma_arr1,
            T_fast, T_fast_norm2, bank.n_nu_screen,
        )
        if corr is None:
            continue
        best_eg = np.argmax(corr, axis=0)
        th_sc = corr[best_eg, np.arange(n_th)]
        gate_peak_scores.append((float(np.max(th_sc)), (vc, dV, cnl)))

        imp = th_sc > best_scores
        if np.any(imp):
            for th in np.where(imp)[0]:
                eg_i = int(best_eg[th])
                best_scores[th] = float(th_sc[th])
                best_warps[th] = {
                    "V_cnp": float(vc),
                    "dV_per_nu": float(dV),
                    "c_nl": float(cnl),
                    "dE0": float(dE0_arr1[eg_i]),
                    "gamma_tip": float(gamma_arr1[eg_i]),
                    "sigma_eff": float(bank.screen_templates[1][0]),
                    "r_cf": float(bank.screen_templates[1][1]),
                }

    # --- Pass 2: multi-template (4 broadenings/r_cf) + finer (dE0, gamma) on top-5 gate warps + nominal ---
    gate_peak_scores.sort(key=lambda t: t[0], reverse=True)
    top_gates: list[tuple[float, float, float]] = []
    seen_g = set()
    for _, gt in gate_peak_scores[:6]:
        if gt not in seen_g:
            seen_g.add(gt)
            top_gates.append(gt)
    if (0.0, 9.5, 0.0) not in seen_g:
        top_gates.append((0.0, 9.5, 0.0))

    dE0_p2 = sorted(set([round(dE0_center + d, 3) for d in (-0.8, -0.4, 0.0, 0.4, 0.8)] + [0.0]))
    gamma_p2 = np.linspace(-2.4, 2.4, 15)
    eg_p2 = [(float(de), float(gm)) for de in dE0_p2 for gm in gamma_p2]
    dE0_arr2 = np.array([p[0] for p in eg_p2], dtype=np.float64)
    gamma_arr2 = np.array([p[1] for p in eg_p2], dtype=np.float64)
    tpl_sig = np.array([t[0] for t in bank.screen_templates], dtype=np.float64)
    tpl_rcf = np.array([t[1] for t in bank.screen_templates], dtype=np.float64)

    for vc, dV, cnl in top_gates:
        corr = _eval_batch_sgemm(
            M_obs, V, g, E_scr, vc, dV, cnl, dE0_arr2, gamma_arr2,
            T_full, T_full_norm2, bank.n_nu_screen,
        )
        if corr is None:
            continue
        corr3 = corr.reshape(len(eg_p2), n_th, n_tpl)
        best_tpl = np.argmax(corr3, axis=2)
        corr2 = np.take_along_axis(corr3, best_tpl[:, :, None], axis=2)[:, :, 0]
        best_eg = np.argmax(corr2, axis=0)
        th_sc = corr2[best_eg, np.arange(n_th)]

        imp = th_sc > best_scores
        if np.any(imp):
            for th in np.where(imp)[0]:
                eg_i = int(best_eg[th])
                tp_i = int(best_tpl[eg_i, th])
                best_scores[th] = float(th_sc[th])
                best_warps[th] = {
                    "V_cnp": float(vc),
                    "dV_per_nu": float(dV),
                    "c_nl": float(cnl),
                    "dE0": float(dE0_arr2[eg_i]),
                    "gamma_tip": float(gamma_arr2[eg_i]),
                    "sigma_eff": float(tpl_sig[tp_i]),
                    "r_cf": float(tpl_rcf[tp_i]),
                }

    order = np.argsort(best_scores)[::-1]
    shortlist_set = set(int(i) for i in order[:top_k])
    for top_i in order[:neighbor_top_m]:
        nbrs = np.where(bank.near_hit[int(top_i)])[0]
        shortlist_set.update(int(n) for n in nbrs)
    shortlist = sorted(shortlist_set, key=lambda i: best_scores[i], reverse=True)
    global_best = dict(best_warps[int(order[0])])

    return ScreenResult(
        coarse_scores=best_scores,
        coarse_warps=best_warps,
        shortlist=shortlist,
        global_best_warp=global_best,
    )
