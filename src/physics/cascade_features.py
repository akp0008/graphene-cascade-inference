"""Quantitative cascade feature extraction and structured residual decomposition for Phase 3.

Extracts physically interpretable heavy-fermion cascade observables in intrinsic coordinates
(tilde_omega = V - dE0 - gamma_tip * nu, nu = nu_true(V_g)):
  1. Fermi-level pinned quasiparticle windows [(nu_start, nu_end), ...] and widths per integer sector
     nu in (0,1), (1,2), (2,3), (3,4) (and negative filling sectors separately to test PH breaking!).
  2. Correlated integer-filling cascade reset positions nu_reset_k and jump amplitudes Delta E_k (meV).
  3. Upper and lower Hubbard / remote-band branch energies E_+(nu) and E_-(nu) at benchmark fillings
     nu in {0.0, +-0.5, +-1.0, +-1.5, +-2.0, +-2.5, +-3.0, +-3.5}.
  4. Orthogonal residual decomposition separating instrumental calibration-warp tangent modes
     (dG/dV_cnp, dG/da, dG/db, dG/dE0, dG/dgamma_tip) from genuine many-body IPT theory discrepancies
     (narrower IPT pinned windows, earlier IPT resets, missing symmetry-breaking gaps at nu = +-2, +-3).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from .forward_fast import gate_to_nu_safe


def extract_intrinsic_cascade_features(
    energy_meV: np.ndarray,
    nu: np.ndarray,
    M: np.ndarray,
    dE0: float = 0.0,
    gamma_tip: float = 0.0,
    emax: float = 60.0,
    pin_tol_meV: float = 4.0,
    smooth_meV: float = 1.0,
) -> dict:
    """Extract pinned windows, resets, and upper/lower Hubbard branches from M (N_E, N_nu)."""
    E = np.asarray(energy_meV, dtype=np.float64)
    nu_arr = np.asarray(nu, dtype=np.float64)
    M_arr = np.maximum(np.asarray(M, dtype=np.float64), 0.0)

    # Sort nu ascending
    order = np.argsort(nu_arr)
    nu_s = nu_arr[order]
    M_s = M_arr[:, order]

    dE = float(np.median(np.diff(E))) if len(E) > 1 else 0.5
    M_sm = gaussian_filter1d(M_s, max(smooth_meV / max(dE, 1e-3), 0.5), axis=0)
    M_sm = M_sm / (np.mean(M_sm, axis=0, keepdims=True) + 1e-12)

    ridge_E = np.empty(len(nu_s), dtype=np.float64)
    upper_branch_E = np.full(len(nu_s), np.nan)
    lower_branch_E = np.full(len(nu_s), np.nan)

    for j, n_val in enumerate(nu_s):
        # Intrinsic energy relative to shifted Fermi level
        e_int = E - dE0 - gamma_tip * n_val
        sel = np.abs(e_int) <= emax
        if np.count_nonzero(sel) < 5:
            sel = np.ones_like(e_int, dtype=bool)
        col = M_sm[sel, j]
        e_sub = e_int[sel]
        ridge_E[j] = float(e_sub[int(np.argmax(col))])

        # Away-from-EF upper (e_int > +5 meV) and lower (e_int < -5 meV) Hubbard / remote branches
        up_m = (e_int > 5.0) & (e_int <= emax)
        lo_m = (e_int < -5.0) & (e_int >= -emax)
        if np.any(up_m):
            upper_branch_E[j] = float(e_int[up_m][int(np.argmax(M_sm[up_m, j]))])
        if np.any(lo_m):
            lower_branch_E[j] = float(e_int[lo_m][int(np.argmax(M_sm[lo_m, j]))])

    is_pinned = np.abs(ridge_E) <= pin_tol_meV

    # Contiguous pinned intervals
    pinned_windows = []
    cur_start = None
    prev_n = None
    for m_flag, n_val in zip(is_pinned, nu_s):
        if m_flag and cur_start is None:
            cur_start = float(n_val)
        elif not m_flag and cur_start is not None:
            pinned_windows.append((round(cur_start, 3), round(float(prev_n), 3)))
            cur_start = None
        prev_n = n_val
    if cur_start is not None and prev_n is not None:
        pinned_windows.append((round(cur_start, 3), round(float(prev_n), 3)))

    # Sector-specific pinned widths for nu in (k, k+1) and (-k-1, -k), k=0,1,2,3
    sector_widths = {}
    dnu_vec = np.gradient(nu_s) if len(nu_s) > 1 else np.ones_like(nu_s) * 0.1
    for sgn_label, sgn in (("pos", 1.0), ("neg", -1.0)):
        for k in range(4):
            lo_n, hi_n = (k, k + 1) if sgn > 0 else (-(k + 1), -k)
            mask_sec = (nu_s >= lo_n) & (nu_s <= hi_n)
            if np.count_nonzero(mask_sec) >= 2:
                w_pin = float(np.sum(dnu_vec[mask_sec] * is_pinned[mask_sec]))
                sector_widths[f"{sgn_label}_{k}_{k+1}"] = round(w_pin, 3)

    # Reset fillings where ridge jumps by > 7.5 meV
    jumps = np.diff(ridge_E)
    reset_list = []
    for i in np.where(np.abs(jumps) > 7.5)[0]:
        nu_mid = 0.5 * float(nu_s[i] + nu_s[i + 1])
        reset_list.append(dict(nu=round(nu_mid, 3), delta_E_meV=round(float(jumps[i]), 2)))

    # Benchmark Hubbard branch energies at half-integer and integer fillings
    benchmarks = {}
    for target_nu in (-3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
        if nu_s[0] - 0.12 <= target_nu <= nu_s[-1] + 0.12:
            idx = int(np.argmin(np.abs(nu_s - target_nu)))
            benchmarks[f"nu_{target_nu:+.1f}"] = dict(
                ridge_meV=round(float(ridge_E[idx]), 2),
                upper_meV=None if np.isnan(upper_branch_E[idx]) else round(float(upper_branch_E[idx]), 2),
                lower_meV=None if np.isnan(lower_branch_E[idx]) else round(float(lower_branch_E[idx]), 2),
            )

    return dict(
        pinned_windows=pinned_windows,
        total_pinned_width=round(sum(b - a for a, b in pinned_windows), 3),
        sector_pinned_widths=sector_widths,
        resets=reset_list,
        benchmarks=benchmarks,
        nu_range=[round(float(nu_s[0]), 3), round(float(nu_s[-1]), 3)],
    )


def decompose_structured_residuals(
    bias: np.ndarray,
    gate: np.ndarray,
    G_obs: np.ndarray,
    G_pred: np.ndarray,
    W_pix: np.ndarray,
    V_cnp: float,
    dV_per_nu: float,
    c_nl: float,
    dE0: float,
) -> dict:
    """Decompose weighted residual W*(G_obs - G_pred) into calibration-warp tangent variance vs genuine physics discrepancy."""
    nu = gate_to_nu_safe(gate, V_cnp, dV_per_nu, c_nl)
    R = W_pix * (G_obs - G_pred)
    Y = W_pix * G_obs
    tot_energy = float(np.sum(Y * Y)) + 1e-12
    res_energy = float(np.sum(R * R))

    # Build numerical Jacobian basis of G_pred wrt axis warps: dG/dE, nu*dG/dE, dG/dVg, nu*dG/dVg, nu^2*dG/dVg
    dG_dE = np.gradient(G_pred, bias, axis=0)
    dG_dg = np.gradient(G_pred, gate, axis=1) if len(gate) > 1 else np.zeros_like(G_pred)

    basis = [
        (W_pix * dG_dE).ravel(),
        (W_pix * (dG_dE * nu[None, :])).ravel(),
        (W_pix * dG_dg).ravel(),
        (W_pix * (dG_dg * nu[None, :])).ravel(),
        (W_pix * (dG_dg * (nu[None, :] ** 2))).ravel(),
    ]
    J = np.column_stack(basis)
    Q, _ = np.linalg.qr(J, mode="reduced")
    r_vec = R.ravel()
    proj_warp = Q @ (Q.T @ r_vec)
    warp_rem_energy = float(np.sum(proj_warp**2))
    orth_res = (r_vec - proj_warp).reshape(R.shape)

    # Low-frequency structured theory discrepancy (smoothed over 2.5 meV x 0.2 nu) vs high-frequency noise
    dE_med = float(np.median(np.diff(bias)))
    dnu_med = float(np.median(np.abs(np.diff(nu)))) if len(nu) > 1 else 0.1
    orth_smooth = gaussian_filter1d(orth_res, max(2.5 / max(dE_med, 0.1), 1.0), axis=0)
    orth_smooth = gaussian_filter1d(orth_smooth, max(0.20 / max(dnu_med, 0.01), 0.8), axis=1)
    structured_theory_energy = float(np.sum(orth_smooth**2))
    noise_floor_energy = max(res_energy - warp_rem_energy - structured_theory_energy, 0.0)

    # Sector-by-sector structured error breakdown (CNP, correlated integer resets |nu|~1,2,3, Fermi window |E|<8 meV)
    rel_E = bias - dE0
    ef_zone = np.abs(rel_E) <= 8.0
    hub_zone = (np.abs(rel_E) > 8.0) & (np.abs(rel_E) <= 55.0)

    return dict(
        total_rel_residual_frac=round(res_energy / tot_energy, 5),
        residual_warp_tangent_frac=round(warp_rem_energy / max(res_energy, 1e-12), 4),
        structured_theory_mismatch_frac=round(structured_theory_energy / max(res_energy, 1e-12), 4),
        unstructured_noise_frac=round(noise_floor_energy / max(res_energy, 1e-12), 4),
        structured_rel_to_signal=round(structured_theory_energy / tot_energy, 5),
        ef_pinning_rel_error=round(
            float(np.sum(orth_smooth[ef_zone, :] ** 2)) / max(float(np.sum(Y[ef_zone, :] ** 2)), 1e-12), 5
        ),
        hubbard_branch_rel_error=round(
            float(np.sum(orth_smooth[hub_zone, :] ** 2)) / max(float(np.sum(Y[hub_zone, :] ** 2)), 1e-12), 5
        ),
        electron_vs_hole_error_ratio=round(
            float(np.mean(orth_smooth[:, nu >= 0] ** 2) + 1e-12)
            / float(np.mean(orth_smooth[:, nu <= 0] ** 2) + 1e-12),
            4,
        )
        if np.any(nu > 0.2) and np.any(nu < -0.2)
        else None,
    )
