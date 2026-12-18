"""Theory-free physical self-calibration of distorted STM cascade maps.

Extracts initial axis calibration hypotheses and symmetry diagnostics BEFORE matching
any of the 86 theoretical IPT cascades:
  1. Exact centrosymmetry alignment for (V_cnp, beta = b/a^2, dE0) + closed-form odd
     bias log-transmission slope alpha_1, exploiting the Phase 1 commutation theorem
     L_tip(dE0 - dV, V_g(-nu)) == L_tip(dE0 + dV, V_g(+nu)) for ALL gamma_tip.
  2. Quantitative Particle-Hole Asymmetry index A_PH in [0, 1] (critical for Phase 3
     real experimental STM devices where PH symmetry must be tested, NEVER forced).
  3. Fermi-level Luttinger pinning Radon shear estimator for gamma_tip / a.
  4. Physical band-edge insulator & clipping detector distinguishing clipped nu = +-nu_max
     endpoints from interior OOD crops or unclipped [-50, +50] V sweeps.
  5. Independent CNP V-pseudogap & reset-jump landmark detector for one-sided / cropped maps.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize


@dataclass
class SelfCalibration:
    V_cnp: float
    dV_per_nu: float
    c_nl: float
    dE0: float
    gamma_tip: float
    alpha1_odd: float
    beta_nl: float                 # b / a^2 from PH reflection curvature
    ph_asymmetry: float            # normalized PH residual (0 = exact PH, >0.25 = strong PH breaking)
    ph_overlap_frac: float         # fraction of gate columns with valid PH conjugate inside window
    left_edge_clipped: bool        # True iff gate[0] is physically verified as clipped -nu_max edge
    right_edge_clipped: bool       # True iff gate[-1] is physically verified as clipped +nu_max edge
    dVg_step: float                # median gate step (V)
    hypotheses: list[dict]         # multi-start (V_cnp, dV_per_nu, c_nl, dE0, gamma_tip) seeds


def _prep_norm_map(bias: np.ndarray, didv_fused: np.ndarray, smooth_meV: float = 1.2) -> np.ndarray:
    """Positive, column-mean-normalized, lightly bias-smoothed map for geometric self-calibration."""
    dV = float(np.median(np.diff(bias)))
    M = np.maximum(didv_fused, 0.0)
    M = gaussian_filter1d(M, max(smooth_meV / max(dV, 1e-3), 0.5), axis=0)
    col_mean = np.mean(M, axis=0, keepdims=True)
    med_mean = float(max(np.median(col_mean), 1e-9))
    M = M / np.maximum(col_mean, 0.1 * med_mean)
    return M


def _interp_separable(
    bias: np.ndarray,
    gate: np.ndarray,
    M: np.ndarray,
    b_query_1d: np.ndarray,
    g_query_1d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Ultra-fast separable bilinear interpolation at (b_query_1d[i], g_query_1d[j])."""
    b0, b1 = float(bias[0]), float(bias[-1])
    g0, g1 = float(gate[0]), float(gate[-1])
    valid_b = (b_query_1d >= b0) & (b_query_1d <= b1)
    valid_g = (g_query_1d >= g0) & (g_query_1d <= g1)
    valid_cols = valid_g if np.mean(valid_b) > 0.85 else np.zeros_like(valid_g, dtype=bool)

    n_b, n_g = M.shape
    pos_g = np.interp(np.clip(g_query_1d, g0, g1), gate, np.arange(n_g, dtype=np.float64))
    j0 = np.clip(pos_g.astype(np.int32), 0, max(n_g - 2, 0))
    j1 = np.minimum(j0 + 1, n_g - 1)
    fg = (pos_g - j0)[None, :]
    M_g = (1.0 - fg) * M[:, j0] + fg * M[:, j1]

    pos_b = np.interp(np.clip(b_query_1d, b0, b1), bias, np.arange(n_b, dtype=np.float64))
    i0 = np.clip(pos_b.astype(np.int32), 0, max(n_b - 2, 0))
    i1 = np.minimum(i0 + 1, n_b - 1)
    fb = (pos_b - i0)[:, None]
    M_ref = (1.0 - fb) * M_g[i0, :] + fb * M_g[i1, :]
    return M_ref, valid_cols


def calibrate_centrosymmetry(
    bias: np.ndarray,
    gate: np.ndarray,
    M_norm: np.ndarray,
    V_cnp_nom: float = 0.0,
    a_nom: float = 9.5,
) -> dict:
    """Fit model-free PH reflection (V_cnp, beta = b/a^2, dE0, alpha1) on |bias| <= 62 mV."""
    g_min, g_max = float(gate[0]), float(gate[-1])
    g_mid = 0.5 * (g_min + g_max)
    g_span = g_max - g_min

    # Focus on |V| <= 62 mV so bias shifts up to +-8 mV stay strictly in bounds [-75, +75] mV
    b_max_abs = min(62.0, 0.85 * min(abs(float(bias[0])), abs(float(bias[-1]))))
    sel_b = np.abs(bias) <= b_max_abs
    if np.count_nonzero(sel_b) < 20:
        sel_b = np.ones_like(bias, dtype=bool)
    B_sub_1d = bias[sel_b]        # (N_bs,)
    G_sub_1d = gate               # (N_g,)
    M_orig = M_norm[sel_b, :]     # (N_bs, N_g)

    def ph_loss(x: np.ndarray, return_details: bool = False):
        vcnp, beta, de0 = float(x[0]), float(x[1]), float(x[2])
        dz = G_sub_1d - vcnp
        if abs(beta) < 1e-7:
            u = dz
        else:
            disc = 1.0 + 4.0 * beta * dz
            if np.any(disc <= 0.04):
                return (1e6, None) if return_details else 1e6
            u = (-1.0 + np.sqrt(disc)) / (2.0 * beta)
        G_conj = vcnp - u + beta * (u**2)
        B_conj = 2.0 * de0 - B_sub_1d

        M_ref, valid_cols = _interp_separable(bias, gate, M_norm, B_conj, G_conj)
        frac_cols = float(np.mean(valid_cols))
        if frac_cols < 0.25:
            return (1e6, None) if return_details else 1e6

        A = M_orig[:, valid_cols]
        B_r = M_ref[:, valid_cols]
        dE = (bias[sel_b] - de0) / 75.0  # [-1, 1]

        # Estimate odd log-transmission slope: A(dE) ~ exp(2*alpha1*dE) * B_r(dE)
        row_A = np.mean(A, axis=1) + 0.05
        row_B = np.mean(B_r, axis=1) + 0.05
        log_rat = 0.5 * np.log(row_A / row_B)
        w_row = row_A * row_B
        denom = float(np.sum(w_row * (dE**2))) + 1e-9
        alpha1 = float(np.clip(np.sum(w_row * dE * log_rat) / denom, -0.8, 0.8))

        corr_factor = np.exp(-alpha1 * dE)[:, None]
        A_corr = A * corr_factor
        B_corr = B_r / corr_factor

        # Normalize per column so residual column-gain differences between +nu and -nu cancel!
        A_cn = A_corr / (np.mean(A_corr, axis=0, keepdims=True) + 1e-9)
        B_cn = B_corr / (np.mean(B_corr, axis=0, keepdims=True) + 1e-9)

        diff = A_cn - B_cn
        denom_var = 0.5 * (np.mean(A_cn**2) + np.mean(B_cn**2)) + 1e-9
        rel_mse = float(np.mean(diff**2) / denom_var)
        # Mild coverage penalty so optimizer cannot shrink overlap artificially
        obj = rel_mse / min(frac_cols, 0.80)
        if return_details:
            asym = float(np.sqrt(rel_mse))
            return obj, dict(vcnp=vcnp, beta=beta, de0=de0, alpha1=alpha1, asym=asym, overlap=frac_cols)
        return obj

    # Check if window even straddles a plausible CNP
    cnp_center = V_cnp_nom if (g_min + 0.15 * g_span <= V_cnp_nom <= g_max - 0.15 * g_span) else g_mid
    cnp_search_half = min(0.30 * g_span, max(4.5, 0.6 * a_nom))

    # Coarse grid search over (vcnp, de0) at beta = 0
    v_grid = np.linspace(cnp_center - cnp_search_half, cnp_center + cnp_search_half, 13)
    e_grid = np.linspace(-2.8, 2.8, 11)
    best_val = 1e9
    best_x = np.array([cnp_center, 0.0, 0.0])
    for vc in v_grid:
        for de in e_grid:
            val = ph_loss(np.array([vc, 0.0, de]))
            if val < best_val:
                best_val = val
                best_x = np.array([vc, 0.0, de])

    if best_val >= 1e5:
        return dict(
            valid=False,
            vcnp=float(V_cnp_nom),
            beta=0.0,
            de0=0.0,
            alpha1=0.0,
            asym=1.0,
            overlap=0.0,
        )

    # Local Nelder-Mead refinement with physical initial simplex (strictly respects maxfev!)
    bounds = [
        (cnp_center - 1.3 * cnp_search_half, cnp_center + 1.3 * cnp_search_half),
        (-0.0045, 0.0045),
        (-6.0, 6.0),
    ]
    simplex = np.vstack([
        best_x,
        best_x + np.array([0.35, 0.0, 0.0]),
        best_x + np.array([0.0, 0.0012, 0.0]),
        best_x + np.array([0.0, 0.0, 0.35]),
    ])
    for r_i in range(4):
        for c_i in range(3):
            simplex[r_i, c_i] = np.clip(simplex[r_i, c_i], bounds[c_i][0], bounds[c_i][1])
    res = minimize(
        ph_loss, best_x, method="Nelder-Mead", bounds=bounds,
        options=dict(initial_simplex=simplex, xatol=5e-3, fatol=2e-4, maxfev=85),
    )
    _, det = ph_loss(res.x, return_details=True)
    if det is None:
        _, det = ph_loss(best_x, return_details=True)
    det["valid"] = det is not None
    return det


def estimate_tip_gating_shear(
    bias: np.ndarray,
    gate: np.ndarray,
    M_norm: np.ndarray,
    V_cnp: float,
    a_est: float,
    dE0: float,
) -> float:
    """Estimate gamma_tip (meV per nu) via Radon projection of sharp Fermi-pinned Kondo peaks."""
    nu_approx = (gate - V_cnp) / max(a_est, 1e-3)
    # Sharpen positive peak curvature (-d^2 M / dV^2)_+ to isolate narrow Kondo resonances near E_F
    dV = float(np.median(np.diff(bias)))
    M_sm = gaussian_filter1d(M_norm, max(1.0 / max(dV, 1e-3), 0.6), axis=0)
    curv = np.zeros_like(M_sm)
    curv[1:-1, :] = np.maximum(-(M_sm[2:, :] - 2.0 * M_sm[1:-1, :] + M_sm[:-2, :]), 0.0)
    peak_enh = M_sm * (curv + 0.05 * np.mean(M_sm))

    # Exclude exact CNP (|nu| < 0.25) and band edges (|nu| > 3.7) where peak is unpinned
    keep_col = (np.abs(nu_approx) >= 0.25) & (np.abs(nu_approx) <= 3.70)
    if np.count_nonzero(keep_col) < 8:
        keep_col = np.ones_like(nu_approx, dtype=bool)

    nu_sub = nu_approx[keep_col]
    P_sub = peak_enh[:, keep_col]

    # Scan gamma_tip in [-2.5, +2.5] meV/nu and evaluate integrated sharpened intensity within +-2.2 meV of dE0 + gamma*nu
    gammas = np.linspace(-2.5, 2.5, 101)
    scores = np.empty_like(gammas)
    b0, b1 = float(bias[0]), float(bias[-1])
    offsets = np.array([-1.2, -0.6, 0.0, 0.6, 1.2])
    wts = np.array([0.35, 0.75, 1.0, 0.75, 0.35])

    for k, gam in enumerate(gammas):
        v_center = dE0 + gam * nu_sub  # (N_sub,)
        acc = np.zeros(len(nu_sub), dtype=np.float64)
        for off, wt in zip(offsets, wts):
            vq = np.clip(v_center + off, b0, b1)
            # Fast linear 1D interpolation per column
            idx = np.searchsorted(bias, vq)
            idx = np.clip(idx, 1, len(bias) - 1)
            v_lo = bias[idx - 1]
            v_hi = bias[idx]
            al = (vq - v_lo) / np.maximum(v_hi - v_lo, 1e-9)
            cols = np.arange(len(nu_sub))
            val = (1.0 - al) * P_sub[idx - 1, cols] + al * P_sub[idx, cols]
            acc += wt * val
        # Mild Gaussian prior centered at 0 so flat/noisy maps don't jump to spurious branch diagonals
        scores[k] = float(np.mean(acc)) * np.exp(-0.5 * (gam / 3.5) ** 2)

    best_idx = int(np.argmax(scores))
    return float(gammas[best_idx])


def detect_band_edge_clipping(
    gate: np.ndarray,
    ph_info: dict,
    a_nom: float = 9.5,
    raw_gate_limit: float = 49.6,
) -> tuple[bool, bool, float]:
    """Verify whether gate[0] and gate[-1] are symmetrically clipped +-nu_max endpoints.

    Checks:
      1. Endpoints sit strictly inside raw sweep limits (-50..+50 V), excluding unclipped [-50, 50] V sweeps.
      2. Gate span corresponds to 2*nu_max with nu_max in [3.7, 4.0] under plausible lever arm (+-22%),
         excluding narrow OOD partial windows.
      3. Model-free PH centrosymmetry confirms high overlap (>= 0.68) and endpoint midpoint consistent
         with V_cnp + beta * (half_span)^2 within 1.5 gate steps, excluding asymmetric OOD partial windows.
    """
    dVg = float(np.median(np.diff(gate))) if len(gate) > 1 else 1.0
    g0, g1 = float(gate[0]), float(gate[-1])
    span_nu_nom = (g1 - g0) / max(a_nom, 1e-3)

    left_inside_raw = g0 > -raw_gate_limit
    right_inside_raw = g1 < raw_gate_limit
    span_ok = 5.9 <= span_nu_nom <= 9.8 and len(gate) >= 45

    ph_ok = False
    if ph_info.get("valid", False) and float(ph_info.get("overlap", 0.0)) >= 0.68:
        vcnp = float(ph_info["vcnp"])
        beta = float(ph_info["beta"])
        half_span = 0.5 * (g1 - g0)
        pred_mid = vcnp + beta * (half_span**2)
        obs_mid = 0.5 * (g0 + g1)
        ph_ok = abs(obs_mid - pred_mid) <= max(1.65 * dVg, 1.65)

    left_clipped = bool(left_inside_raw and span_ok and ph_ok)
    right_clipped = bool(right_inside_raw and span_ok and ph_ok)
    return left_clipped, right_clipped, dVg


def detect_cnp_v_gap(bias: np.ndarray, gate: np.ndarray, M_norm: np.ndarray, dE0: float = 0.0) -> list[float]:
    """Locate candidate Charge Neutrality Point (nu=0) gate voltages from low-energy Dirac pseudogap minima."""
    ef_mask = np.abs(bias - dE0) <= 6.5
    mid_mask = (np.abs(bias - dE0) > 8.0) & (np.abs(bias - dE0) <= 28.0)
    if np.count_nonzero(ef_mask) < 2 or np.count_nonzero(mid_mask) < 4:
        return [0.0]

    # At nu = 0 (CNP), flat bands form a V-shaped Dirac minimum right at E_F flanked by +-10..20 meV peaks,
    # whereas at nu = +-4 band edges BOTH E_F and 10..20 meV are depleted (peaks are >30 meV away).
    ef_score = np.mean(M_norm[ef_mask, :], axis=0)
    flank_score = np.mean(M_norm[mid_mask, :], axis=0)
    cnp_contrast = flank_score / (ef_score + 0.15)
    cnp_contrast = gaussian_filter1d(cnp_contrast, 1.0)

    # Prefer interior local maxima of cnp_contrast
    n_g = len(gate)
    cands = []
    for j in range(1, n_g - 1):
        if cnp_contrast[j] >= cnp_contrast[j - 1] and cnp_contrast[j] >= cnp_contrast[j + 1]:
            cands.append((float(cnp_contrast[j]), float(gate[j])))
    cands.sort(reverse=True)
    out = [g for _, g in cands[:3]]
    if not out:
        out = [float(gate[int(np.argmax(cnp_contrast))])]
    return out


def self_calibrate(
    bias: np.ndarray,
    gate: np.ndarray,
    didv_fused: np.ndarray,
    V_cnp_nom: float = 0.0,
    dV_per_nu_nom: float = 9.5,
    allow_clipping_inference: bool = True,
) -> SelfCalibration:
    """Run full theory-free self-calibration and return primary estimate + diverse seed hypotheses."""
    M_norm = _prep_norm_map(bias, didv_fused, smooth_meV=1.2)
    ph = calibrate_centrosymmetry(bias, gate, M_norm, V_cnp_nom=V_cnp_nom, a_nom=dV_per_nu_nom)

    dE0_est = float(ph["de0"]) if ph["valid"] else 0.0
    V_cnp_est = float(ph["vcnp"]) if ph["valid"] else float(V_cnp_nom)
    beta_est = float(ph["beta"]) if ph["valid"] else 0.0
    alpha1_est = float(ph["alpha1"]) if ph["valid"] else 0.0
    ph_asym = float(ph["asym"]) if ph["valid"] else 1.0
    ph_overlap = float(ph["overlap"]) if ph["valid"] else 0.0

    if allow_clipping_inference:
        left_clip, right_clip, dVg = detect_band_edge_clipping(
            gate, ph_info=ph, a_nom=dV_per_nu_nom
        )
    else:
        dVg = float(np.median(np.diff(gate))) if len(gate) > 1 else 1.0
        left_clip, right_clip = False, False

    if left_clip and right_clip:
        # Use nu_max = 3.95 as central primary estimate (60/86 cascades have nu_max in {3.7, 3.8, 3.9, 4.0})
        a_est = float((gate[-1] - gate[0] + dVg) / (2.0 * 3.95))
        edge_mid = 0.5 * float(gate[0] + gate[-1])
        if ph["valid"] and ph_overlap > 0.45 and ph_asym < 0.45:
            b_from_edges = (edge_mid - V_cnp_est) / (3.95**2)
            b_from_beta = beta_est * (a_est**2)
            c_nl_est = float(np.clip(0.65 * b_from_edges + 0.35 * b_from_beta, -0.35, 0.35))
        else:
            c_nl_est = float(np.clip(beta_est * (a_est**2), -0.35, 0.35))
    else:
        a_est = float(dV_per_nu_nom)
        c_nl_est = float(np.clip(beta_est * (a_est**2), -0.35, 0.35))

    gamma_est = estimate_tip_gating_shear(bias, gate, M_norm, V_cnp_est, a_est, dE0_est)

    # Build diverse multi-start hypotheses covering clipped nu_max in {4.0, 3.9, 3.8, 3.7} AND unclipped nominal/OOD
    hyps = [
        dict(
            tag="nominal",
            V_cnp=float(V_cnp_nom),
            dV_per_nu=float(dV_per_nu_nom),
            c_nl=0.0,
            dE0=0.0,
            gamma_tip=0.0,
        ),
        dict(
            tag="ph_nom_a",
            V_cnp=V_cnp_est,
            dV_per_nu=float(dV_per_nu_nom),
            c_nl=float(np.clip(beta_est * (dV_per_nu_nom**2), -0.35, 0.35)),
            dE0=dE0_est,
            gamma_tip=gamma_est,
        ),
    ]
    if left_clip and right_clip:
        edge_mid = 0.5 * float(gate[0] + gate[-1])
        for nmax in (4.0, 3.9, 3.8, 3.7):
            a_nm = float((gate[-1] - gate[0] + dVg) / (2.0 * nmax))
            b_nm = float(np.clip(0.65 * (edge_mid - V_cnp_est) / (nmax**2) + 0.35 * beta_est * (a_nm**2), -0.35, 0.35))
            hyps.insert(
                0 if abs(nmax - 3.9) < 0.05 else len(hyps),
                dict(
                    tag=f"ph_numax_{nmax:.1f}",
                    V_cnp=V_cnp_est,
                    dV_per_nu=a_nm,
                    c_nl=b_nm,
                    dE0=dE0_est,
                    gamma_tip=gamma_est,
                ),
            )
    else:
        cnp_cands = detect_cnp_v_gap(bias, gate, M_norm, dE0=dE0_est)
        for idx_c, vc in enumerate(cnp_cands[:2]):
            if abs(vc - V_cnp_est) > 0.6 or not ph["valid"]:
                hyps.append(
                    dict(
                        tag=f"cnp_vgap_{idx_c}",
                        V_cnp=vc,
                        dV_per_nu=float(dV_per_nu_nom),
                        c_nl=0.0,
                        dE0=dE0_est,
                        gamma_tip=gamma_est,
                    )
                )
        for scale_tag, sc in (("lever_lo", 0.90), ("lever_hi", 1.10)):
            hyps.append(
                dict(
                    tag=scale_tag,
                    V_cnp=V_cnp_est,
                    dV_per_nu=float(dV_per_nu_nom * sc),
                    c_nl=float(np.clip(beta_est * ((dV_per_nu_nom * sc) ** 2), -0.35, 0.35)),
                    dE0=dE0_est,
                    gamma_tip=gamma_est,
                )
            )

    return SelfCalibration(
        V_cnp=V_cnp_est,
        dV_per_nu=a_est,
        c_nl=c_nl_est,
        dE0=dE0_est,
        gamma_tip=gamma_est,
        alpha1_odd=alpha1_est,
        beta_nl=beta_est,
        ph_asymmetry=ph_asym,
        ph_overlap_frac=ph_overlap,
        left_edge_clipped=left_clip,
        right_edge_clipped=right_clip,
        dVg_step=dVg,
        hypotheses=hyps,
    )
