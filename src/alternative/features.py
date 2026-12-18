"""Multi-view nuisance-invariant & canonical spectral feature extraction.

Provides two clearly separated feature views for honest ablations:
  - View 1 (`extract_strict_invariants` + `extract_physics_invariants`):
      Coordinate-invariant physics & geometry fingerprints (ZERO pixel-template matching):
        * Fixed-point CNP (nu=0) spectrum & curvature (strictly invariant to dV_per_nu, c_nl, gamma_tip);
        * Strictly dV_per_nu-invariant Mellin (log-|z| FFT magnitude) descriptors of shift-invariant
          column profiles (prominence, entropy, variance, current IQR) and energy-band projections;
        * Dimensionless cascade reset ratios & cross-ratios, pinned window duty cycles & width ratios;
        * Pinned vs unpinned energy spectra, Hubbard branch splittings, current CDF quantiles;
        * Multi-scale ridge & band trajectories on the canonicalized filling axis.
  - View 2 (`extract_canonical_tensor`):
      Compact multi-scale canonicalized 2D representation (fine/coarse conductance, soft-log
      conductance for remote Gamma_3 bands up to +-66 mV, energy/filling derivatives, and
      PH-symmetrized cumulative current CDF), selectable between `span` (full-band) and `nom`
      (endpoint-free) frames for OOD cropping ablations.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .canonicalize import CanonicalResult


def _downsample_2d(M: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Fast area/bilinear downsampling of a 2D array to (out_h, out_w)."""
    h, w = M.shape
    if h == out_h and w == out_w:
        return M.astype(np.float32, copy=False)
    # Bilinear resampling on uniform index grid
    y = np.linspace(0.0, h - 1.0, out_h)
    x = np.linspace(0.0, w - 1.0, out_w)
    iy = np.clip(np.floor(y).astype(np.int64), 0, h - 2)
    ix = np.clip(np.floor(x).astype(np.int64), 0, w - 2)
    ty = (y - iy)[:, None]
    tx = (x - ix)[None, :]
    out = (
        (1.0 - ty) * ((1.0 - tx) * M[iy[:, None], ix[None, :]] + tx * M[iy[:, None], ix[None, :] + 1])
        + ty * ((1.0 - tx) * M[iy[:, None] + 1, ix[None, :]] + tx * M[iy[:, None] + 1, ix[None, :] + 1])
    )
    return out.astype(np.float32)


def _column_shift_invariant_profiles(
    M: np.ndarray,
    E: np.ndarray,
    I_cdf: np.ndarray,
    E_I: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Per-column profiles strictly invariant to vertical bias shifts (dE0, gamma_tip) and gains.

    Returns dict of 1D arrays of length n_cols:
      - peak_height: max normalized conductance
      - entropy: spectral Shannon entropy along E
      - spread: energy standard deviation
      - skew: standardized energy skewness (odd under PH, shift-invariant)
      - iqr_I: current CDF interquartile energy width V_75 - V_25 (zero pink noise!)
      - skew_I: current CDF quantile skewness
      - adj_jump: L2 spectral change between neighboring columns (reset detector)
    """
    M_pos = np.clip(M.astype(np.float64), 1e-9, None)
    P = M_pos / (np.sum(M_pos, axis=0, keepdims=True) + 1e-12)
    peak_height = np.max(P, axis=0)
    entropy = -np.sum(P * np.log(np.clip(P, 1e-12, 1.0)), axis=0)
    mean_e = np.sum(E[:, None] * P, axis=0)
    centered = E[:, None] - mean_e[None, :]
    var_e = np.sum((centered ** 2) * P, axis=0)
    spread = np.sqrt(np.maximum(var_e, 1e-6))
    skew = np.sum((centered ** 3) * P, axis=0) / (spread ** 3 + 1e-6)

    # Current CDF quantiles: V_q for q in (0.15, 0.25, 0.50, 0.75, 0.85)
    n_cols = I_cdf.shape[1]
    qs = np.array([0.15, 0.25, 0.50, 0.75, 0.85], dtype=np.float64)
    Q = np.zeros((len(qs), n_cols), dtype=np.float64)
    for j in range(n_cols):
        f_col = np.maximum.accumulate(np.clip(I_cdf[:, j].astype(np.float64), 0.0, 1.0))
        if f_col[-1] <= f_col[0] + 1e-6:
            Q[:, j] = 0.0
        else:
            Q[:, j] = np.interp(qs, f_col, E_I)

    iqr_I = Q[3] - Q[1]
    w70_I = Q[4] - Q[0]
    skew_I = (Q[3] + Q[1] - 2.0 * Q[2]) / (iqr_I + 1.0)

    # Adjacent-column L2 jump profile
    diffs = np.linalg.norm(np.diff(P, axis=1), axis=0)
    adj_jump = np.concatenate([[0.0], diffs])
    return dict(
        peak_height=peak_height,
        entropy=entropy,
        spread=spread,
        skew=skew,
        iqr_I=iqr_I,
        w70_I=w70_I,
        skew_I=skew_I,
        q50_I=Q[2],
        adj_jump=adj_jump,
    )


def _mellin_magnitudes(curves: np.ndarray, z: np.ndarray, n_log: int = 32, n_freq: int = 10) -> np.ndarray:
    """Compute strictly scale-invariant Mellin (log-z FFT magnitude) features for (K, nZ) curves.

    Stretching z -> lambda * z shifts u = log(z) -> u + log(lambda), which modifies ONLY
    the FFT phase; the FFT magnitude (with Hann window and mean-removal) is scale-invariant.
    """
    z_max = float(z[-1])
    z_lo = max(0.08 * z_max, float(z[1]) if len(z) > 1 else 0.5)
    if z_max <= z_lo * 1.2:
        return np.zeros(curves.shape[0] * n_freq, dtype=np.float32)

    u_grid = np.linspace(np.log(z_lo), np.log(z_max), n_log)
    z_log = np.exp(u_grid)
    win = np.hanning(n_log)
    out = []
    for k in range(curves.shape[0]):
        c = np.interp(z_log, z, curves[k])
        c = c - np.mean(c)
        spec = np.abs(np.fft.rfft(c * win))
        norm = np.linalg.norm(spec) + 1e-9
        # Skip DC (already removed); keep magnitudes normalized & raw log-amplitude
        mag = spec[1 : 1 + n_freq] / norm
        out.append(mag)
    return np.concatenate(out).astype(np.float32)


def _cascade_geometry_invariants(
    M_fine: np.ndarray,
    M_coarse: np.ndarray,
    E: np.ndarray,
    z: np.ndarray,
    prof: Dict[str, np.ndarray],
) -> np.ndarray:
    """Dimensionless reset ratios, pinned-window duty cycles, and Hubbard branch invariants.

    All filling coordinates are converted to dimensionless ratios so this vector is
    strictly invariant to dV_per_nu.
    """
    # Ridge energies (fine & coarse)
    idx_f = np.argmax(M_fine, axis=0)
    idx_c = np.argmax(M_coarse, axis=0)
    ridge_f = E[idx_f]
    ridge_c = E[idx_c]

    # Pinned masks at two tolerances (4.5 mV and 8.0 mV)
    pin4 = (np.abs(ridge_f) <= 4.5).astype(np.float64)
    pin8 = (np.abs(ridge_f) <= 8.0).astype(np.float64)
    pin_c = (np.abs(ridge_c) <= 6.0).astype(np.float64)

    # Active cascade radius z_act: energy-weighted outer extent where peak stays within |E| <= 28 mV
    in_band = (np.abs(ridge_f) <= 28.0).astype(np.float64)
    if np.any(in_band > 0):
        z_act = float(z[np.where(in_band > 0)[0][-1]])
    else:
        z_act = float(z[-1])
    z_act = max(z_act, 1e-3)
    z_max = max(float(z[-1]), 1e-3)

    # Detect reset events as local peaks of combined ridge jump + adjacent L2 spectral jump
    r_jump = np.abs(np.diff(ridge_f))
    r_jump_pad = np.concatenate([[0.0], r_jump])
    score = (r_jump_pad / (np.std(r_jump_pad) + 1.0)) + 1.5 * (prof["adj_jump"] / (np.std(prof["adj_jump"]) + 1e-6))
    score_sm = gaussian_filter1d(score, 0.8)

    # Find top local maxima with minimum separation (~10% of z_max)
    min_sep = max(3, len(z) // 10)
    cand = []
    for j in range(2, len(z) - 2):
        if score_sm[j] >= score_sm[j - 1] and score_sm[j] >= score_sm[j + 1] and score_sm[j] > 1.2:
            cand.append((float(score_sm[j]), j))
    cand.sort(reverse=True)
    selected_j = []
    for _, j in cand:
        if all(abs(j - s) >= min_sep for s in selected_j):
            selected_j.append(j)
        if len(selected_j) >= 4:
            break
    selected_j.sort()
    resets_z = [float(z[j]) for j in selected_j]
    n_resets = float(len(resets_z))
    while len(resets_z) < 4:
        resets_z.append(0.0)

    # Strictly dimensionless ratios & cross-ratios of resets
    z1, z2, z3, z4 = resets_z
    r12 = z1 / z2 if z2 > 1e-3 else 0.0
    r23 = z2 / z3 if z3 > 1e-3 else 0.0
    r13 = z1 / z3 if z3 > 1e-3 else 0.0
    cr123 = (z2 - z1) / (z3 - z1) if (z3 - z1) > 1e-3 else 0.0
    cr234 = (z3 - z2) / (z4 - z2) if (z4 - z2) > 1e-3 else 0.0
    z_norm = [rz / z_act for rz in resets_z]

    # Contiguous pinned windows (on pin4) -> count, widths normalized by z_act, width ratios
    win_widths = []
    win_centers = []
    in_w = False
    start = 0.0
    for m, zv in zip(pin4 > 0.5, z):
        if m and not in_w:
            in_w = True
            start = float(zv)
        elif not m and in_w:
            in_w = False
            win_widths.append(float(zv) - start)
            win_centers.append(0.5 * (float(zv) + start))
    if in_w:
        win_widths.append(float(z[-1]) - start)
        win_centers.append(0.5 * (float(z[-1]) + start))

    n_pin_win = float(len(win_widths))
    win_norm = [w / z_act for w in win_widths[:4]]
    win_cen = [c / z_act for c in win_centers[:4]]
    while len(win_norm) < 4:
        win_norm.append(0.0)
        win_cen.append(0.0)
    w_ratio12 = win_norm[0] / (win_norm[1] + 1e-3) if win_norm[1] > 0 else 0.0
    w_ratio23 = win_norm[1] / (win_norm[2] + 1e-3) if win_norm[2] > 0 else 0.0

    # Pinned vs unpinned energy spectra (strictly dV_per_nu-invariant!)
    pin_mask = pin4 > 0.5
    unpin_mask = ~pin_mask
    spec_mean = np.mean(M_fine, axis=1)
    spec_std = np.std(M_fine, axis=1)
    spec_p90 = np.percentile(M_fine, 90, axis=1)
    spec_pin = np.mean(M_fine[:, pin_mask], axis=1) if np.any(pin_mask) else spec_mean
    spec_unpin = np.mean(M_fine[:, unpin_mask], axis=1) if np.any(unpin_mask) else spec_mean

    # Upper & lower Hubbard branch peak energies and peak-to-peak splitting
    pos_e = E >= 6.0
    neg_e = E <= -6.0
    e_uhb = float(E[pos_e][np.argmax(spec_unpin[pos_e])]) if np.any(pos_e) else 0.0
    e_lhb = float(E[neg_e][np.argmax(spec_unpin[neg_e])]) if np.any(neg_e) else 0.0
    hubbard_split = e_uhb - e_lhb
    e_uhb_p90 = float(E[pos_e][np.argmax(spec_p90[pos_e])]) if np.any(pos_e) else 0.0
    e_lhb_p90 = float(E[neg_e][np.argmax(spec_p90[neg_e])]) if np.any(neg_e) else 0.0

    # Downsample 1D energy spectra to 24 bins each for compact, crisp shape encoding
    e24 = np.linspace(E[0], E[-1], 24)
    s_mean24 = np.interp(e24, E, spec_mean)
    s_std24 = np.interp(e24, E, spec_std)
    s_pin24 = np.interp(e24, E, spec_pin)
    s_unpin24 = np.interp(e24, E, spec_unpin)

    # Fixed-point CNP (z=0) spectrum & curvature (invariant to dV_per_nu, c_nl, gamma_tip!)
    cnp_fine = np.interp(e24, E, M_fine[:, 0])
    cnp_coarse = np.interp(e24, E, M_coarse[:, 0])
    d2_cnp = np.gradient(np.gradient(cnp_coarse))

    # Global summary stats of shift-invariant column profiles
    prof_stats = []
    for key in ("peak_height", "entropy", "spread", "skew", "iqr_I", "w70_I", "skew_I", "adj_jump"):
        v = prof[key]
        prof_stats.extend([float(np.mean(v)), float(np.std(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75))])

    scalars = np.array(
        [
            n_resets, n_pin_win,
            float(np.mean(pin4)), float(np.mean(pin8)), float(np.mean(pin_c)),
            float(np.mean(in_band)), z_act / z_max,
            r12, r23, r13, cr123, cr234,
            *z_norm, *win_norm, *win_cen, w_ratio12, w_ratio23,
            e_uhb, e_lhb, hubbard_split, e_uhb_p90, e_lhb_p90,
            float(np.mean(np.abs(ridge_f))), float(np.std(ridge_f)),
            float(np.mean(np.abs(ridge_c))), float(np.std(ridge_c)),
            *prof_stats,
        ],
        dtype=np.float32,
    )
    return np.concatenate(
        [scalars, s_mean24, s_std24, s_pin24, s_unpin24, cnp_fine, cnp_coarse, d2_cnp]
    ).astype(np.float32)


def extract_strict_invariants(cr: CanonicalResult) -> np.ndarray:
    """View 1A: Strictly dV_per_nu-invariant + cropping-resilient physics descriptors (~360 dims).

    ZERO reliance on band-edge gate span or pixel-grid template registration!
    Every feature is invariant to (S(V_g), alpha1, V_cnp, c_nl, dE0, gamma_tip, dV_per_nu).
    """
    E = cr.E_grid
    z = cr.z_pos_grid
    Mf = cr.M_phys_fine
    Mc = cr.M_phys_coarse
    Ip = cr.I_phys

    prof = _column_shift_invariant_profiles(Mf, E, Ip, cr.E_grid_I)
    geom = _cascade_geometry_invariants(Mf, Mc, E, z, prof)

    # Energy-band projections along z -> strictly scale-invariant Mellin magnitudes
    bands = [
        np.abs(E) <= 6.0,
        (E > 6.0) & (E <= 22.0),
        (E < -6.0) & (E >= -22.0),
        (E > 22.0) & (E <= 45.0),
        (E < -22.0) & (E >= -45.0),
        np.abs(E) > 45.0,
    ]
    band_curves = np.stack([np.mean(Mf[m], axis=0) for m in bands], axis=0)  # (6, nZ)
    prof_curves = np.stack(
        [prof["peak_height"], prof["entropy"], prof["spread"], prof["iqr_I"], prof["skew_I"], prof["adj_jump"]],
        axis=0,
    )
    mellin_band = _mellin_magnitudes(band_curves, z, n_log=32, n_freq=9)
    mellin_prof = _mellin_magnitudes(prof_curves, z, n_log=32, n_freq=9)

    return np.concatenate([geom, mellin_band, mellin_prof]).astype(np.float32)


def extract_canonical_profiles(cr: CanonicalResult, frame: str = "span") -> np.ndarray:
    """View 1B: Physics-derived 1D cascade profiles along canonical filling axis (~280 dims).

    Captures exact filling-resolved ridge, pinning, column moments, band weights, and
    current CDF quantiles (without raw 2D pixel matching).
    """
    M_pair = cr.M_span if frame == "span" else cr.M_nom
    I_map = cr.I_span if frame == "span" else cr.I_nom
    Mf, Mc = M_pair[0], M_pair[1]
    E = cr.E_grid

    prof = _column_shift_invariant_profiles(Mf, E, I_map, cr.E_grid_I)
    ridge_f = E[np.argmax(Mf, axis=0)] / 66.0
    ridge_c = E[np.argmax(Mc, axis=0)] / 66.0
    pin_soft = np.exp(-0.5 * (E[np.argmax(Mf, axis=0)] / 5.0) ** 2)

    bands = [
        np.abs(E) <= 6.0,
        (E > 6.0) & (E <= 22.0),
        (E < -6.0) & (E >= -22.0),
        (E > 22.0) & (E <= 45.0),
        (E < -22.0) & (E >= -45.0),
        np.abs(E) > 45.0,
    ]
    # Subsample 36 nu columns -> 18 bins by averaging pairs (reduces noise, keeps resolution dnu~0.2)
    def pool2(x: np.ndarray) -> np.ndarray:
        n = (len(x) // 2) * 2
        return 0.5 * (x[:n:2] + x[1:n:2])

    feats = [
        pool2(ridge_f),
        pool2(ridge_c),
        pool2(pin_soft),
        pool2(prof["peak_height"]),
        pool2(prof["entropy"]),
        pool2(prof["spread"] / 30.0),
        pool2(prof["skew"]),
        pool2(prof["iqr_I"] / 30.0),
        pool2(prof["skew_I"]),
        pool2(prof["q50_I"] / 30.0),
        pool2(prof["adj_jump"]),
    ]
    for m in bands:
        feats.append(pool2(np.mean(Mf[m], axis=0)))
    return np.concatenate(feats).astype(np.float32)


def extract_canonical_tensor(cr: CanonicalResult, frame: str = "span") -> np.ndarray:
    """View 2: Multi-scale canonicalized 2D spectral + derivative + current representation.

    Constructs a compact, information-rich representation (~2,100 dims before PCA whitening):
      - Fine canonical conductance M_fine (24 x 24)
      - Coarse canonical conductance M_coarse (24 x 24) [stable under heavy broadening]
      - Soft-log canonical conductance log(M_fine + 0.08) (24 x 24) [enhances remote Gamma_3 & Hubbard bands]
      - Energy gradient dM_coarse/dE (16 x 18) & filling gradient dM_coarse/dnu (16 x 18)
      - Canonical PH-symmetrized cumulative current CDF I_map (16 x 18) [zero pink noise]
    """
    M_pair = cr.M_span if frame == "span" else cr.M_nom
    I_map = cr.I_span if frame == "span" else cr.I_nom
    Mf = M_pair[0].astype(np.float64)
    Mc = M_pair[1].astype(np.float64)
    L_fine = np.log(np.clip(Mf, 0.0, None) + 0.08)

    # Energy and filling derivatives on coarse map (highlights peaks & resets cleanly)
    dE_M = np.gradient(Mc, axis=0)
    dNu_M = np.gradient(Mc, axis=1)

    c1 = _downsample_2d(Mf, 24, 24)
    c2 = _downsample_2d(Mc, 24, 24)
    c3 = _downsample_2d(L_fine, 24, 24)
    c4 = _downsample_2d(dE_M, 16, 18)
    c5 = _downsample_2d(dNu_M, 16, 18)
    c6 = _downsample_2d(I_map, 16, 18)

    # Standardize each channel individually so every modality has balanced variance
    parts = []
    for ch in (c1, c2, c3, c4, c5, c6):
        v = ch.ravel().astype(np.float32)
        v = (v - np.mean(v)) / (np.std(v) + 1e-6)
        parts.append(v)
    return np.concatenate(parts)


def extract_core_tensor(cr: CanonicalResult) -> np.ndarray:
    """View 2C: Partial-window-native interior core tensor (|E| <= 46 mV, z/9.5 in [0, 2.80]).

    100% immune to outer band-edge gate cropping and narrowed bias windows:
      - Fine & coarse canonical conductance (20 x 20)
      - Soft-log canonical conductance (20 x 20)
      - Energy gradient & filling gradient (14 x 14)
    """
    Mf = cr.M_core[0].astype(np.float64)
    Mc = cr.M_core[1].astype(np.float64)
    Lf = np.log(np.clip(Mf, 0.0, None) + 0.08)
    dE_M = np.gradient(Mc, axis=0)
    dNu_M = np.gradient(Mc, axis=1)

    c1 = _downsample_2d(Mf, 20, 20)
    c2 = _downsample_2d(Mc, 20, 20)
    c3 = _downsample_2d(Lf, 20, 20)
    c4 = _downsample_2d(dE_M, 14, 14)
    c5 = _downsample_2d(dNu_M, 14, 14)
    parts = []
    for ch in (c1, c2, c3, c4, c5):
        v = ch.ravel().astype(np.float32)
        v = (v - np.mean(v)) / (np.std(v) + 1e-6)
        parts.append(v)
    return np.concatenate(parts)


def extract_core_profiles(cr: CanonicalResult) -> np.ndarray:
    """View 1C: Interior-core 1D cascade profiles (|E| <= 46 mV, nu_nom in [0, 2.80])."""
    Mf = cr.M_core[0].astype(np.float64)
    Mc = cr.M_core[1].astype(np.float64)
    E = cr.E_grid_core
    M_pos = np.clip(Mf, 1e-9, None)
    P = M_pos / (np.sum(M_pos, axis=0, keepdims=True) + 1e-12)
    peak_h = np.max(P, axis=0)
    ent = -np.sum(P * np.log(np.clip(P, 1e-12, 1.0)), axis=0)
    mean_e = np.sum(E[:, None] * P, axis=0)
    spread = np.sqrt(np.maximum(np.sum(((E[:, None] - mean_e[None, :]) ** 2) * P, axis=0), 1e-6))
    adj = np.concatenate([[0.0], np.linalg.norm(np.diff(P, axis=1), axis=0)])
    ridge_f = E[np.argmax(Mf, axis=0)] / 46.0
    ridge_c = E[np.argmax(Mc, axis=0)] / 46.0
    pin_soft = np.exp(-0.5 * (E[np.argmax(Mf, axis=0)] / 5.0) ** 2)
    bands = [
        np.abs(E) <= 6.0,
        (E > 6.0) & (E <= 20.0),
        (E < -6.0) & (E >= -20.0),
        E > 20.0,
        E < -20.0,
    ]
    def pool2(x: np.ndarray) -> np.ndarray:
        n = (len(x) // 2) * 2
        return 0.5 * (x[:n:2] + x[1:n:2])
    feats = [
        pool2(ridge_f), pool2(ridge_c), pool2(pin_soft),
        pool2(peak_h), pool2(ent), pool2(spread / 25.0), pool2(adj),
    ]
    for m in bands:
        feats.append(pool2(np.mean(Mf[m], axis=0)))
    # Fixed-point CNP slice on core energy grid (20 bins)
    e20 = np.linspace(E[0], E[-1], 20)
    feats.append(np.interp(e20, E, Mf[:, 0]))
    feats.append(np.interp(e20, E, Mc[:, 0]))
    return np.concatenate(feats).astype(np.float32)


def extract_all_views(cr: CanonicalResult) -> Dict[str, np.ndarray]:
    """Extract all feature views + label-free quality vector from a CanonicalResult."""
    strict_inv = extract_strict_invariants(cr)
    prof_span = extract_canonical_profiles(cr, frame="span")
    prof_nom = extract_canonical_profiles(cr, frame="nom")
    prof_core = extract_core_profiles(cr)
    tensor_span = extract_canonical_tensor(cr, frame="span")
    tensor_nom = extract_canonical_tensor(cr, frame="nom")
    tensor_core = extract_core_tensor(cr)
    quality = np.array(
        [
            cr.sym_resid,
            1.0 - cr.sym_corr,
            cr.noise_hf,
            cr.radon_sharpness,
            cr.glitch_frac,
            float(cr.edges_look_full),
        ],
        dtype=np.float32,
    )
    return dict(
        strict_inv=strict_inv,
        physics_span=np.concatenate([strict_inv, prof_span]),
        physics_nom=np.concatenate([strict_inv, prof_nom]),
        physics_core=prof_core,
        tensor_span=tensor_span,
        tensor_nom=tensor_nom,
        tensor_core=tensor_core,
        quality=quality,
    )
