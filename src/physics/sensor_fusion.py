"""Physically optimal joint (I, dI/dV) sensor fusion and noise/glitch diagnostics.

Implements the exact block-diagonal Gauss-Markov / Wiener estimator derived in Phase 1:
  - In the STM forward model (`_pseudoexp.py`), noiseless tunneling current I^(0) (nA) and
    differential conductance G^(0) = dI/dV^(0) (nS) share the exact positive column gain
    C_j = s_j * J_j * Gamma_j (setpoint scale * column jitter * tip glitch) and satisfy
    I^(0)_{.,j} = 1e-3 * T_0 @ G^(0)_{.,j}, where T_0 is the cumulative trapezoidal operator
    anchored at V = 0 mV.
  - Because lock-in noise eps^(G) (heteroscedastic white + floor + 1/f pink bias drift) and
    DC current noise eps^(I) (white sigma_I) are independent, Wiener fusion eliminates 1/f
    pink drift in dI/dV at low bias frequencies via I while preserving sharp Kondo peaks at
    high bias frequencies from dI/dV without finite-difference noise amplification or double-counting.
  - Enforces a physical floor sigma_I >= sigma_I_floor (default 0.0025 nA) so the solver never
    brittlely exploits sigma_I = 0 in `_pseudo_set.params_for` and generalizes cleanly to
    DEFAULT_PRIOR, OOD noise regimes, and real lock-in STM measurements.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import numpy as np


@dataclass
class FusedSpectrum:
    bias: np.ndarray            # (N_b,) ascending, mV
    gate: np.ndarray            # (N_g,) ascending, V
    didv_raw: np.ndarray        # (N_b, N_g), nS
    current_raw: np.ndarray | None  # (N_b, N_g), nA or None
    didv_fused: np.ndarray      # (N_b, N_g), nS (Wiener-fused conductance)
    pixel_weights: np.ndarray   # (N_b, N_g), inverse-std weights 1 / sigma_{i,j}
    col_gain_proxy: np.ndarray  # (N_g,), relative column gain / glitch indicator (~1 normal, <<1 or >>1 glitch)
    noise_diag: dict            # estimated sigma_white, sigma_floor, sigma_pink, sigma_I_emp, sigma_I_eff


def canonicalize_axes(
    bias: np.ndarray,
    gate: np.ndarray,
    didv: np.ndarray,
    current: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Ensure bias and gate are strictly 1D ascending float64 arrays, permuting maps accordingly."""
    b = np.asarray(bias, dtype=np.float64).ravel()
    g = np.asarray(gate, dtype=np.float64).ravel()
    G = np.asarray(didv, dtype=np.float64)
    if G.shape == (len(g), len(b)) and len(b) != len(g):
        G = G.T
    assert G.shape == (len(b), len(g)), f"didv shape {G.shape} incompatible with bias {len(b)}, gate {len(g)}"

    I = None
    if current is not None:
        I = np.asarray(current, dtype=np.float64)
        if I.shape == (len(g), len(b)) and len(b) != len(g):
            I = I.T
        assert I.shape == (len(b), len(g)), f"current shape {I.shape} incompatible with didv {G.shape}"

    ib = np.argsort(b)
    ig = np.argsort(g)
    b = b[ib]
    g = g[ig]
    G = G[ib][:, ig]
    if I is not None:
        I = I[ib][:, ig]

    # Replace any isolated NaNs in real experimental maps via linear column interpolation
    if not np.all(np.isfinite(G)):
        G = _fill_nans_colwise(b, G)
    if I is not None and not np.all(np.isfinite(I)):
        I = _fill_nans_colwise(b, I)
    return b, g, G, I


def _fill_nans_colwise(x: np.ndarray, M: np.ndarray) -> np.ndarray:
    out = M.copy()
    for j in range(out.shape[1]):
        col = out[:, j]
        ok = np.isfinite(col)
        if not np.all(ok):
            if np.any(ok):
                out[:, j] = np.interp(x, x[ok], col[ok])
            else:
                out[:, j] = 0.0
    return out


def build_trapezoidal_operator(bias: np.ndarray) -> np.ndarray:
    """Exact N_b x N_b matrix T_0 such that I_raw = T_0 @ g_raw matches `_pseudoexp.py` lines 203-205.

    Note: for G in nS and I in nA, I^(0) = 1e-3 * (T_0 @ G^(0)).
    """
    n = len(bias)
    dV = np.diff(bias)
    T = np.zeros((n, n), dtype=np.float64)
    for k in range(n - 1):
        w = 0.5 * dV[k]
        T[k + 1 :, k] += w
        T[k + 1 :, k + 1] += w

    # Subtract linear interpolation at V = 0.0 so I(V=0) = 0
    if bias[0] <= 0.0 <= bias[-1]:
        idx = int(np.searchsorted(bias, 0.0))
        if idx == 0:
            w0 = np.zeros(n)
            w0[0] = 1.0
        else:
            v_lo, v_hi = bias[idx - 1], bias[idx]
            alpha = (0.0 - v_lo) / max(v_hi - v_lo, 1e-12)
            w0 = (1.0 - alpha) * T[idx - 1] + alpha * T[idx]
        T = T - w0[None, :]
    return T


@lru_cache(maxsize=16)
def _cached_bias_operators(bias_bytes: bytes, n_b: int):
    b = np.frombuffer(bias_bytes, dtype=np.float64)
    T0 = build_trapezoidal_operator(b)
    Ts = 1e-3 * T0
    TtT = Ts.T @ Ts
    K_pink = build_pink_covariance(n_b)
    return T0, Ts, TtT, K_pink
def build_pink_covariance(n_bias: int) -> np.ndarray:
    """Exact 1/f covariance matrix along bias matching `_pink(n, rng)` in `_pseudoexp.py`."""
    freqs = np.fft.rfftfreq(n_bias)
    power = np.zeros_like(freqs)
    power[1:] = 1.0 / freqs[1:]
    mult = np.ones(len(freqs), dtype=np.float64)
    if n_bias % 2 == 0 and len(freqs) > 2:
        mult[1:-1] = 2.0
    elif n_bias % 2 == 1 and len(freqs) > 1:
        mult[1:] = 2.0
    w = mult * power
    # Toeplitz first row via 1D cosine sum: O(N_b^2) instead of O(N_b^3) 3D tensor
    lags = np.arange(n_bias, dtype=np.float64)[:, None]
    ks = np.arange(len(freqs), dtype=np.float64)[None, :]
    r = np.cos(2.0 * np.pi * lags * ks / n_bias) @ w
    idx = np.abs(np.arange(n_bias)[:, None] - np.arange(n_bias)[None, :])
    cov = r[idx]
    return cov / max(float(r[0]), 1e-12)


def fuse_channels(
    bias: np.ndarray,
    gate: np.ndarray,
    didv: np.ndarray,
    current: np.ndarray | None = None,
    sigma_I_floor: float = 0.0025,
    is_real_lockin: bool = False,
) -> FusedSpectrum:
    """Fuse dI/dV and DC current I via Gauss-Markov / Wiener estimation and compute heteroscedastic pixel weights."""
    b, g, G, I = canonicalize_axes(bias, gate, didv, current)
    n_b, n_g = G.shape

    # Estimate relative column gain / glitch scale proxy robustly
    if I is not None:
        # Total monotonic current span across bias is ultra-clean and shares exact C_j
        q_hi = np.percentile(I, 95, axis=0)
        q_lo = np.percentile(I, 5, axis=0)
        span_I = np.maximum(q_hi - q_lo, 1e-6)
        med_span = float(np.median(span_I))
        col_gain = span_I / max(med_span, 1e-6)
    else:
        col_l1 = np.mean(np.abs(G), axis=0)
        med_l1 = float(np.median(col_l1))
        col_gain = np.maximum(col_l1 / max(med_l1, 1e-6), 1e-3)

    # Normalize columns temporarily by col_gain to estimate base noise parameters free of tip glitches
    gain_safe = np.clip(col_gain, 0.05, 20.0)
    G_norm = G / gain_safe[None, :]
    med_G = float(max(np.median(np.maximum(G_norm, 0.0)), 1e-3))

    # High-frequency second-difference noise estimator along bias in G_norm
    # For white noise sigma, Var(G[i+1] - 2 G[i] + G[i-1]) = 6 * sigma^2
    d2_G = G_norm[2:, :] - 2.0 * G_norm[1:-1, :] + G_norm[:-2, :]
    # Separate low-signal pixels (floor noise) from high-signal pixels (white + floor noise)
    G_mid = np.abs(G_norm[1:-1, :])
    low_mask = G_mid <= np.percentile(G_mid, 35)
    high_mask = G_mid >= np.percentile(G_mid, 80)

    mad_scale = 1.4826 / np.sqrt(6.0)
    if np.any(low_mask):
        sigma_floor_abs = max(float(np.median(np.abs(d2_G[low_mask]))) * mad_scale, 0.004 * med_G)
    else:
        sigma_floor_abs = 0.012 * med_G

    if np.any(high_mask):
        sigma_high = float(np.median(np.abs(d2_G[high_mask]))) * mad_scale
        typ_high = max(float(np.median(G_mid[high_mask])), med_G)
        sigma_white_rel = float(np.clip(np.sqrt(max(sigma_high**2 - sigma_floor_abs**2, 0.0)) / typ_high, 0.015, 0.15))
    else:
        sigma_white_rel = 0.035

    sigma_floor_rel = float(np.clip(sigma_floor_abs / med_G, 0.004, 0.10))

    if I is None:
        # No DC current channel: return raw G with heteroscedastic weights
        std_ij = gain_safe[None, :] * np.sqrt(
            (sigma_white_rel * np.maximum(np.abs(G_norm), 0.0)) ** 2 + (sigma_floor_rel * med_G) ** 2
        )
        weights = 1.0 / np.maximum(std_ij, 1e-6)
        diag = dict(
            sigma_white_rel=sigma_white_rel,
            sigma_floor_rel=sigma_floor_rel,
            sigma_pink_rel=0.01,
            sigma_I_emp=None,
            sigma_I_eff=None,
            med_G=med_G,
            used_current=False,
        )
        return FusedSpectrum(b, g, G, None, G.copy(), weights, col_gain, diag)

    # Estimate empirical current noise & pink drift from I vs 1e-3 * T_0 @ G
    T0, Ts, TtT, K_pink = _cached_bias_operators(b.tobytes(), n_b)
    I_from_G = Ts @ G
    res_I = I - I_from_G  # integrates pink + white noise in G, plus white noise in I

    # Second difference of I along bias isolates high-frequency current white noise
    d2_I = I[2:, :] - 2.0 * I[1:-1, :] + I[:-2, :]
    # Subtract second difference of 1e-3 * T0 @ G to cancel true curvature of I^(0)
    d2_res_I = d2_I - (I_from_G[2:, :] - 2.0 * I_from_G[1:-1, :] + I_from_G[:-2, :])
    sigma_I_emp = float(np.median(np.abs(d2_res_I))) * mad_scale

    # On real lock-in STM data, I lacks K_lockin so peak curvature adds ~O(V_mod^2 d^2G/dV^2);
    # enforce at least sigma_I_floor (and larger floor on real lock-in data so high-freq dI/dV dominates peaks).
    floor_I = max(sigma_I_floor, 0.008 if is_real_lockin else sigma_I_floor)
    sigma_I_eff = float(max(sigma_I_emp, floor_I))

    # Estimate 1/f pink noise amplitude from low-frequency drift between I and I_from_G on normal-gain columns
    normal_cols = (col_gain > 0.4) & (col_gain < 2.5)
    if np.any(normal_cols):
        drift_std = float(np.median(np.std(res_I[:, normal_cols], axis=0)))
    else:
        drift_std = float(np.median(np.std(res_I, axis=0)))
    # Integrated 1/f pink noise over ~150 mV span has std ~ 0.035 * sigma_pink_abs
    sigma_pink_abs = float(np.clip(drift_std / 0.035, 0.003 * med_G, 0.08 * med_G))
    sigma_pink_rel = sigma_pink_abs / med_G

    # Base column covariance of G_norm: white+floor average variance * I + pink variance * K_pink
    typ_white_var = (sigma_white_rel * med_G) ** 2 + (sigma_floor_rel * med_G) ** 2
    Sigma_G_base = typ_white_var * np.eye(n_b) + (sigma_pink_abs**2) * K_pink
    Prec_G_base = np.linalg.inv(Sigma_G_base)

    inv_var_I = 1.0 / (sigma_I_eff**2)

    # Group columns by similar gain_safe if glitch columns exist; solve Wiener system cleanly per column
    G_fused = np.empty_like(G)
    # Note: For normal columns (gain_safe ~ 1), Prec_G_j = Prec_G_base / gain_safe_j^2.
    # Multiply through by gain_safe_j^2:
    #   (Prec_G_base + gain_safe_j^2 * inv_var_I * TtT) @ G_fused_j
    #       = Prec_G_base @ G_j + gain_safe_j^2 * inv_var_I * (Ts.T @ I_j)
    # Notice if gain_safe_j << 1 (downward tip glitch), gain_safe_j^2 -> 0 so noisy I_j is automatically downweighted!
    rhs_G_all = Prec_G_base @ G
    rhs_I_all = inv_var_I * (Ts.T @ I)

    # Fast eigendecomposition of symmetric positive-definite pencil (Prec_G_base, inv_var_I * TtT)
    # solves ALL N_g columns simultaneously in O(N_b^2 N_g) without per-column Cholesky!
    L_chol = np.linalg.cholesky(Prec_G_base)
    L_inv = np.linalg.inv(L_chol)
    M_sym = inv_var_I * (L_inv @ TtT @ L_inv.T)
    M_sym = 0.5 * (M_sym + M_sym.T)
    eigvals, U = np.linalg.eigh(M_sym)
    eigvals = np.maximum(eigvals, 0.0)
    # Transform maps: (Prec_G_base + g_j^2 * inv_var_I * TtT)^{-1} = L_inv.T @ U @ diag(1 / (1 + g_j^2 * eigvals)) @ U.T @ L_inv
    Q = U.T @ L_inv  # (N_b, N_b)
    rhs_comb = rhs_G_all + (rhs_I_all * (gain_safe**2)[None, :])  # (N_b, N_g)
    proj = Q @ rhs_comb  # (N_b, N_g)
    denom = 1.0 + eigvals[:, None] * (gain_safe**2)[None, :]
    G_fused = Q.T @ (proj / denom)

    # Post-fusion heteroscedastic pixel weights (pink drift has been removed by Wiener fusion,
    # leaving local white + floor variance scaled by column gain)
    G_fused_norm = G_fused / gain_safe[None, :]
    std_ij = gain_safe[None, :] * np.sqrt(
        (sigma_white_rel * np.maximum(np.abs(G_fused_norm), 0.25 * med_G)) ** 2
        + (sigma_floor_rel * med_G) ** 2
    )
    weights = 1.0 / np.maximum(std_ij, 1e-6)

    diag = dict(
        sigma_white_rel=sigma_white_rel,
        sigma_floor_rel=sigma_floor_rel,
        sigma_pink_rel=sigma_pink_rel,
        sigma_I_emp=sigma_I_emp,
        sigma_I_eff=sigma_I_eff,
        med_G=med_G,
        used_current=True,
    )
    return FusedSpectrum(b, g, G, I, G_fused, weights, col_gain, diag)
