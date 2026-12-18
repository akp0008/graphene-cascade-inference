"""Fast vectorized physical forward operator and analytical linear-nuisance projection.

Matches `_pseudoexp.py` physics identically while achieving ~50-100x speedup via:
  1. In-memory precomputed bank of exact `_pseudoexp.broaden` (thermal * lock-in * Gaussian)
     spectral densities (Af, Ac) on trimmed |w| <= 135 meV (zero truncation error on |V| <= 75 mV).
  2. Batched uniform-grid index interpolation for Stage 1+2 (7-pt Gauss-Hermite nearest-neighbor
     nu-disorder smearing) and Stage 3 (bias offset dE0 + tip-induced gating gamma_tip * nu),
     supporting both single-theory evaluation (~15 us) and simultaneous all-86-theory batch
     screening (~0.8 ms for all 86 theories).
  3. Closed-form analytical projection (profile likelihood) over per-column gains C_j > 0
     (setpoint scale * column jitter * tip glitches), relative c-electron tip weight r_cf, and
     smooth 2-mode log-transmission / tip-DOS background ln tau(V) = alpha1*(V/75) + alpha2*(V/75)^2,
     augmented with a glitch-proof Pseudo-Huber setpoint-consistency prior and physical clipping bounds.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

# 7-point probabilists' Gauss-Hermite quadrature matching `np.polynomial.hermite_e.hermegauss(7)`
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(7)
_GH_X = _GH_X.astype(np.float64)
_GH_W = (_GH_W / _GH_W.sum()).astype(np.float64)

KB_MEV_PER_K = 0.08617333

# Broadening level multipliers s (where level=1 corresponds to T_exp=2.5 K, V_mod=1.25 mV, sigma_E=1.0 meV,
# sigma_eff ~ 1.242 meV) spanning 0 to 3.6x nominal (covers easy, medium, hard, and wide OOD broadening).
BROADEN_SCALES = np.array([0.0, 0.25, 0.50, 0.75, 1.00, 1.30, 1.65, 2.05, 2.50, 3.00, 3.60], dtype=np.float64)


def _kernel_exact(x: np.ndarray, kind: str, s: float) -> np.ndarray:
    """Exact copy of `_pseudoexp._kernel` for bit-identical broadening (overflow-safe)."""
    dx = x[1] - x[0]
    k = np.zeros_like(x)
    if kind == "thermal" and s > 0:
        u = np.clip(np.abs(x) / (2.0 * s), 0.0, 50.0)
        k = np.where(u < 50.0, 1.0 / (4.0 * s * np.cosh(u) ** 2), 0.0)
    elif kind == "lockin" and s > 0:
        k = np.sqrt(np.clip(s**2 - x**2, 0.0, None))
    elif kind == "gauss" and s > 0:
        k = np.exp(-0.5 * (x / s) ** 2)
    if k.sum() * dx < 1e-12 or (s > 0 and np.count_nonzero(k > 1e-3 * k.max()) < 2):
        k = (np.abs(x) < dx / 2.0).astype(float)
    return k / k.sum()


def broaden_exact(L: np.ndarray, w: np.ndarray, T_exp: float, V_mod: float, sigma_E: float) -> np.ndarray:
    """Exact copy of `_pseudoexp.broaden` along last axis."""
    from scipy.signal import fftconvolve

    dw = float(w[1] - w[0])
    half = int(np.ceil(max(10.0 * KB_MEV_PER_K * T_exp, V_mod, 5.0 * sigma_E, 2.0 * dw) / dw))
    x = np.arange(-half, half + 1, dtype=np.float64) * dw
    k = _kernel_exact(x, "thermal", KB_MEV_PER_K * T_exp)
    k = np.convolve(k, _kernel_exact(x, "lockin", V_mod), mode="same")
    k = np.convolve(k, _kernel_exact(x, "gauss", sigma_E), mode="same")
    k /= k.sum()
    if L.ndim == 2:
        return fftconvolve(L, k[None, :], mode="same", axes=1)
    return fftconvolve(L, k[None, None, :], mode="same", axes=2)


def gate_to_nu_safe(gate: np.ndarray, V_cnp: float, dV_per_nu: float, c_nl: float = 0.0) -> np.ndarray:
    """Exact inverse of V_g = V_cnp + nu * dV_per_nu + c_nl * nu^2 with safe discriminant clamping."""
    if abs(c_nl) < 1e-12:
        return (gate - V_cnp) / dV_per_nu
    a, b, c = c_nl, dV_per_nu, V_cnp - gate
    disc = np.maximum(b * b - 4.0 * a * c, 0.0)
    return (-b + np.sqrt(disc)) / (2.0 * a)


@dataclass
class CachedTheory:
    idx: int
    name: str
    theta: float
    eps: float
    w0w1: float
    nu: np.ndarray          # (N_nu,) mirrored sorted
    nu_max: float
    Af_raw: np.ndarray      # (N_nu, N_w) float64
    Ac_raw: np.ndarray      # (N_nu, N_w) float64
    Af_bank: np.ndarray     # (N_B, N_nu, N_w) float32
    Ac_bank: np.ndarray     # (N_B, N_nu, N_w) float32


class TheoryGridCache:
    """In-memory precomputed cache of all 86 mirrored IPT cascades across broadening scales."""

    def __init__(self, cascades: list[dict] | None = None, w_limit: float = 135.0):
        if cascades is None:
            import cascade_hunters as ch

            index_rows = ch.theory_index()
            loaded = [(r, ch.load_theory(r["name"], mirror=True)) for r in index_rows]
        else:
            loaded = cascades

        w_full = loaded[0][1].w
        sel_w = np.abs(w_full) <= w_limit
        self.w = np.asarray(w_full[sel_w], dtype=np.float64)
        self.w0 = float(self.w[0])
        self.dw = float(self.w[1] - self.w[0])
        self.inv_dw = 1.0 / self.dw
        self.n_w = len(self.w)

        self.theories: list[CachedTheory] = []
        self.by_name: dict[str, CachedTheory] = {}

        for idx, (r, cas) in enumerate(loaded):
            assert np.allclose(cas.w[sel_w], self.w), f"Frequency grid mismatch in {r['name']}"
            Af_trim = np.asarray(cas.Af[:, sel_w], dtype=np.float64)
            Ac_trim = np.asarray(cas.Ac[:, sel_w], dtype=np.float64)

            n_b = len(BROADEN_SCALES)
            n_nu = len(cas.nu)
            Af_bank = np.empty((n_b, n_nu, self.n_w), dtype=np.float32)
            Ac_bank = np.empty((n_b, n_nu, self.n_w), dtype=np.float32)
            for kb, s in enumerate(BROADEN_SCALES):
                if s <= 1e-12:
                    Af_bank[kb] = Af_trim.astype(np.float32)
                    Ac_bank[kb] = Ac_trim.astype(np.float32)
                else:
                    Af_bank[kb] = broaden_exact(Af_trim, self.w, 2.5 * s, 1.25 * s, 1.0 * s).astype(np.float32)
                    Ac_bank[kb] = broaden_exact(Ac_trim, self.w, 2.5 * s, 1.25 * s, 1.0 * s).astype(np.float32)

            nu_clean = np.round(np.asarray(cas.nu, dtype=np.float64), 2) + 0.0
            ct = CachedTheory(
                idx=idx,
                name=str(r["name"]),
                theta=float(r["theta"]),
                eps=float(r["eps"]),
                w0w1=float(r["w0w1"]),
                nu=nu_clean,
                nu_max=float(nu_clean[-1]),
                Af_raw=Af_trim,
                Ac_raw=Ac_trim,
                Af_bank=Af_bank,
                Ac_bank=Ac_bank,
            )
            self.theories.append(ct)
            self.by_name[ct.name] = ct

        # Group theories with identical `nu` grids for ultra-fast simultaneous batch screening
        self.nu_groups: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        groups_map: dict[bytes, list[int]] = {}
        for ct in self.theories:
            key = ct.nu.tobytes()
            groups_map.setdefault(key, []).append(ct.idx)
        for key, idxs in groups_map.items():
            idx_arr = np.array(idxs, dtype=np.int32)
            nu_ref = self.theories[idxs[0]].nu
            Af_stack = np.stack([self.theories[i].Af_bank for i in idxs], axis=1)  # (N_B, M_grp, N_nu, N_w)
            Ac_stack = np.stack([self.theories[i].Ac_bank for i in idxs], axis=1)
            self.nu_groups.append((idx_arr, nu_ref, Af_stack, Ac_stack))

    def _interp_broaden_single(self, ct: CachedTheory, b_scale: float) -> tuple[np.ndarray, np.ndarray]:
        s = float(np.clip(b_scale, BROADEN_SCALES[0], BROADEN_SCALES[-1]))
        hi = int(np.searchsorted(BROADEN_SCALES, s))
        if hi == 0:
            return ct.Af_bank[0], ct.Ac_bank[0]
        lo = hi - 1
        al = np.float32((s - BROADEN_SCALES[lo]) / (BROADEN_SCALES[hi] - BROADEN_SCALES[lo]))
        if al <= 1e-6:
            return ct.Af_bank[lo], ct.Ac_bank[lo]
        if al >= 1.0 - 1e-6:
            return ct.Af_bank[hi], ct.Ac_bank[hi]
        return (1.0 - al) * ct.Af_bank[lo] + al * ct.Af_bank[hi], (1.0 - al) * ct.Ac_bank[lo] + al * ct.Ac_bank[hi]

    def warp_single(
        self,
        ct: CachedTheory,
        bias: np.ndarray,
        gate: np.ndarray,
        V_cnp: float,
        dV_per_nu: float,
        c_nl: float,
        dE0: float,
        gamma_tip: float,
        b_scale: float,
        sigma_nu: float = 0.0,
        exact_broaden: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute Stage 1-3 warped (F, C_orb, nu_true) of shape (N_b, N_g) for one theory."""
        nu_true = gate_to_nu_safe(gate, V_cnp, dV_per_nu, c_nl)
        tnu = ct.nu
        n_g = len(gate)

        if exact_broaden:
            s = max(float(b_scale), 0.0)
            if s <= 1e-9:
                Af_b, Ac_b = ct.Af_raw, ct.Ac_raw
            else:
                Af_b = broaden_exact(ct.Af_raw, self.w, 2.5 * s, 1.25 * s, 1.0 * s)
                Ac_b = broaden_exact(ct.Ac_raw, self.w, 2.5 * s, 1.25 * s, 1.0 * s)
        else:
            Af_b, Ac_b = self._interp_broaden_single(ct, b_scale)

        E_q = bias[:, None] - dE0 - gamma_tip * nu_true[None, :]  # (N_b, N_g)
        pos = np.clip((E_q - self.w0) * self.inv_dw, 0.0, self.n_w - 1.000001)
        k0 = pos.astype(np.int32)
        frac = pos - k0
        k_min = int(k0.min())
        k_max = int(k0.max()) + 1
        k0_rel = k0 - k_min
        cols = np.arange(n_g, dtype=np.int32)[None, :]

        Af_sub = Af_b[:, k_min : k_max + 1]
        Ac_sub = Ac_b[:, k_min : k_max + 1]

        if sigma_nu <= 1e-4:
            q = np.clip(nu_true, tnu[0], tnu[-1])
            idx = np.argmin(np.abs(tnu[:, None] - q[None, :]), axis=0)
            Lb_f = Af_sub[idx]
            Lb_c = Ac_sub[idx]
        else:
            pts = np.clip(nu_true[:, None] + sigma_nu * _GH_X[None, :], tnu[0], tnu[-1])
            idx = np.argmin(np.abs(tnu[:, None, None] - pts[None, :, :]), axis=0)
            S = np.zeros((n_g, len(tnu)), dtype=Af_sub.dtype)
            np.add.at(S, (np.arange(n_g)[:, None], idx), _GH_W.astype(Af_sub.dtype)[None, :])
            Lb_f = S @ Af_sub
            Lb_c = S @ Ac_sub

        F = (1.0 - frac) * Lb_f[cols, k0_rel] + frac * Lb_f[cols, k0_rel + 1]
        C_orb = (1.0 - frac) * Lb_c[cols, k0_rel] + frac * Lb_c[cols, k0_rel + 1]
        return np.asarray(F, dtype=np.float64), np.asarray(C_orb, dtype=np.float64), nu_true

    def screen_all_86_at_warp(
        self,
        bias: np.ndarray,
        gate: np.ndarray,
        G_target: np.ndarray,
        W_pix: np.ndarray,
        w_set_quad: np.ndarray | None,
        self_cal,
        V_cnp: float,
        dV_per_nu: float,
        c_nl: float,
        dE0: float,
        gamma_tip: float,
        b_idx: int,
        sigma_nu: float = 0.02,
        r_cf_fixed: float = 0.12,
        use_clip_penalty: bool = True,
    ) -> np.ndarray:
        """Batch-evaluate profiled negative log-likelihood across ALL 86 theories simultaneously (~1 ms)."""
        n_theories = len(self.theories)
        losses = np.empty(n_theories, dtype=np.float64)

        nu_true = gate_to_nu_safe(gate, V_cnp, dV_per_nu, c_nl)
        n_g = len(gate)
        E_q = bias[:, None] - dE0 - gamma_tip * nu_true[None, :]
        pos = np.clip((E_q - self.w0) * self.inv_dw, 0.0, self.n_w - 1.000001)
        k0 = pos.astype(np.int32)        # (N_b, N_g)
        frac = (pos - k0).astype(np.float32)
        k_min = int(k0.min())
        k_max = int(k0.max()) + 1
        k0_rel = k0 - k_min
        cols = np.arange(n_g, dtype=np.int32)[None, :]

        # Pre-apply odd transmission tilt from self_cal for fast screening
        v_scaled = (bias / 75.0).astype(np.float32)
        tau0 = np.exp(np.float32(self_cal.alpha1_odd) * v_scaled)[:, None]  # (N_b, 1)

        W32 = W_pix.astype(np.float32)
        Y32 = W32 * G_target.astype(np.float32)
        tot_y2 = float(np.sum(Y32 * Y32))

        for idx_arr, tnu, Af_stack, Ac_stack in self.nu_groups:
            A_sub = (
                Af_stack[b_idx, :, :, k_min : k_max + 1]
                + np.float32(r_cf_fixed) * Ac_stack[b_idx, :, :, k_min : k_max + 1]
            )  # (M_grp, N_nu, N_w_sub)
            m_grp, n_nu_g, n_w_sub = A_sub.shape
            if sigma_nu <= 1e-4:
                q = np.clip(nu_true, tnu[0], tnu[-1])
                idx = np.argmin(np.abs(tnu[:, None] - q[None, :]), axis=0)
                Lb = A_sub[:, idx, :]  # (M_grp, N_g, N_w_sub)
            else:
                pts = np.clip(nu_true[:, None] + sigma_nu * _GH_X[None, :], tnu[0], tnu[-1])
                idx = np.argmin(np.abs(tnu[:, None, None] - pts[None, :, :]), axis=0)
                S = np.zeros((n_g, n_nu_g), dtype=np.float32)
                np.add.at(S, (np.arange(n_g)[:, None], idx), _GH_W.astype(np.float32)[None, :])
                # Single BLAS sgemm: (N_g, N_nu) @ (N_nu, M_grp * N_w_sub) -> (M_grp, N_g, N_w_sub)
                A_2d = np.ascontiguousarray(np.transpose(A_sub, (1, 0, 2))).reshape(n_nu_g, m_grp * n_w_sub)
                Lb = np.transpose((S @ A_2d).reshape(n_g, m_grp, n_w_sub), (1, 0, 2))

            # Gather (M_grp, N_b, N_g)
            M_pred = ((1.0 - frac)[None, :, :] * Lb[:, cols, k0_rel] + frac[None, :, :] * Lb[:, cols, k0_rel + 1]) * tau0[None, :, :]
            X = M_pred * W32[None, :, :]  # (M_grp, N_b, N_g)
            num = np.maximum(np.sum(X * Y32[None, :, :], axis=1), 0.0)  # (M_grp, N_g)
            den = np.sum(X * X, axis=1) + np.float32(1e-18)             # (M_grp, N_g)
            chi2 = tot_y2 - np.sum((num * num) / den, axis=1, dtype=np.float64)

            if use_clip_penalty:
                nu_max_g = float(tnu[-1])
                pen = compute_clip_penalty(
                    gate, V_cnp, dV_per_nu, c_nl, nu_max_g, self_cal, scale=0.0035 * tot_y2
                )
                chi2 = chi2 + pen

            chi2 = chi2 + compute_warp_prior(V_cnp, dV_per_nu, c_nl, dE0, gamma_tip, tot_y2=tot_y2)

            if w_set_quad is not None:
                C_hat = np.maximum(num / den, 1e-8)  # (M_grp, N_g)
                I_set_mag = np.abs( np.tensordot(M_pred, w_set_quad.astype(np.float32), axes=([1], [0])) ) + 1e-9
                log_prod = np.log(C_hat * I_set_mag)
                med_lp = np.median(log_prod, axis=1, keepdims=True)
                r = (log_prod - med_lp) / 0.15
                huber = np.sum(0.15**2 * (np.sqrt(1.0 + r * r) - 1.0), axis=1, dtype=np.float64)
                chi2 = chi2 + (0.015 * tot_y2 / max(n_g, 1)) * huber

            losses[idx_arr] = chi2

        return losses


def build_setpoint_quad_weights(bias: np.ndarray, V_set: float = -75.0) -> np.ndarray | None:
    """1D quadrature vector w_set (N_b,) such that w_set @ g_raw == |I_raw(V_set)| when V_set and 0 are in bias."""
    if not (bias[0] - 0.5 <= V_set <= bias[-1] + 0.5 and bias[0] <= 0.0 <= bias[-1]):
        return None
    from .sensor_fusion import build_trapezoidal_operator

    T0 = build_trapezoidal_operator(bias)
    v_clamped = float(np.clip(V_set, bias[0], bias[-1]))
    idx = int(np.searchsorted(bias, v_clamped))
    if idx == 0:
        row = T0[0]
    else:
        v_lo, v_hi = bias[idx - 1], bias[idx]
        al = (v_clamped - v_lo) / max(v_hi - v_lo, 1e-12)
        row = (1.0 - al) * T0[idx - 1] + al * T0[idx]
    return np.asarray(-row if v_clamped < 0 else row, dtype=np.float64)


def compute_clip_penalty(
    gate: np.ndarray,
    V_cnp: float,
    dV_per_nu: float,
    c_nl: float,
    nu_max: float,
    self_cal,
    scale: float,
) -> float:
    """Bounded (saturating log-Lorentzian) clipping boundary log-prior.

    Guides (V_cnp, a, b) to match exact per-theory nu_max in {3.7, 3.8, 3.9, 4.0} on clipped maps,
    while saturating logarithmically so an interior-cropped OOD partial window is never trapped.
    """
    pen = 0.0
    dVg = max(float(self_cal.dVg_step), 0.1)
    g0, g1 = float(gate[0]), float(gate[-1])

    V_lo_pred = V_cnp - dV_per_nu * nu_max + c_nl * (nu_max**2)
    V_hi_pred = V_cnp + dV_per_nu * nu_max + c_nl * (nu_max**2)

    if self_cal.left_edge_clipped:
        viol_lo = max(0.0, (g0 - dVg) - V_lo_pred, V_lo_pred - g0)
        pen += scale * float(np.log1p((viol_lo / (0.40 * dVg)) ** 2))
    if self_cal.right_edge_clipped:
        viol_hi = max(0.0, g1 - V_hi_pred, V_hi_pred - (g1 + dVg))
        pen += scale * float(np.log1p((viol_hi / (0.40 * dVg)) ** 2))
    return float(pen)


def compute_warp_prior(
    V_cnp: float,
    dV_per_nu: float,
    c_nl: float,
    dE0: float,
    gamma_tip: float,
    V_cnp_nom: float = 0.0,
    a_nom: float = 9.5,
    tot_y2: float = 1.0,
) -> float:
    """Gentle heavy-tailed Student-t log-prior around nominal calibration.

    Prevents spurious axis-warp overfitting on unwarped `noisy-tip` / `warm-broad` spectra,
    while growing only logarithmically at 3-6 sigma so `hard` and `ood-severe-warp` fits are unimpeded.
    """
    terms = (
        ((V_cnp - V_cnp_nom) / 0.55) ** 2,
        ((dV_per_nu - a_nom) / (0.035 * max(a_nom, 1.0))) ** 2,
        (c_nl / 0.055) ** 2,
        (dE0 / 0.55) ** 2,
        (gamma_tip / 0.55) ** 2,
    )
    return float(0.00035 * tot_y2 * sum(np.log1p(t) for t in terms))


@dataclass
class PrecomputedTarget:
    G_target: np.ndarray
    W_pix: np.ndarray
    W2: np.ndarray
    WY: np.ndarray
    tot_y2: float
    v_norm: np.ndarray
    X_poly: np.ndarray

    @classmethod
    def from_fused(cls, bias: np.ndarray, G_target: np.ndarray, W_pix: np.ndarray) -> "PrecomputedTarget":
        W2 = W_pix * W_pix
        WY = W2 * G_target
        tot_y2 = float(np.sum(WY * G_target))
        v_norm = bias / 75.0
        X_poly = np.column_stack([np.ones(len(bias)), v_norm, v_norm * v_norm])
        return cls(G_target, W_pix, W2, WY, tot_y2, v_norm, X_poly)


def profile_linear_nuisances(
    G_target: np.ndarray,
    W_pix: np.ndarray,
    F: np.ndarray,
    C_orb: np.ndarray,
    bias: np.ndarray,
    gate: np.ndarray,
    V_cnp: float,
    dV_per_nu: float,
    c_nl: float,
    nu_max: float,
    self_cal,
    w_set_quad: np.ndarray | None = None,
    r_cf_max: float = 0.65,
    use_clip_penalty: bool = True,
    return_fit: bool = False,
    n_alt_iters: int = 1,
    dE0: float = 0.0,
    gamma_tip: float = 0.0,
    V_cnp_nom: float = 0.0,
    a_nom: float = 9.5,
    pre_target: PrecomputedTarget | None = None,
):
    """Analytically project out C_j > 0, r_cf in [0, r_cf_max], and smooth ln tau(V) = alpha1*v + alpha2*v^2."""
    n_b, n_g = G_target.shape
    if pre_target is not None:
        W2 = pre_target.W2
        WY = pre_target.WY
        tot_y2 = pre_target.tot_y2
        v_norm = pre_target.v_norm
        X_poly = pre_target.X_poly
    else:
        W2 = W_pix * W_pix
        WY = W2 * G_target
        tot_y2 = float(np.sum(W2 * G_target * G_target))
        v_norm = bias / 75.0
        X_poly = np.column_stack([np.ones(n_b), v_norm, v_norm * v_norm])

    v_norm2 = X_poly[:, 2]
    alpha1 = float(np.clip(self_cal.alpha1_odd, -0.6, 0.6))
    alpha2 = 0.0
    tau = np.exp(alpha1 * v_norm)
    r_cf = 0.12 if r_cf_max > 0 else 0.0

    # 1 pass inside optimizer inner loop (warm-started from self_cal.alpha1_odd), 2 passes for final exact fit
    n_passes = 2 if return_fit else n_alt_iters
    for _ in range(n_passes):
        M_base = F + r_cf * C_orb                     # (N_b, N_g)
        M = tau[:, None] * M_base
        num_c = np.sum(WY * M, axis=0)
        den_c = np.sum(W2 * M * M, axis=0) + 1e-18
        C_hat = np.maximum(num_c / den_c, 1e-8)       # (N_g,)

        if r_cf_max > 0.0:
            tc = tau[:, None] * C_hat[None, :]
            Xf = tc * F
            Xc = tc * C_orb
            res_f = G_target - Xf
            num_r = float(np.sum(W2 * res_f * Xc))
            den_r = float(np.sum(W2 * Xc * Xc)) + 1e-12
            r_cf = float(np.clip(num_r / den_r, 0.0, r_cf_max))

        # Update smooth row-wise transmission tau(V)
        B = (F + r_cf * C_orb) * C_hat[None, :]       # (N_b, N_g)
        row_num = np.sum(WY * B, axis=1)
        row_den = np.sum(W2 * B * B, axis=1) + 1e-18
        tau_emp = np.clip(row_num / row_den, 0.30, 3.30)
        log_tau = np.log(tau_emp)
        u = row_den / max(float(np.mean(row_den)), 1e-12)

        # Solve 3x3 weighted ridge system for [a0, alpha1, alpha2]
        XtU = X_poly.T * u[None, :]
        H = XtU @ X_poly
        H[0, 0] += 1e-6
        H[1, 1] += 0.35
        H[2, 2] += 1.50
        rhs = XtU @ log_tau
        coef = np.linalg.solve(H, rhs)
        alpha1 = float(np.clip(coef[1], -0.65, 0.65))
        alpha2 = float(np.clip(coef[2], -0.35, 0.35))
        tau = np.exp(alpha1 * v_norm + alpha2 * v_norm2)

    # Final exact column gain projection
    M = tau[:, None] * (F + r_cf * C_orb)
    num_c = np.maximum(np.sum(WY * M, axis=0), 0.0)
    den_c = np.sum(W2 * M * M, axis=0) + 1e-18
    C_hat = np.maximum(num_c / den_c, 1e-8)
    chi2_spec = tot_y2 - float(np.sum((num_c * num_c) / den_c))

    chi2_clip = 0.0
    if use_clip_penalty:
        chi2_clip = compute_clip_penalty(gate, V_cnp, dV_per_nu, c_nl, nu_max, self_cal, scale=0.0035 * tot_y2)

    chi2_warp = compute_warp_prior(
        V_cnp, dV_per_nu, c_nl, dE0, gamma_tip, V_cnp_nom=V_cnp_nom, a_nom=a_nom, tot_y2=tot_y2
    )

    chi2_set = 0.0
    if w_set_quad is not None:
        I_set_mag = np.abs(w_set_quad @ M) + 1e-9
        log_prod = np.log(C_hat * I_set_mag)
        med_lp = float(np.median(log_prod))
        r = (log_prod - med_lp) / 0.15
        huber = float(np.sum(0.15**2 * (np.sqrt(1.0 + r * r) - 1.0)))
        chi2_set = (0.015 * tot_y2 / max(n_g, 1)) * huber

    # Mild physical priors on extreme unphysical nuisances
    prior_pen = (0.0005 * tot_y2) * ((alpha1 / 0.5) ** 2 + (alpha2 / 0.25) ** 2) + chi2_warp
    total_loss = chi2_spec + chi2_clip + chi2_set + prior_pen

    if not return_fit:
        return total_loss

    G_pred = M * C_hat[None, :]
    return total_loss, dict(
        chi2_spec=chi2_spec,
        chi2_clip=chi2_clip,
        chi2_set=chi2_set,
        tot_y2=tot_y2,
        rel_chi2=chi2_spec / max(tot_y2, 1e-12),
        r_cf=r_cf,
        alpha1=alpha1,
        alpha2=alpha2,
        tau=tau,
        C_hat=C_hat,
        G_pred=G_pred,
    )
