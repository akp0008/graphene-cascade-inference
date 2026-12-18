"""Precomputed, memory-compact multi-scale theory cascade bank for fast vectorized inference.

Design goals:
- Zero disk bloat (built in RAM in ~1.5 s from the 86 IPT `.npz` files).
- Exact per-cascade `tnu` arrays preserved (handles missing non-converged nu points faithfully).
- Multi-scale Gaussian energy-broadening bank `(Af_bank, Ac_bank)` on a uniform cropped
  frequency grid `[-96, +96] meV` (`dw = 0.5 meV`) so continuous `sigma_eff` evaluation is
  O(1) linear interpolation with zero per-call FFT overhead.
- L3-cache-friendly screening tensors:
  - `T_screen_fast` `(86, N_E_s, 81)` (1 nominal broadened template/theory for Pass-1 SGEMM)
  - `T_screen` `(86 * N_tpl, N_E_s, 81)` (multi-broadening/r_cf bank for Pass-2 SGEMM)
  where every column has exact zero mean (`T / mean(T) - 1`) and precomputed squared norms.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .data import DATA_DIR, build_near_hit_matrix, load_theory_index

# Standard 7-point probabilist's Gauss-Hermite quadrature matching `_pseudoexp.py` line 181
GH7_XS, _gh7_ws = np.polynomial.hermite_e.hermegauss(7)
GH7_WS = (_gh7_ws / _gh7_ws.sum()).astype(np.float32)

# Fast 5-point quadrature for Phase-2a smooth funnel only (Phase-2b/c uses exact 7-point)
GH5_XS, _gh5_ws = np.polynomial.hermite_e.hermegauss(5)
GH5_WS = (_gh5_ws / _gh5_ws.sum()).astype(np.float32)


def exact_effective_sigma(T_exp: float, V_mod: float, sigma_E: float) -> float:
    """Equivalent Gaussian std (meV) matching variance of thermal * lockin * gauss kernels."""
    kb = 0.08617333
    var_th = (np.pi**2 / 3.0) * (kb * max(T_exp, 0.0)) ** 2
    var_li = 0.25 * max(V_mod, 0.0) ** 2
    var_g = max(sigma_E, 0.0) ** 2
    return float(np.sqrt(var_th + var_li + var_g))


@dataclass
class TheoryEntry:
    idx: int
    name: str
    theta: float
    eps: float
    w0w1: float
    nu: np.ndarray          # (n_nu,) sorted exact theory fillings (mirrored)
    nu_min: float
    nu_max: float
    af_bank: np.ndarray     # (n_sig, n_nu, n_w) float32 on w_grid (C-contiguous)
    ac_bank: np.ndarray     # (n_sig, n_nu, n_w) float32 on w_grid (C-contiguous)


class TheoryBank:
    """Precomputed bank of all 86 IPT cascades for Stage-1 screening and Stage-2 exact inference."""

    def __init__(
        self,
        sigma_grid: tuple[float, ...] = (0.0, 0.4, 0.8, 1.2, 1.7, 2.2, 2.8, 3.5, 4.4, 5.6, 7.0),
        w_lim: float = 96.0,
        w_step: float = 0.25,
        screen_emax: float = 64.0,
        screen_estep: float = 2.0,
        screen_templates: tuple[tuple[float, float], ...] = (
            (0.6, 0.05),
            (1.7, 0.10),
            (3.2, 0.15),
            (1.7, 0.35),
        ),
        screen_obs_smooth: float = 1.5,
    ):
        self.sigma_grid = np.asarray(sigma_grid, dtype=np.float64)
        self.w_lim = float(w_lim)
        self.w_step = float(w_step)
        self.screen_emax = float(screen_emax)
        self.screen_estep = float(screen_estep)
        self.screen_templates = tuple(screen_templates)
        self.screen_obs_smooth = float(screen_obs_smooth)

        self.index = load_theory_index()
        self.n_theories = len(self.index)
        self.names = [r["name"] for r in self.index]
        self.name_to_idx = {r["name"]: i for i, r in enumerate(self.index)}
        self.thetas = np.array([r["theta"] for r in self.index], dtype=np.float64)
        self.eps = np.array([r["eps"] for r in self.index], dtype=np.float64)
        self.w0w1 = np.array([r["w0w1"] for r in self.index], dtype=np.float64)
        self.near_hit = build_near_hit_matrix(self.index)

        # Fast load: read only (w, nu, A_f, A_c) from each .npz (skipping unused complex64 sigma)
        def _load_mirrored_fast(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            with np.load(DATA_DIR / "theory" / "ipt" / f"{name}.npz") as z:
                w = z["w"].astype(np.float64)
                nu_pos = np.round(z["nu"], 2).astype(np.float64)
                af_pos = z["A_f"].astype(np.float32)
                ac_pos = z["A_c"].astype(np.float32)
            neg = nu_pos > 1e-9
            nu = np.concatenate([-nu_pos[neg][::-1], nu_pos])
            af = np.concatenate([af_pos[neg][::-1, ::-1], af_pos], axis=0)
            ac = np.concatenate([ac_pos[neg][::-1, ::-1], ac_pos], axis=0)
            return w, nu, af, ac

        w_full, _, _, _ = _load_mirrored_fast(self.names[0])
        dw_full = float(w_full[1] - w_full[0])
        pad_sel = np.abs(w_full) <= (self.w_lim + 18.0)
        w_pad = w_full[pad_sel]
        crop_in_pad = np.abs(w_pad) <= (self.w_lim + 1e-9)
        w_raw = w_pad[crop_in_pad]

        decim = max(1, int(round(self.w_step / dw_full)))
        if not np.isclose(decim * dw_full, self.w_step, atol=1e-6):
            raise ValueError(f"w_step={self.w_step} is not an integer multiple of dw_full={dw_full}")
        self.w_grid = w_raw[::decim].copy()
        self.w0 = float(self.w_grid[0])
        self.inv_dw = 1.0 / float(self.w_grid[1] - self.w_grid[0])
        self.n_w = len(self.w_grid)

        # Screening grids
        self.nu_screen = np.round(np.arange(-4.0, 4.0001, 0.1), 2)
        self.n_nu_screen = len(self.nu_screen)
        self.E_screen = np.arange(-self.screen_emax, self.screen_emax + 1e-9, self.screen_estep)
        self.n_E_screen = len(self.E_screen)
        n_tpl = len(self.screen_templates)
        self.n_tpl = n_tpl

        self.T_screen = np.empty((self.n_theories * n_tpl, self.n_E_screen, self.n_nu_screen), dtype=np.float32)
        self.T_screen_col_norm2 = np.empty((self.n_theories * n_tpl, self.n_nu_screen), dtype=np.float32)
        self.entries: list[TheoryEntry] = []

        screen_w_pos = (self.E_screen - w_pad[0]) / dw_full
        screen_w_i0 = np.floor(screen_w_pos).astype(int)
        screen_w_frac = (screen_w_pos - screen_w_i0).astype(np.float32)

        for idx, row in enumerate(self.index):
            _, nu_m, af_m, ac_m = _load_mirrored_fast(row["name"])
            af_pad = np.ascontiguousarray(af_m[:, pad_sel], dtype=np.float32)
            ac_pad = np.ascontiguousarray(ac_m[:, pad_sel], dtype=np.float32)
            n_nu = len(nu_m)

            af_bank = np.empty((len(self.sigma_grid), n_nu, self.n_w), dtype=np.float32)
            ac_bank = np.empty((len(self.sigma_grid), n_nu, self.n_w), dtype=np.float32)
            for s_i, sig in enumerate(self.sigma_grid):
                if sig <= 1e-6:
                    afb, acb = af_pad, ac_pad
                else:
                    sig_px = float(sig / dw_full)
                    afb = gaussian_filter1d(af_pad, sig_px, axis=1, mode="nearest")
                    acb = gaussian_filter1d(ac_pad, sig_px, axis=1, mode="nearest")
                af_bank[s_i] = afb[:, crop_in_pad][:, ::decim]
                ac_bank[s_i] = acb[:, crop_in_pad][:, ::decim]

            entry = TheoryEntry(
                idx=idx,
                name=row["name"],
                theta=float(row["theta"]),
                eps=float(row["eps"]),
                w0w1=float(row["w0w1"]),
                nu=nu_m,
                nu_min=float(nu_m[0]),
                nu_max=float(nu_m[-1]),
                af_bank=af_bank,
                ac_bank=ac_bank,
            )
            self.entries.append(entry)

            nu_map = np.argmin(np.abs(entry.nu[:, None] - self.nu_screen[None, :]), axis=0)
            for t_i, (sig_tpl, r_cf_tpl) in enumerate(self.screen_templates):
                L_pad = af_pad + np.float32(r_cf_tpl) * ac_pad
                sig_tot = float(np.hypot(sig_tpl, self.screen_obs_smooth))
                Lb = gaussian_filter1d(L_pad, sig_tot / dw_full, axis=1, mode="nearest")
                L_e = (np.float32(1.0) - screen_w_frac) * Lb[:, screen_w_i0] + screen_w_frac * Lb[:, screen_w_i0 + 1]
                M = np.maximum(L_e[nu_map].T, np.float32(0.0))
                M = M / (M.mean(axis=0, keepdims=True) + np.float32(1e-12)) - np.float32(1.0)
                flat_idx = idx * n_tpl + t_i
                self.T_screen[flat_idx] = M
                self.T_screen_col_norm2[flat_idx] = np.sum(M * M, axis=0)

        # Single-template fast Pass-1 bank (uses template index 1: sigma=1.7, r_cf=0.10)
        self.T_screen_fast = np.ascontiguousarray(self.T_screen[1::n_tpl])
        self.T_screen_fast_col_norm2 = np.ascontiguousarray(self.T_screen_col_norm2[1::n_tpl])

    def eval_lf_lc(
        self,
        th_idx: int,
        bias: np.ndarray,
        nu_true: np.ndarray,
        dE0: float,
        gamma_tip: float,
        sigma_eff: float,
        sigma_nu: float = 0.0,
        linear_nu: bool = False,
        fast_gh5: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fast vectorized float32 evaluation of (L_f, L_c) of shape (n_bias, n_gate).

        - linear_nu=True: smooth 2-pt linear interpolation in `nu` for Phase-2a basin finding (3x faster).
        - linear_nu=False, sigma_nu<=1e-3: exact nearest-neighbor in `entry.nu` matching `_pseudoexp.py`.
        - linear_nu=False, sigma_nu>1e-3: exact 7-pt Gauss-Hermite nearest-neighbor smearing.
        """
        e = self.entries[th_idx]
        n_w = self.n_w
        n_g = len(nu_true)
        tnu = e.nu
        n_tnu = len(tnu)

        # 1. Precompute bias interpolation indices (n_gate, n_bias) -> flat index offsets within each row
        E_eval = bias[None, :] - (dE0 + gamma_tip * nu_true)[:, None]
        fpos = (E_eval - self.w0) * self.inv_dw
        np.clip(fpos, 0.0, n_w - 1.0001, out=fpos)
        i0 = fpos.astype(np.int32)
        frac = (fpos - i0).astype(np.float32)
        omf = np.float32(1.0) - frac

        # 2. Sigma bank interpolation weights
        sig = float(np.clip(sigma_eff, self.sigma_grid[0], self.sigma_grid[-1]))
        si = int(np.searchsorted(self.sigma_grid, sig, side="right")) - 1
        si = max(0, min(si, len(self.sigma_grid) - 2))
        s0, s1 = self.sigma_grid[si], self.sigma_grid[si + 1]
        alpha_s = (sig - s0) / (s1 - s0 + 1e-12)
        if alpha_s <= 1e-5:
            af_flat = e.af_bank[si].ravel()
            ac_flat = e.ac_bank[si].ravel()
            blend_sig = False
        elif alpha_s >= 1.0 - 1e-5:
            af_flat = e.af_bank[si + 1].ravel()
            ac_flat = e.ac_bank[si + 1].ravel()
            blend_sig = False
        else:
            blend_sig = True
            ws0 = np.float32(1.0 - alpha_s)
            ws1 = np.float32(alpha_s)
            af0_flat = e.af_bank[si].ravel()
            af1_flat = e.af_bank[si + 1].ravel()
            ac0_flat = e.ac_bank[si].ravel()
            ac1_flat = e.ac_bank[si + 1].ravel()

        def _gather_at_nu_idx(idx_nu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            base = (idx_nu * n_w)[:, None] + i0
            base1 = base + 1
            if not blend_sig:
                lf_r = omf * af_flat[base] + frac * af_flat[base1]
                lc_r = omf * ac_flat[base] + frac * ac_flat[base1]
            else:
                lf_r = ws0 * (omf * af0_flat[base] + frac * af0_flat[base1]) + ws1 * (omf * af1_flat[base] + frac * af1_flat[base1])
                lc_r = ws0 * (omf * ac0_flat[base] + frac * ac0_flat[base1]) + ws1 * (omf * ac1_flat[base] + frac * ac1_flat[base1])
            return lf_r, lc_r

        # 3a. Smooth 2-point linear interpolation in nu (fast Phase-2a basin finder)
        if linear_nu:
            q = np.clip(nu_true, e.nu_min, e.nu_max)
            pos = np.clip(np.searchsorted(tnu, q), 1, n_tnu - 1)
            left = pos - 1
            wt_r = ((q - tnu[left]) / (tnu[pos] - tnu[left] + 1e-12)).astype(np.float32)[:, None]
            wt_l = np.float32(1.0) - wt_r
            lf_l, lc_l = _gather_at_nu_idx(left)
            lf_r, lc_r = _gather_at_nu_idx(pos)
            return (wt_l * lf_l + wt_r * lf_r).T, (wt_l * lc_l + wt_r * lc_r).T

        # 3b. Exact nearest-neighbor in theory nu
        if sigma_nu <= 1e-3:
            q = np.clip(nu_true, e.nu_min, e.nu_max)
            pos = np.clip(np.searchsorted(tnu, q), 1, n_tnu - 1)
            left = pos - 1
            idx_nu = np.where(np.abs(tnu[pos] - q) < np.abs(tnu[left] - q), pos, left)
            lf_g, lc_g = _gather_at_nu_idx(idx_nu)
            return lf_g.T, lc_g.T

        # 3c. Exact Gauss-Hermite nearest-neighbor smearing
        gh_xs = GH5_XS if fast_gh5 else GH7_XS
        gh_ws = GH5_WS if fast_gh5 else GH7_WS
        lf_acc = np.zeros((n_g, len(bias)), dtype=np.float32)
        lc_acc = np.zeros((n_g, len(bias)), dtype=np.float32)
        for x_k, w_k in zip(gh_xs, gh_ws):
            q = np.clip(nu_true + sigma_nu * float(x_k), e.nu_min, e.nu_max)
            pos = np.clip(np.searchsorted(tnu, q), 1, n_tnu - 1)
            left = pos - 1
            idx_nu = np.where(np.abs(tnu[pos] - q) < np.abs(tnu[left] - q), pos, left)
            lf_k, lc_k = _gather_at_nu_idx(idx_nu)
            lf_acc += w_k * lf_k
            lc_acc += w_k * lc_k
        return lf_acc.T, lc_acc.T
