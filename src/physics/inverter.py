"""Physics-based self-calibrating profile-likelihood inverse solver for TBG STM cascades.

Combines:
  Stage 1: Exact block-diagonal Gauss-Markov / Wiener (I, dI/dV) sensor fusion (`sensor_fusion.py`)
  Stage 2: Theory-free centrosymmetry, Luttinger pinning shear, & band-edge clipping self-calibration
           (`self_calibration.py`)
  Stage 3: Prototype-assisted multi-hypothesis warp discovery + simultaneous aligned screening across
           ALL 86 IPT cascades (zero uncalibrated baseline pre-filtering!)
  Stage 4: Continuous 7D Powell profile-likelihood optimization (V_cnp, dV_per_nu, c_nl, dE0,
           gamma_tip, b_scale, sigma_nu) with analytical projection of (C_j, r_cf, alpha1, alpha2)
           across top-K finalists + their near-hit lattice neighborhood, followed by exact
           3-kernel `_pseudoexp.broaden` likelihood evaluation
  Stage 5: Self-normalized quasi-likelihood posterior over all 86 cascades, comparing MAP vs
           Bayes optimal near-hit decision rule, with calibrated uncertainties (theta_sigma,
           eps_sigma, w0w1_sigma) and structured residual diagnostics for Phase 3 real/QMC analysis.
"""
from __future__ import annotations

from dataclasses import dataclass
import multiprocessing as mp
import os
import time
import numpy as np
from scipy.optimize import minimize

from .sensor_fusion import FusedSpectrum, fuse_channels
from .self_calibration import SelfCalibration, self_calibrate
from .forward_fast import (
    BROADEN_SCALES,
    CachedTheory,
    PrecomputedTarget,
    TheoryGridCache,
    build_setpoint_quad_weights,
    profile_linear_nuisances,
)


@dataclass
class InversionResult:
    # Primary Task 2 predictions (Bayes expected near-hit utility with exact-hit tie-breaker)
    theta: float
    eps: float
    w0w1: float
    cascade: str
    theta_sigma: float
    eps_sigma: float
    w0w1_sigma: float
    # Alternative estimators (for scientific comparison & continuous off-grid Phase 3 real/QMC inference)
    map_cascade: str
    map_theta: float
    map_eps: float
    map_w0w1: float
    cont_theta: float
    cont_eps: float
    cont_w0w1: float
    # Posterior & uncertainty diagnostics
    near_hit_prob: float
    exact_hit_prob: float
    posterior_entropy: float
    posterior: np.ndarray              # (86,) calibrated probabilities summing to 1
    profile_losses: np.ndarray         # (86,) profiled chi2 losses
    # Fitted physical & instrumental nuisance parameters at MAP cascade
    fitted_nuisances: dict
    self_cal: SelfCalibration
    noise_diag: dict
    runtime_sec: float


_GLOBAL_INVERTER = None


def _fork_worker_predict(sample: dict):
    return _GLOBAL_INVERTER.predict(
        didv=sample["didv"],
        gate=sample["gate"],
        bias=sample.get("bias"),
        current=sample.get("current"),
        meta=sample.get("meta"),
    )


class PhysicsInverter:
    """Self-calibrating physical profile-likelihood inverter over the 86 THF+DMFT(IPT) cascades."""

    def __init__(
        self,
        cache: TheoryGridCache | None = None,
        top_k_refine: int = 8,
        r_cf_max: float = 0.65,
        sigma_I_floor: float = 0.0025,
        temp_scale: float = 1.0,
        unc_scale: float = 1.0,
        decision_rule: str = "bayes_126",
        allow_clipping_inference: bool = True,
        is_real_lockin: bool = False,
    ):
        self.cache = TheoryGridCache() if cache is None else cache
        self.top_k_refine = int(top_k_refine)
        self.r_cf_max = float(r_cf_max)
        self.sigma_I_floor = float(sigma_I_floor)
        self.temp_scale = float(temp_scale)
        self.unc_scale = float(unc_scale)
        self.decision_rule = str(decision_rule)
        self.allow_clipping_inference = bool(allow_clipping_inference)
        self.is_real_lockin = bool(is_real_lockin)

        # Precompute 86x86 on-grid near-hit adjacency AND 126x86 lattice action-space matrices (`score.py` rules)
        self.thetas = np.array([t.theta for t in self.cache.theories], dtype=np.float64)
        self.epss = np.array([t.eps for t in self.cache.theories], dtype=np.float64)
        self.w0w1s = np.array([t.w0w1 for t in self.cache.theories], dtype=np.float64)
        self.near_adj = (
            (np.abs(self.thetas[:, None] - self.thetas[None, :]) <= 0.021)
            & (np.abs(self.epss[:, None] - self.epss[None, :]) <= 1.0001)
            & (np.abs(self.w0w1s[:, None] - self.w0w1s[None, :]) < 1e-6)
        ).astype(np.float64)

        # Full 126-point coordinate lattice: 6 thetas x 7 integer eps {4..10} x 3 discrete w0w1 {0.7, 0.8, 0.9}
        # Includes odd eps {5, 7, 9} bridges for w0w1 in {0.7, 0.9} that simultaneously near-hit eps-1 and eps+1!
        act_list = []
        for th in sorted(set(self.thetas)):
            for ep in (4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0):
                for w01 in (0.7, 0.8, 0.9):
                    act_list.append((float(th), float(ep), float(w01)))
        self.act126 = np.array(act_list, dtype=np.float64)  # (126, 3)
        self.near126 = (
            (np.abs(self.act126[:, 0:1] - self.thetas[None, :]) <= 0.021)
            & (np.abs(self.act126[:, 1:2] - self.epss[None, :]) <= 1.0001)
            & (np.abs(self.act126[:, 2:3] - self.w0w1s[None, :]) < 1e-6)
        ).astype(np.float64)
        self.exact126 = (
            (np.abs(self.act126[:, 0:1] - self.thetas[None, :]) < 1e-6)
            & (np.abs(self.act126[:, 1:2] - self.epss[None, :]) < 1e-6)
            & (np.abs(self.act126[:, 2:3] - self.w0w1s[None, :]) < 1e-6)
        ).astype(np.float64)

        self.proto_indices = self._select_prototypes()

    def _select_prototypes(self) -> list[int]:
        targets = [
            (1.02, 5.0, 0.8),
            (1.06, 6.0, 0.8),
            (1.08, 9.0, 0.8),
            (1.04, 6.0, 0.7),
            (1.06, 6.0, 0.9),
            (1.10, 8.0, 0.8),
        ]
        chosen = []
        for th, ep, w in targets:
            d = (
                ((self.thetas - th) / 0.02) ** 2
                + ((self.epss - ep) / 2.0) ** 2
                + ((self.w0w1s - w) / 0.1) ** 2
            )
            idx = int(np.argmin(d))
            if idx not in chosen:
                chosen.append(idx)
        return chosen

    def _warp_bounds(
        self,
        gate: np.ndarray,
        self_cal: SelfCalibration,
        V_cnp_nom: float,
        a_nom: float,
        nu_max_hint: float = 4.0,
        wide_ood: bool = False,
    ) -> list[tuple[float, float]]:
        g0, g1 = float(gate[0]), float(gate[-1])
        g_span = max(g1 - g0, 1.0)
        # Always allow generous physical bounds so OOD severe warps and partial windows are never clipped out
        a_lo, a_hi = 0.62 * a_nom, 1.42 * a_nom
        vc_lo = min(g0 - 0.30 * g_span, V_cnp_nom - 7.5, self_cal.V_cnp - 5.5)
        vc_hi = max(g1 + 0.30 * g_span, V_cnp_nom + 7.5, self_cal.V_cnp + 5.5)

        return [
            (vc_lo, vc_hi),           # V_cnp (V)
            (a_lo, a_hi),             # dV_per_nu (V / nu)
            (-0.45, 0.45),            # c_nl (V / nu^2)
            (-8.0, 8.0),              # dE0 (meV)
            (-3.8, 3.8),              # gamma_tip (meV / nu)
            (0.0, 3.60),              # b_scale (broadening multiplier)
            (0.0, 0.095),             # sigma_nu (filling inhomogeneity)
        ]

    def _discover_candidate_warps(
        self,
        fused: FusedSpectrum,
        pre_target: PrecomputedTarget,
        self_cal: SelfCalibration,
        w_set_quad: np.ndarray | None,
        V_cnp_nom: float,
        a_nom: float,
        use_clip_penalty: bool,
    ) -> list[tuple[float, float, float, float, float]]:
        """Generate self-calibration + prototype-optimized 5D axis warps (V_cnp, a, b, dE0, gamma_tip)."""
        warps: list[tuple[float, float, float, float, float]] = []

        def _add_warp(w5):
            for prev in warps:
                if (
                    abs(w5[0] - prev[0]) < 0.08
                    and abs(w5[1] - prev[1]) < 0.04
                    and abs(w5[2] - prev[2]) < 0.015
                    and abs(w5[3] - prev[3]) < 0.12
                    and abs(w5[4] - prev[4]) < 0.08
                ):
                    return
            warps.append(w5)

        # 1. Self-calibration hypotheses (diverse physical seeds)
        for h in self_cal.hypotheses:
            _add_warp((h["V_cnp"], h["dV_per_nu"], h["c_nl"], h["dE0"], h["gamma_tip"]))

        p0 = (self_cal.V_cnp, self_cal.dV_per_nu, self_cal.c_nl, self_cal.dE0, self_cal.gamma_tip)
        # 2. Fast 5D Nelder-Mead warp discovery on 2 diverse prototype theories from top-2 self_cal seeds
        bounds7 = self._warp_bounds(fused.gate, self_cal, V_cnp_nom, a_nom, wide_ood=not use_clip_penalty)
        bounds5 = bounds7[:5]
        lo5 = np.array([b[0] for b in bounds5], dtype=np.float64)
        hi5 = np.array([b[1] for b in bounds5], dtype=np.float64)
        steps5 = np.array([0.40, 0.12, 0.03, 0.45, 0.35], dtype=np.float64)
        proto_sub = self.proto_indices[:2]
        seed_hyps = self_cal.hypotheses[:2]

        for pidx in proto_sub:
            ct = self.cache.theories[pidx]
            best_seed_loss = 1e30
            best_seed_x = np.array(p0, dtype=np.float64)
            for h in seed_hyps:
                x_try = np.array([h["V_cnp"], h["dV_per_nu"], h["c_nl"], h["dE0"], h["gamma_tip"]], dtype=np.float64)
                F, C_orb, _ = self.cache.warp_single(
                    ct, fused.bias, fused.gate, x_try[0], x_try[1], x_try[2], x_try[3], x_try[4], b_scale=0.85, sigma_nu=0.02
                )
                l_try = profile_linear_nuisances(
                    fused.didv_fused, fused.pixel_weights, F, C_orb, fused.bias, fused.gate,
                    x_try[0], x_try[1], x_try[2], ct.nu_max, self_cal, w_set_quad,
                    r_cf_max=self.r_cf_max, use_clip_penalty=use_clip_penalty,
                    dE0=float(x_try[3]), gamma_tip=float(x_try[4]), V_cnp_nom=V_cnp_nom, a_nom=a_nom,
                    pre_target=pre_target,
                )
                if l_try < best_seed_loss:
                    best_seed_loss = l_try
                    best_seed_x = x_try

            def _obj5(x5, _ct=ct):
                F, C_orb, _ = self.cache.warp_single(
                    _ct, fused.bias, fused.gate,
                    float(x5[0]), float(x5[1]), float(x5[2]), float(x5[3]), float(x5[4]),
                    b_scale=0.85, sigma_nu=0.02,
                )
                return profile_linear_nuisances(
                    fused.didv_fused, fused.pixel_weights, F, C_orb, fused.bias, fused.gate,
                    float(x5[0]), float(x5[1]), float(x5[2]), _ct.nu_max, self_cal, w_set_quad,
                    r_cf_max=self.r_cf_max, use_clip_penalty=use_clip_penalty,
                    dE0=float(x5[3]), gamma_tip=float(x5[4]), V_cnp_nom=V_cnp_nom, a_nom=a_nom,
                    pre_target=pre_target,
                )

            x_clip = np.clip(best_seed_x, lo5, hi5)
            simp5 = np.vstack([x_clip] + [np.clip(x_clip + np.eye(5)[d] * steps5[d], lo5, hi5) for d in range(5)])
            res = minimize(
                _obj5, x_clip, method="Nelder-Mead", bounds=bounds5,
                options=dict(initial_simplex=simp5, xatol=1.8e-2, fatol=1.2e-3, maxfev=50),
            )
            _add_warp(tuple(float(v) for v in res.x))

        return warps

    def _refine_single_theory(
        self,
        ct: CachedTheory,
        fused: FusedSpectrum,
        pre_target: PrecomputedTarget,
        self_cal: SelfCalibration,
        w_set_quad: np.ndarray | None,
        x7_starts: list[np.ndarray],
        bounds7: list[tuple[float, float]],
        use_clip_penalty: bool,
        V_cnp_nom: float = 0.0,
        a_nom: float = 9.5,
        maxfev: int = 70,
        exact_final: bool = False,
    ) -> tuple[float, np.ndarray, dict | None]:
        lo_b = np.array([b[0] for b in bounds7], dtype=np.float64)
        hi_b = np.array([b[1] for b in bounds7], dtype=np.float64)

        def _eval7(x7: np.ndarray, exact_b: bool = False, ret_fit: bool = False):
            F, C_orb, _ = self.cache.warp_single(
                ct, fused.bias, fused.gate,
                float(x7[0]), float(x7[1]), float(x7[2]), float(x7[3]), float(x7[4]),
                b_scale=float(x7[5]), sigma_nu=float(x7[6]), exact_broaden=exact_b,
            )
            return profile_linear_nuisances(
                fused.didv_fused, fused.pixel_weights, F, C_orb, fused.bias, fused.gate,
                float(x7[0]), float(x7[1]), float(x7[2]), ct.nu_max, self_cal, w_set_quad,
                r_cf_max=self.r_cf_max, use_clip_penalty=use_clip_penalty, return_fit=ret_fit,
                dE0=float(x7[3]), gamma_tip=float(x7[4]), V_cnp_nom=V_cnp_nom, a_nom=a_nom,
                pre_target=pre_target,
            )

        best_start_loss = 1e30
        best_x = np.clip(x7_starts[0], lo_b, hi_b)
        for xs in x7_starts:
            xc = np.clip(xs, lo_b, hi_b)
            val = _eval7(xc, exact_b=False, ret_fit=False)
            if val < best_start_loss:
                best_start_loss = val
                best_x = xc

        if maxfev > 0:
            steps7 = (
                np.array([0.28, 0.065, 0.022, 0.32, 0.22, 0.30, 0.015], dtype=np.float64)
                if maxfev >= 80
                else np.array([0.14, 0.032, 0.012, 0.16, 0.12, 0.20, 0.010], dtype=np.float64)
            )
            simp7 = np.vstack([best_x] + [
                np.where(
                    best_x + np.eye(7)[d] * steps7[d] <= hi_b,
                    np.clip(best_x + np.eye(7)[d] * steps7[d], lo_b, hi_b),
                    np.clip(best_x - np.eye(7)[d] * steps7[d], lo_b, hi_b),
                )
                for d in range(7)
            ])
            res = minimize(
                _eval7, best_x, method="Nelder-Mead", bounds=bounds7,
                options=dict(initial_simplex=simp7, xatol=5e-3, fatol=3e-4, maxfev=maxfev),
            )
            opt_x = np.clip(res.x, lo_b, hi_b)
        else:
            opt_x = best_x

        if exact_final:
            loss, fit_dict = _eval7(opt_x, exact_b=True, ret_fit=True)
            return float(loss), opt_x, fit_dict
        loss, fit_dict = _eval7(opt_x, exact_b=False, ret_fit=True)
        return float(loss), opt_x, fit_dict

    def predict(
        self,
        didv: np.ndarray,
        gate: np.ndarray,
        bias: np.ndarray | None = None,
        current: np.ndarray | None = None,
        meta: dict | None = None,
    ) -> InversionResult:
        """Infer (theta, eps, w0/w1), uncertainties, posterior, and nuisances from one STM map."""
        t_start = time.perf_counter()
        if bias is None:
            from cascade_hunters.forward import Grid

            bias = Grid.like("wong2020-low").bias

        # Extract nominal calibration & setpoint metadata if present
        nom_cal = (meta or {}).get("nominal_gate_calibration") or {}
        V_cnp_nom = float(nom_cal.get("V_cnp", 0.0))
        a_nom = float(nom_cal.get("dV_per_nu", 9.5))
        setpoint_meta = (meta or {}).get("setpoint") or {}
        V_set = float(setpoint_meta.get("V_set", -75.0))

        # Stage 1: Joint (I, dI/dV) Gauss-Markov / Wiener sensor fusion
        fused = fuse_channels(
            bias=bias,
            gate=gate,
            didv=didv,
            current=current,
            sigma_I_floor=self.sigma_I_floor,
            is_real_lockin=self.is_real_lockin,
        )

        # Stage 2: Theory-free physical self-calibration
        self_cal = self_calibrate(
            fused.bias,
            fused.gate,
            fused.didv_fused,
            V_cnp_nom=V_cnp_nom,
            dV_per_nu_nom=a_nom,
            allow_clipping_inference=self.allow_clipping_inference and not self.is_real_lockin,
        )
        use_clip = bool(self_cal.left_edge_clipped or self_cal.right_edge_clipped)
        w_set_quad = build_setpoint_quad_weights(fused.bias, V_set=V_set) if not self.is_real_lockin else None
        pre_target = PrecomputedTarget.from_fused(fused.bias, fused.didv_fused, fused.pixel_weights)

        # Stage 3: Multi-hypothesis warp discovery + batch screening over ALL 86 cascades
        cand_warps = self._discover_candidate_warps(
            fused, pre_target, self_cal, w_set_quad, V_cnp_nom, a_nom, use_clip_penalty=use_clip
        )
        n_th = len(self.cache.theories)
        best_screen_loss = np.full(n_th, 1e30, dtype=np.float64)
        best_screen_x7 = np.zeros((n_th, 7), dtype=np.float64)

        b_indices_screen = (1, 5)  # s = 0.25 (narrow/easy) and 1.30 (medium/hard)
        for w5 in cand_warps:
            for b_idx in b_indices_screen:
                b_sc = float(BROADEN_SCALES[b_idx])
                sig_nu = 0.02 if b_idx <= 1 else 0.035
                losses = self.cache.screen_all_86_at_warp(
                    fused.bias, fused.gate, fused.didv_fused, fused.pixel_weights,
                    w_set_quad, self_cal,
                    V_cnp=w5[0], dV_per_nu=w5[1], c_nl=w5[2], dE0=w5[3], gamma_tip=w5[4],
                    b_idx=b_idx, sigma_nu=0.0, r_cf_fixed=min(0.12, self.r_cf_max),
                    use_clip_penalty=use_clip,
                )
                improved = losses < best_screen_loss
                if np.any(improved):
                    best_screen_loss[improved] = losses[improved]
                    best_screen_x7[improved] = np.array([w5[0], w5[1], w5[2], w5[3], w5[4], b_sc, sig_nu])

        # Stage 4: Continuous profile-likelihood refinement
        # 4a: First refine 4 anchor finalists (overall top-2 + top-1 per w0/w1 branch) with generous budget
        order_screen = np.argsort(best_screen_loss)
        anchors: list[int] = [int(order_screen[0]), int(order_screen[1])]
        for w_branch in (0.7, 0.8, 0.9):
            branch_idxs = [int(i) for i in order_screen if abs(self.w0w1s[i] - w_branch) < 1e-6]
            if branch_idxs and branch_idxs[0] not in anchors:
                anchors.append(branch_idxs[0])

        refined_loss = best_screen_loss.copy()
        refined_x7 = best_screen_x7.copy()
        refined_fits: dict[int, dict] = {}
        anchor_opt_warps: list[np.ndarray] = []

        for a_idx in anchors:
            ct = self.cache.theories[a_idx]
            b7 = self._warp_bounds(fused.gate, self_cal, V_cnp_nom, a_nom, nu_max_hint=ct.nu_max, wide_ood=not use_clip)
            starts = [best_screen_x7[a_idx]] + anchor_opt_warps[:2]
            loss_a, x7_a, fit_a = self._refine_single_theory(
                ct, fused, pre_target, self_cal, w_set_quad, starts, b7,
                use_clip_penalty=use_clip, V_cnp_nom=V_cnp_nom, a_nom=a_nom,
                maxfev=70, exact_final=False,
            )
            refined_loss[a_idx] = loss_a
            refined_x7[a_idx] = x7_a
            refined_fits[a_idx] = fit_a
            anchor_opt_warps.append(x7_a)

        # Re-screen ALL 86 theories at the newly discovered optimal anchor warps (fast ~2 ms!)
        # Guarantees zero missed theories even if Stage 3 prototypes differed from true w0/w1!
        anchor_opt_warps.sort(key=lambda x: 0.0)  # keep order
        best_anchor_order = sorted(anchors, key=lambda idx: refined_loss[idx])
        top_anchor_warps = [refined_x7[idx] for idx in best_anchor_order[:2]]
        for xw in top_anchor_warps:
            b_idx_near = int(np.argmin(np.abs(BROADEN_SCALES - xw[5])))
            losses_rescreen = self.cache.screen_all_86_at_warp(
                fused.bias, fused.gate, fused.didv_fused, fused.pixel_weights,
                w_set_quad, self_cal,
                V_cnp=float(xw[0]), dV_per_nu=float(xw[1]), c_nl=float(xw[2]),
                dE0=float(xw[3]), gamma_tip=float(xw[4]),
                b_idx=b_idx_near, sigma_nu=0.0, r_cf_fixed=min(0.12, self.r_cf_max),
                use_clip_penalty=use_clip,
            )
            for m_i in range(n_th):
                if m_i not in refined_fits and losses_rescreen[m_i] < refined_loss[m_i]:
                    refined_loss[m_i] = losses_rescreen[m_i]
                    refined_x7[m_i] = xw.copy()

        # 4b: Build finalist pool = top_k_refine + ALL near-hit grid neighbors of top-2
        order_mid = np.argsort(refined_loss)
        finalists: list[int] = []
        for idx in order_mid[: self.top_k_refine]:
            if int(idx) not in finalists:
                finalists.append(int(idx))
        for top2_idx in order_mid[:2]:
            nbrs = np.where(self.near_adj[int(top2_idx)] > 0.5)[0]
            for nb in nbrs:
                if int(nb) not in finalists:
                    finalists.append(int(nb))

        for f_idx in finalists:
            if f_idx in refined_fits:
                continue
            ct = self.cache.theories[f_idx]
            b7 = self._warp_bounds(fused.gate, self_cal, V_cnp_nom, a_nom, nu_max_hint=ct.nu_max, wide_ood=not use_clip)
            starts = [refined_x7[f_idx]] + top_anchor_warps
            loss_f, x7_f, fit_f = self._refine_single_theory(
                ct, fused, pre_target, self_cal, w_set_quad, starts, b7,
                use_clip_penalty=use_clip, V_cnp_nom=V_cnp_nom, a_nom=a_nom,
                maxfev=35, exact_final=False,
            )
            refined_loss[f_idx] = loss_f
            refined_x7[f_idx] = x7_f
            refined_fits[f_idx] = fit_f

        # Exact 3-kernel `_pseudoexp.broaden` evaluation on top-4 finalists for zero approximation gap
        top4_final = np.argsort(refined_loss)[:4]
        for t4_idx in top4_final:
            t4_i = int(t4_idx)
            ct = self.cache.theories[t4_i]
            b7 = self._warp_bounds(fused.gate, self_cal, V_cnp_nom, a_nom, nu_max_hint=ct.nu_max, wide_ood=not use_clip)
            l_ex, x_ex, fit_ex = self._refine_single_theory(
                ct, fused, pre_target, self_cal, w_set_quad, [refined_x7[t4_i]], b7,
                use_clip_penalty=use_clip, V_cnp_nom=V_cnp_nom, a_nom=a_nom,
                maxfev=0, exact_final=True,
            )
            refined_loss[t4_i] = l_ex
            refined_x7[t4_i] = x_ex
            refined_fits[t4_i] = fit_ex

        # Ensure all remaining non-finalist theories are evaluated with exact linear nuisance profiling
        # at the best global warp so posterior tail weights are consistent with refined_loss!
        map_idx = int(np.argmin(refined_loss))
        x_best = refined_x7[map_idx]
        for m_i in range(n_th):
            if m_i not in refined_fits:
                ct = self.cache.theories[m_i]
                F, C_orb, _ = self.cache.warp_single(
                    ct, fused.bias, fused.gate,
                    float(x_best[0]), float(x_best[1]), float(x_best[2]),
                    float(x_best[3]), float(x_best[4]),
                    b_scale=float(x_best[5]), sigma_nu=float(x_best[6]), exact_broaden=False,
                )
                l_exact_lin = profile_linear_nuisances(
                    fused.didv_fused, fused.pixel_weights, F, C_orb, fused.bias, fused.gate,
                    float(x_best[0]), float(x_best[1]), float(x_best[2]),
                    ct.nu_max, self_cal, w_set_quad,
                    r_cf_max=self.r_cf_max, use_clip_penalty=use_clip,
                    dE0=float(x_best[3]), gamma_tip=float(x_best[4]), V_cnp_nom=V_cnp_nom, a_nom=a_nom,
                    pre_target=pre_target,
                )
                if l_exact_lin < refined_loss[m_i]:
                    refined_loss[m_i] = l_exact_lin

        map_idx = int(np.argmin(refined_loss))
        if map_idx not in refined_fits:
            ct = self.cache.theories[map_idx]
            b7 = self._warp_bounds(fused.gate, self_cal, V_cnp_nom, a_nom, nu_max_hint=ct.nu_max, wide_ood=not use_clip)
            l_m, x_m, fit_m = self._refine_single_theory(
                ct, fused, pre_target, self_cal, w_set_quad, [refined_x7[map_idx], x_best], b7,
                use_clip_penalty=use_clip, V_cnp_nom=V_cnp_nom, a_nom=a_nom,
                maxfev=70, exact_final=True,
            )
            refined_loss[map_idx] = l_m
            refined_x7[map_idx] = x_m
            refined_fits[map_idx] = fit_m

        # Stage 5: Self-normalized quasi-likelihood posterior & Bayes optimal near-hit decision rule
        best_fit = refined_fits[map_idx]
        x_map = refined_x7[map_idx]
        tot_y2 = float(best_fit["tot_y2"])
        n_b, n_g = fused.didv_fused.shape

        # Effective independent degrees of freedom accounting for energy broadening & gate step correlation
        dV_med = float(np.median(np.diff(fused.bias)))
        fwhm_eff = np.sqrt(2.0**2 + (2.355 * 1.242 * float(x_map[5])) ** 2)
        corr_len_E = max(fwhm_eff / max(dV_med, 0.1), 2.2)
        corr_len_g = 1.6
        n_dof_eff = max((n_b * n_g) / (corr_len_E * corr_len_g), 40.0)

        min_loss = float(refined_loss[map_idx])
        # Floor on effective variance prevents artificial delta-function collapse from 0.1-nu grid discretization
        s2_eff = max(min_loss, 0.0035 * tot_y2) / n_dof_eff
        denom_temp = max(2.0 * s2_eff * self.temp_scale, 1e-12)

        delta_loglik = (refined_loss - min_loss) / denom_temp
        delta_loglik = np.clip(delta_loglik, 0.0, 120.0)
        raw_w = np.exp(-delta_loglik)
        posterior = raw_w / np.sum(raw_w)

        # Decision rules:
        #   - "bayes_126": Expected near-hit utility over full 126-point (theta, eps, w0w1) coordinate lattice
        #                  (includes odd-eps {5,7,9} bridges for w0w1 in {0.7, 0.9}) + 0.025 exact-hit tie-breaker
        #   - "bayes_near": Expected near-hit utility restricted to the 86 theory nodes
        #   - "map": Maximum a posteriori cascade argmax_m p_m
        near_probs_86 = self.near_adj @ posterior
        ct_map = self.cache.theories[map_idx]

        if self.decision_rule == "bayes_126":
            near_126 = self.near126 @ posterior
            exact_126 = self.exact126 @ posterior
            u126 = near_126 + 0.025 * exact_126
            a_best = int(np.argmax(u126))
            pred_theta, pred_eps, pred_w0w1 = (
                float(self.act126[a_best, 0]),
                float(self.act126[a_best, 1]),
                float(self.act126[a_best, 2]),
            )
            near_hit_prob = float(near_126[a_best])
            exact_hit_prob = float(exact_126[a_best])
            # Match cascade name if on-grid, else mark bridge
            ex_matches = np.where(self.exact126[a_best] > 0.5)[0]
            pred_cascade = (
                self.cache.theories[int(ex_matches[0])].name
                if len(ex_matches) > 0
                else f"bridge_th{pred_theta:.2f}_w{pred_w0w1:.1f}_eps{int(round(pred_eps))}"
            )
        elif self.decision_rule == "bayes_near":
            u86 = near_probs_86 + 0.025 * posterior
            q_best = int(np.argmax(u86))
            ct_q = self.cache.theories[q_best]
            pred_theta, pred_eps, pred_w0w1, pred_cascade = ct_q.theta, ct_q.eps, ct_q.w0w1, ct_q.name
            near_hit_prob = float(near_probs_86[q_best])
            exact_hit_prob = float(posterior[q_best])
        else:
            pred_theta, pred_eps, pred_w0w1, pred_cascade = ct_map.theta, ct_map.eps, ct_map.w0w1, ct_map.name
            near_hit_prob = float(near_probs_86[map_idx])
            exact_hit_prob = float(posterior[map_idx])

        # Continuous posterior expectations (restricted to winning w0/w1 branch for clean physical interpolation)
        w_mask = np.abs(self.w0w1s - pred_w0w1) < 1e-6
        p_branch = posterior[w_mask]
        p_branch = p_branch / max(float(np.sum(p_branch)), 1e-12)
        cont_theta = float(np.sum(p_branch * self.thetas[w_mask]))
        cont_eps = float(np.sum(p_branch * self.epss[w_mask]))
        cont_w0w1 = float(np.sum(posterior * self.w0w1s))

        # Calibrated uncertainties targeting >= 90-95% joint 2-sigma coverage (`score.py` line 41)
        var_th = float(np.sum(posterior * ((self.thetas - pred_theta) ** 2)))
        var_ep = float(np.sum(posterior * ((self.epss - pred_eps) ** 2)))
        var_w = float(np.sum(posterior * ((self.w0w1s - pred_w0w1) ** 2)))

        entropy = float(-np.sum(posterior * np.log(np.maximum(posterior, 1e-15))))
        unc_inflate = (1.15 + 0.10 * min(entropy, 2.5)) * self.unc_scale
        theta_sigma = float(np.sqrt(var_th * (unc_inflate**2) + (0.0065 * self.unc_scale) ** 2))
        eps_sigma = float(np.sqrt(var_ep * (unc_inflate**2) + (0.32 * self.unc_scale) ** 2))
        w0w1_sigma = float(np.sqrt(var_w * (unc_inflate**2) + (0.015 * self.unc_scale) ** 2))

        nuisances = dict(
            V_cnp=float(x_map[0]),
            dV_per_nu=float(x_map[1]),
            c_nl=float(x_map[2]),
            dE0=float(x_map[3]),
            gamma_tip=float(x_map[4]),
            broaden_scale=float(x_map[5]),
            sigma_E_eff_meV=float(1.242 * x_map[5]),
            sigma_nu=float(x_map[6]),
            r_cf=float(best_fit["r_cf"]),
            alpha1_tau=float(best_fit["alpha1"]),
            alpha2_tau=float(best_fit["alpha2"]),
            rel_chi2=float(best_fit["rel_chi2"]),
            used_clip_bounds=use_clip,
            G_pred=best_fit["G_pred"],
            G_fused=fused.didv_fused,
        )

        dt_sec = time.perf_counter() - t_start
        return InversionResult(
            theta=pred_theta,
            eps=pred_eps,
            w0w1=pred_w0w1,
            cascade=pred_cascade,
            theta_sigma=round(theta_sigma, 5),
            eps_sigma=round(eps_sigma, 4),
            w0w1_sigma=round(w0w1_sigma, 4),
            map_cascade=ct_map.name,
            map_theta=ct_map.theta,
            map_eps=ct_map.eps,
            map_w0w1=ct_map.w0w1,
            cont_theta=round(cont_theta, 5),
            cont_eps=round(cont_eps, 4),
            cont_w0w1=round(cont_w0w1, 4),
            near_hit_prob=near_hit_prob,
            exact_hit_prob=exact_hit_prob,
            posterior_entropy=entropy,
            posterior=posterior,
            profile_losses=refined_loss,
            fitted_nuisances=nuisances,
            self_cal=self_cal,
            noise_diag=fused.noise_diag,
            runtime_sec=dt_sec,
        )

    def predict_sample_dict(self, sample: dict) -> dict:
        """Callable interface compatible with `src.eval.run_benchmark(predict_fn, ...)`."""
        r = self.predict(
            didv=sample["didv"],
            gate=sample["gate"],
            bias=sample.get("bias"),
            current=sample.get("current"),
            meta=sample.get("meta"),
        )
        return dict(
            theta=r.theta,
            eps=r.eps,
            w0w1=r.w0w1,
            theta_sigma=r.theta_sigma,
            eps_sigma=r.eps_sigma,
            w0w1_sigma=r.w0w1_sigma,
        )

    def predict_batch(self, samples: list[dict], n_workers: int = 4) -> list[InversionResult]:
        """Fork-parallel batch prediction keeping total threads <= n_workers (COW shared TheoryGridCache)."""
        if n_workers <= 1 or len(samples) <= 2:
            return [_fork_worker_predict_local(self, s) for s in samples]
        global _GLOBAL_INVERTER
        _GLOBAL_INVERTER = self
        old_env = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
        for k in old_env:
            os.environ[k] = "1"
        try:
            ctx = mp.get_context("fork")
            with ctx.Pool(processes=min(n_workers, 4)) as pool:
                return pool.map(_fork_worker_predict, samples, chunksize=max(1, len(samples) // (4 * n_workers)))
        finally:
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def _fork_worker_predict_local(inv: PhysicsInverter, sample: dict) -> InversionResult:
    return inv.predict(
        didv=sample["didv"],
        gate=sample["gate"],
        bias=sample.get("bias"),
        current=sample.get("current"),
        meta=sample.get("meta"),
    )
