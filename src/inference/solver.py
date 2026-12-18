"""High-level Cascade Hunters Joint Physical + Instrumental-Nuisance Inference Solver.

Pipeline per spectrum:
1. Theory-agnostic geometric self-calibration (gate-edge bounds + exact particle-hole
   centrosymmetry alignment).
2. Global 5D warp screening over all 86 theories via BLAS SGEMM (retains truth even under
   severe calibration distortions).
3. Two-phase high-resolution exact profile-likelihood refinement on top-K theories plus all
   near-hit neighbors of the top-M modes, with analytical closed-form elimination of column
   gains, c/f weight, and smooth tip/transmission polynomial.
4. Scale-invariant posterior calibration over the 86 theories (fitted strictly on held-out
   fresh synthetic simulations, never on dev labels) + Expected Near-Hit Bayes decision rule
   and honest calibrated uncertainties (theta_sigma, eps_sigma, w0w1_sigma).
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

from src.shared.theory_cache import TheoryBank
from .refine import RefineCandidateResult, refine_shortlist
from .screening import ScreenResult, screen_all_theories
from .self_calibration import SelfCalResult, self_calibrate


@dataclass
class CalibrationParams:
    """Scale-invariant posterior temperature & uncertainty floors calibrated on calib_indep."""
    beta: float = 22.0             # softmax(-beta * log(MSE_k))
    sigma_floor_theta: float = 0.008
    sigma_floor_eps: float = 0.40
    sigma_floor_w0w1: float = 0.015


@dataclass
class PredictionResult:
    theta: float
    eps: float
    w0w1: float
    theta_sigma: float
    eps_sigma: float
    w0w1_sigma: float
    cascade: str
    map_cascade: str
    probs: np.ndarray              # (N_th,) calibrated posterior over all 86 theories
    expected_near_hit: float       # posterior expected near-hit probability at chosen q*
    entropy: float                 # posterior Shannon entropy (nats)
    best_mse: float
    best_r2: float
    best_params: dict[str, float]
    self_cal: SelfCalResult
    screen: ScreenResult
    refined: list[RefineCandidateResult]
    elapsed_s: float


def compute_posterior_from_refined(
    n_theories: int,
    refined: list[RefineCandidateResult],
    beta: float,
) -> np.ndarray:
    """Compute scale-invariant softmax posterior p_k proportional to (MSE_k)^(-beta)."""
    log_p = np.full(n_theories, -1e9, dtype=np.float64)
    eps_mse = 1e-10
    for r in refined:
        log_p[r.th_idx] = -beta * np.log(max(r.mse, eps_mse))
    m = float(np.max(log_p))
    w = np.exp(np.clip(log_p - m, -700.0, 0.0))
    w[log_p <= -1e8] = 0.0
    s = float(np.sum(w))
    if s <= 0.0:
        p = np.zeros(n_theories, dtype=np.float64)
        p[refined[0].th_idx] = 1.0
        return p
    return w / s


def _build_126_lattice() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full 6 theta x 7 integer eps x 3 discrete w0w1 = 126-point valid action lattice."""
    thetas = np.array([1.00, 1.02, 1.04, 1.06, 1.08, 1.10], dtype=np.float64)
    eps_vals = np.array([4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], dtype=np.float64)
    ws = np.array([0.7, 0.8, 0.9], dtype=np.float64)
    t_arr, e_arr, w_arr = [], [], []
    for w in ws:
        for t in thetas:
            for e in eps_vals:
                t_arr.append(t)
                e_arr.append(e)
                w_arr.append(w)
    return np.array(t_arr), np.array(e_arr), np.array(w_arr)


_LAT126_T, _LAT126_E, _LAT126_W = _build_126_lattice()


def choose_decision(
    bank: TheoryBank,
    probs: np.ndarray,
    decision_rule: str = "expected_near_hit",
    calib: CalibrationParams | None = None,
) -> dict[str, Any]:
    """Select prediction (theta, eps, w0w1) and calibrated sigmas from posterior probs.

    Supported decision_rule values:
    - 'map': argmax_i p_i (exact-hit optimal)
    - 'expected_near_hit' or 'eu_86': Bayes near-hit utility over the 86 theory grid points
    - 'eu_126': Bayes near-hit utility over the full 126 coordinate lattice (includes odd eps
      bridges {5, 7, 9} for w0/w1 in {0.7, 0.9} when posterior splits across adjacent even eps)
    """
    cal = calib if calib is not None else CalibrationParams()
    map_idx = int(np.argmax(probs))

    if decision_rule in ("expected_near_hit", "eu_86"):
        nh_prob = probs @ bank.near_hit.astype(np.float64)
        util = nh_prob + 1e-3 * probs
        q_idx = int(np.argmax(util))
        exp_nh = float(nh_prob[q_idx])
        th_q = float(bank.thetas[q_idx])
        ep_q = float(bank.eps[q_idx])
        w_q = float(bank.w0w1[q_idx])
        cas_q = bank.names[q_idx]
    elif decision_rule == "eu_126":
        # (86, 126) near-hit indicator matrix
        nh_mat = (
            (np.abs(bank.thetas[:, None] - _LAT126_T[None, :]) <= 0.021)
            & (np.abs(bank.eps[:, None] - _LAT126_E[None, :]) <= 1.0001)
            & (np.abs(bank.w0w1[:, None] - _LAT126_W[None, :]) < 1e-6)
        )
        ex_mat = (
            (np.abs(bank.thetas[:, None] - _LAT126_T[None, :]) < 1e-6)
            & (np.abs(bank.eps[:, None] - _LAT126_E[None, :]) < 1e-6)
            & (np.abs(bank.w0w1[:, None] - _LAT126_W[None, :]) < 1e-6)
        )
        nh_prob = probs @ nh_mat.astype(np.float64)
        ex_prob = probs @ ex_mat.astype(np.float64)
        # Prefer exact grid point whenever near-hit utility ties (e.g. confident posterior)
        util = nh_prob + 1e-3 * ex_prob
        q126 = int(np.argmax(util))
        exp_nh = float(nh_prob[q126])
        th_q = float(_LAT126_T[q126])
        ep_q = float(_LAT126_E[q126])
        w_q = float(_LAT126_W[q126])
        # Nearest/matching cascade label for reporting
        match = np.where(ex_mat[:, q126])[0]
        cas_q = bank.names[int(match[0])] if len(match) else f"lat126_th{th_q:.2f}_w{w_q:.1f}_eps{int(round(ep_q))}"
        q_idx = int(match[0]) if len(match) else map_idx
    elif decision_rule == "map":
        q_idx = map_idx
        exp_nh = float((probs @ bank.near_hit.astype(np.float64))[q_idx])
        th_q = float(bank.thetas[q_idx])
        ep_q = float(bank.eps[q_idx])
        w_q = float(bank.w0w1[q_idx])
        cas_q = bank.names[q_idx]
    else:
        raise ValueError(f"Unknown decision_rule={decision_rule!r}")

    var_th = float(np.sum(probs * (bank.thetas - th_q) ** 2))
    var_ep = float(np.sum(probs * (bank.eps - ep_q) ** 2))
    var_w = float(np.sum(probs * (bank.w0w1 - w_q) ** 2))

    sig_th = float(np.sqrt(var_th + cal.sigma_floor_theta**2))
    sig_ep = float(np.sqrt(var_ep + cal.sigma_floor_eps**2))
    sig_w = float(np.sqrt(var_w + cal.sigma_floor_w0w1**2))

    p_pos = probs[probs > 1e-15]
    entropy = float(-np.sum(p_pos * np.log(p_pos)))

    return {
        "q_idx": q_idx,
        "map_idx": map_idx,
        "cascade": cas_q,
        "theta": th_q,
        "eps": ep_q,
        "w0w1": w_q,
        "theta_sigma": sig_th,
        "eps_sigma": sig_ep,
        "w0w1_sigma": sig_w,
        "expected_near_hit": exp_nh,
        "entropy": entropy,
    }


def fit_temperature_and_floors(
    bank: TheoryBank,
    refined_list: list[list[RefineCandidateResult]],
    true_indices: list[int],
    decision_rule: str = "expected_near_hit",
    target_coverage: float = 0.95,
) -> CalibrationParams:
    """Calibrate beta (NLL-optimal) and uncertainty floors strictly on an independent calib split."""
    n_th = bank.n_theories
    true_arr = np.asarray(true_indices, dtype=np.int64)

    def nll(beta: float) -> float:
        loss = 0.0
        for ref, ti in zip(refined_list, true_arr):
            p = compute_posterior_from_refined(n_th, ref, beta)
            loss -= float(np.log(max(p[ti], 1e-12)))
        # Tiny Laplace prior toward N_eff/2 ~ 15 so separable calib sets don't push beta -> inf
        return loss / len(true_arr) + 1e-4 * ((beta - 15.0) / 15.0) ** 2

    res = minimize_scalar(nll, bounds=(2.0, 25.0), method="bounded")
    beta_opt = float(res.x)

    # Calibrate minimal quadrature floors (at least half-grid step: 0.005 deg, 0.25 eps, 0.01 w0w1)
    probs_list = [compute_posterior_from_refined(n_th, ref, beta_opt) for ref in refined_list]
    base_cal = CalibrationParams(beta=beta_opt, sigma_floor_theta=0.0, sigma_floor_eps=0.0, sigma_floor_w0w1=0.0)

    dts, des, sig_t0, sig_e0 = [], [], [], []
    for p, ti in zip(probs_list, true_arr):
        dec = choose_decision(bank, p, decision_rule=decision_rule, calib=base_cal)
        dts.append(abs(dec["theta"] - bank.thetas[ti]))
        des.append(abs(dec["eps"] - bank.eps[ti]))
        sig_t0.append(dec["theta_sigma"])
        sig_e0.append(dec["eps_sigma"])

    dts_a = np.asarray(dts)
    des_a = np.asarray(des)
    st0 = np.asarray(sig_t0)
    se0 = np.asarray(sig_e0)

    # Scale a single multiplier alpha on natural grid half-steps (min 0.5 -> 0.005 deg, 0.25 eps)
    best_alpha = 0.5
    for alpha in np.linspace(0.5, 2.5, 41):
        ft = 0.01 * alpha
        fe = 0.50 * alpha
        st = np.sqrt(st0 * st0 + ft * ft)
        se = np.sqrt(se0 * se0 + fe * fe)
        cov = float(np.mean((dts_a <= 2.0 * st + 1e-9) & (des_a <= 2.0 * se + 1e-9)))
        best_alpha = float(alpha)
        if cov >= target_coverage:
            break

    return CalibrationParams(
        beta=beta_opt,
        sigma_floor_theta=round(0.01 * best_alpha, 5),
        sigma_floor_eps=round(0.50 * best_alpha, 5),
        sigma_floor_w0w1=round(0.02 * best_alpha, 5),
    )


# Module-level worker state shared copy-on-write across Linux fork() workers (zero rebuild cost!)
_FORK_SOLVER: "CascadeInferenceSolver | None" = None


def _run_worker_one(item: tuple[str, dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    pid, pe = item
    assert _FORK_SOLVER is not None
    pred = _FORK_SOLVER.predict_one(
        bias=pe["bias"],
        gate=pe["gate"],
        didv=pe["didv"],
        current=pe.get("current"),
    )
    return pid, {
        "id": pid,
        "theta": pred.theta,
        "eps": pred.eps,
        "w0w1": pred.w0w1,
        "theta_sigma": pred.theta_sigma,
        "eps_sigma": pred.eps_sigma,
        "w0w1_sigma": pred.w0w1_sigma,
        "cascade": pred.cascade,
        "map_cascade": pred.map_cascade,
        "expected_near_hit": pred.expected_near_hit,
        "entropy": pred.entropy,
        "best_mse": pred.best_mse,
        "best_r2": pred.best_r2,
        "best_params": pred.best_params,
        "sym_corr": pred.self_cal.sym_corr,
        "shortlist": pred.screen.shortlist,
        "refined": pred.refined,
        "probs": pred.probs,
        "elapsed_s": pred.elapsed_s,
    }


class CascadeInferenceSolver:
    """Joint physical + instrumental-nuisance profile-likelihood inference engine."""

    def __init__(
        self,
        bank: TheoryBank | None = None,
        top_k: int = 16,
        neighbor_top_m: int = 3,
        emax_refine: float = 74.0,
        weight_mode: str = "uniform",
        lambda_I: float = 0.0,
        boundary_penalty: float = 0.02,
        fit_tau: bool = True,
        max_nm_iter: int = 75,
        decision_rule: str = "expected_near_hit",
        calib: CalibrationParams | None = None,
    ):
        self.bank = bank if bank is not None else TheoryBank()
        self.top_k = int(top_k)
        self.neighbor_top_m = int(neighbor_top_m)
        self.emax_refine = float(emax_refine)
        self.weight_mode = str(weight_mode)
        self.lambda_I = float(lambda_I)
        self.boundary_penalty = float(boundary_penalty)
        self.fit_tau = bool(fit_tau)
        self.max_nm_iter = int(max_nm_iter)
        self.decision_rule = str(decision_rule)
        self.calib = calib if calib is not None else CalibrationParams()

    def config_dict(self) -> dict[str, Any]:
        return {
            "top_k": self.top_k,
            "neighbor_top_m": self.neighbor_top_m,
            "emax_refine": self.emax_refine,
            "weight_mode": self.weight_mode,
            "lambda_I": self.lambda_I,
            "boundary_penalty": self.boundary_penalty,
            "fit_tau": self.fit_tau,
            "max_nm_iter": self.max_nm_iter,
            "decision_rule": self.decision_rule,
            "calib": self.calib,
        }

    def predict_one(
        self,
        bias: np.ndarray,
        gate: np.ndarray,
        didv: np.ndarray,
        current: np.ndarray | None = None,
    ) -> PredictionResult:
        t0 = time.perf_counter()
        cal = self_calibrate(bias, gate, didv)
        scr = screen_all_theories(
            bank=self.bank,
            bias=bias,
            gate=gate,
            didv=didv,
            cal=cal,
            top_k=self.top_k,
            neighbor_top_m=self.neighbor_top_m,
        )
        refined = refine_shortlist(
            bank=self.bank,
            bias=bias,
            gate=gate,
            didv=didv,
            current=current,
            cal=cal,
            shortlist=scr.shortlist,
            coarse_warps=scr.coarse_warps,
            global_best_warp=scr.global_best_warp,
            emax=self.emax_refine,
            weight_mode=self.weight_mode,
            lambda_I=self.lambda_I,
            boundary_penalty=self.boundary_penalty,
            fit_tau=self.fit_tau,
            max_nm_iter=self.max_nm_iter,
        )
        probs = compute_posterior_from_refined(self.bank.n_theories, refined, self.calib.beta)
        dec = choose_decision(self.bank, probs, decision_rule=self.decision_rule, calib=self.calib)
        elapsed = time.perf_counter() - t0
        best = refined[0]
        return PredictionResult(
            theta=dec["theta"],
            eps=dec["eps"],
            w0w1=dec["w0w1"],
            theta_sigma=dec["theta_sigma"],
            eps_sigma=dec["eps_sigma"],
            w0w1_sigma=dec["w0w1_sigma"],
            cascade=dec["cascade"],
            map_cascade=self.bank.names[dec["map_idx"]],
            probs=probs,
            expected_near_hit=dec["expected_near_hit"],
            entropy=dec["entropy"],
            best_mse=best.mse,
            best_r2=best.r2_didv,
            best_params=best.params,
            self_cal=cal,
            screen=scr,
            refined=refined,
            elapsed_s=elapsed,
        )

    def predict_dataset(
        self,
        samples: dict[str, dict[str, Any]],
        n_workers: int = 4,
    ) -> dict[str, dict[str, Any]]:
        """Run solver over a dict of {pid: pe_dict} using at most `n_workers` <= 4 processes."""
        n_workers = max(1, min(int(n_workers), 4))
        items = list(samples.items())
        if n_workers == 1 or len(items) <= 2:
            out = {}
            for pid, pe in items:
                pred = self.predict_one(pe["bias"], pe["gate"], pe["didv"], pe.get("current"))
                out[pid] = {
                    "id": pid,
                    "theta": pred.theta,
                    "eps": pred.eps,
                    "w0w1": pred.w0w1,
                    "theta_sigma": pred.theta_sigma,
                    "eps_sigma": pred.eps_sigma,
                    "w0w1_sigma": pred.w0w1_sigma,
                    "cascade": pred.cascade,
                    "map_cascade": pred.map_cascade,
                    "expected_near_hit": pred.expected_near_hit,
                    "entropy": pred.entropy,
                    "best_mse": pred.best_mse,
                    "best_r2": pred.best_r2,
                    "best_params": pred.best_params,
                    "sym_corr": pred.self_cal.sym_corr,
                    "shortlist": pred.screen.shortlist,
                    "refined": pred.refined,
                    "probs": pred.probs,
                    "elapsed_s": pred.elapsed_s,
                }
            return out

        global _FORK_SOLVER
        _FORK_SOLVER = self
        ctx = mp.get_context("fork")
        out = {}
        with ctx.Pool(processes=n_workers) as pool:
            for pid, res in pool.imap_unordered(_run_worker_one, items, chunksize=2):
                out[pid] = res
        _FORK_SOLVER = None
        return out
