"""Direction C: Posterior calibration, Bayes-optimal near-hit decision rule, and uncertainty diagnostics.

Pure NumPy/SciPy implementation (zero external ML dependencies).
All calibration parameters (temperature, adaptive-temperature slope, ensemble weights, sigma scale)
must be fit strictly on an independent fresh-seed calibration set — never on the 60 dev labels.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax."""
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable log-softmax."""
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z, axis=axis, keepdims=True)
    return z - np.log(np.sum(np.exp(z), axis=axis, keepdims=True))


def build_near_hit_matrix(
    theory_rows: Sequence[Dict],
    theta_tol: float = 0.021,
    eps_tol: float = 1.0001,
    w_tol: float = 1e-6,
) -> np.ndarray:
    """Build the (C, C) near-hit utility matrix H[q, i] = I(q is a near-hit for truth i).

    Matches `cascade_hunters.score.score` exact tolerances:
      |theta_i - theta_q| <= 0.021, |eps_i - eps_q| <= 1.0001, |w_i - w_q| < 1e-6.
    """
    theta = np.array([float(r["theta"]) for r in theory_rows], dtype=np.float64)
    eps = np.array([float(r["eps"]) for r in theory_rows], dtype=np.float64)
    w = np.array([float(r["w0w1"]) for r in theory_rows], dtype=np.float64)
    dt = np.abs(theta[:, None] - theta[None, :]) <= theta_tol
    de = np.abs(eps[:, None] - eps[None, :]) <= eps_tol
    dw = np.abs(w[:, None] - w[None, :]) < w_tol
    return (dt & de & dw).astype(np.float64)


@dataclass
class TemperatureCalibrator:
    """Scalar temperature scaling p_i = softmax(logits / T)."""

    temperature: float = 1.0
    nll_before: float = np.nan
    nll_after: float = np.nan

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        return softmax(np.asarray(logits, dtype=np.float64) / self.temperature, axis=-1)

    def log_proba(self, logits: np.ndarray) -> np.ndarray:
        return log_softmax(np.asarray(logits, dtype=np.float64) / self.temperature, axis=-1)


def fit_temperature_scaling(
    logits: np.ndarray,
    y_true: np.ndarray,
    t_bounds: Tuple[float, float] = (0.05, 50.0),
) -> TemperatureCalibrator:
    """Fit scalar temperature T > 0 minimizing NLL on calibration data."""
    Z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    n = len(y)
    idx = np.arange(n)

    def nll_of_logt(log_t: np.ndarray) -> float:
        T = float(np.exp(log_t[0]))
        lp = log_softmax(Z / T, axis=-1)
        return float(-np.mean(lp[idx, y]))

    nll0 = nll_of_logt(np.array([0.0]))
    res = minimize(
        nll_of_logt,
        x0=np.array([0.0]),
        method="L-BFGS-B",
        bounds=[(np.log(t_bounds[0]), np.log(t_bounds[1]))],
    )
    T_opt = float(np.exp(res.x[0]))
    return TemperatureCalibrator(
        temperature=T_opt,
        nll_before=nll0,
        nll_after=float(res.fun),
    )


@dataclass
class AdaptiveTemperatureCalibrator:
    """Quality-aware temperature scaling T(x) = exp(a + b * q_std(x)).

    q(x) is a label-free observable quality metric (e.g. PH-antisymmetry residual).
    """

    log_t0: float = 0.0
    slope: float = 0.0
    q_mean: float = 0.0
    q_std: float = 1.0
    nll_before: float = np.nan
    nll_after: float = np.nan

    def temperatures(self, quality: np.ndarray) -> np.ndarray:
        q = (np.asarray(quality, dtype=np.float64) - self.q_mean) / (self.q_std + 1e-12)
        q = np.clip(q, -4.0, 4.0)
        return np.exp(np.clip(self.log_t0 + self.slope * q, np.log(0.05), np.log(50.0)))

    def predict_proba(self, logits: np.ndarray, quality: np.ndarray) -> np.ndarray:
        Z = np.asarray(logits, dtype=np.float64)
        T = self.temperatures(quality)[:, None]
        return softmax(Z / T, axis=-1)


def fit_adaptive_temperature(
    logits: np.ndarray,
    quality: np.ndarray,
    y_true: np.ndarray,
    l2_slope: float = 1e-3,
) -> AdaptiveTemperatureCalibrator:
    """Fit quality-adaptive temperature T(x) = exp(a + b * q_std(x)) on calibration data."""
    Z = np.asarray(logits, dtype=np.float64)
    q_raw = np.asarray(quality, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    q_mean = float(np.mean(q_raw))
    q_std = float(np.std(q_raw) + 1e-12)
    q = np.clip((q_raw - q_mean) / q_std, -4.0, 4.0)
    idx = np.arange(len(y))

    def obj(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        T = np.exp(np.clip(a + b * q, np.log(0.05), np.log(50.0)))[:, None]
        lp = log_softmax(Z / T, axis=-1)
        return float(-np.mean(lp[idx, y]) + l2_slope * b * b)

    nll0 = float(-np.mean(log_softmax(Z, axis=-1)[idx, y]))
    t_init = fit_temperature_scaling(Z, y)
    res = minimize(
        obj,
        x0=np.array([np.log(t_init.temperature), 0.0]),
        method="L-BFGS-B",
        bounds=[(np.log(0.05), np.log(50.0)), (-2.0, 2.0)],
    )
    a_opt, b_opt = float(res.x[0]), float(res.x[1])
    T_opt = np.exp(np.clip(a_opt + b_opt * q, np.log(0.05), np.log(50.0)))[:, None]
    nll_after = float(-np.mean(log_softmax(Z / T_opt, axis=-1)[idx, y]))
    return AdaptiveTemperatureCalibrator(
        log_t0=a_opt,
        slope=b_opt,
        q_mean=q_mean,
        q_std=q_std,
        nll_before=nll0,
        nll_after=nll_after,
    )


def fit_ensemble_weights(
    log_probas_list: Sequence[np.ndarray],
    y_true: np.ndarray,
    l2_reg: float = 1e-3,
) -> Tuple[np.ndarray, float]:
    """Fit non-negative log-pool weights w_m >= 0 combining M calibrated models' log-probabilities.

    Combined logits: Z_ens = sum_m w_m * log_p_m (effectively weighting & re-tempering jointly).
    Returns (weights, calib_nll).
    """
    M = len(log_probas_list)
    L = [np.asarray(lp, dtype=np.float64) for lp in log_probas_list]
    y = np.asarray(y_true, dtype=np.int64)
    idx = np.arange(len(y))

    def obj(w: np.ndarray) -> float:
        Z = np.zeros_like(L[0])
        for wm, lm in zip(w, L):
            Z += wm * lm
        lp = log_softmax(Z, axis=-1)
        return float(-np.mean(lp[idx, y]) + l2_reg * np.sum((w - 1.0 / M) ** 2))

    res = minimize(
        obj,
        x0=np.full(M, 1.0 / M, dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(0.0, 5.0)] * M,
    )
    w_opt = np.asarray(res.x, dtype=np.float64)
    Z = np.zeros_like(L[0])
    for wm, lm in zip(w_opt, L):
        Z += wm * lm
    nll = float(-np.mean(log_softmax(Z, axis=-1)[idx, y]))
    return w_opt, nll


def _posterior_diagnostics(
    probs: np.ndarray,
    chosen_idx: np.ndarray,
    theory_rows: Sequence[Dict],
    H: np.ndarray,
    sigma_scale: float = 1.0,
    min_theta_sigma: float = 0.002,
    min_eps_sigma: float = 0.05,
    min_w_sigma: float = 0.005,
) -> List[Dict]:
    """Compute point estimates, calibrated posterior RMS uncertainties, entropy, and utility."""
    P = np.asarray(probs, dtype=np.float64)
    if P.ndim == 1:
        P = P[None, :]
    theta = np.array([float(r["theta"]) for r in theory_rows], dtype=np.float64)
    eps = np.array([float(r["eps"]) for r in theory_rows], dtype=np.float64)
    w = np.array([float(r["w0w1"]) for r in theory_rows], dtype=np.float64)
    names = [str(r["name"]) for r in theory_rows]

    U = P @ H.T  # (N, C): U[n, q] = expected near-hit utility of choosing q
    eps_log = 1e-15
    ent = -np.sum(P * np.log(np.clip(P, eps_log, 1.0)), axis=-1)
    n_eff = np.exp(ent)

    out: List[Dict] = []
    for n in range(len(P)):
        q = int(chosen_idx[n])
        pn = P[n]
        tq, eq, wq = theta[q], eps[q], w[q]
        # Posterior RMS around chosen action q (reflects actual error distribution wrt decision)
        var_t = float(np.sum(pn * (theta - tq) ** 2))
        var_e = float(np.sum(pn * (eps - eq) ** 2))
        var_w = float(np.sum(pn * (w - wq) ** 2))
        st = max(sigma_scale * np.sqrt(var_t), min_theta_sigma)
        se = max(sigma_scale * np.sqrt(var_e), min_eps_sigma)
        sw = max(sigma_scale * np.sqrt(var_w), min_w_sigma)

        # Posterior mean (useful for scientific diagnostics & continuous comparison)
        mean_t = float(np.sum(pn * theta))
        mean_e = float(np.sum(pn * eps))
        mean_w = float(np.sum(pn * w))

        top3 = np.argsort(pn)[::-1][:3]
        out.append(
            dict(
                cascade=names[q],
                class_idx=q,
                theta=float(tq),
                eps=float(eq),
                w0w1=float(wq),
                theta_sigma=float(st),
                eps_sigma=float(se),
                w0w1_sigma=float(sw),
                posterior_mean_theta=mean_t,
                posterior_mean_eps=mean_e,
                posterior_mean_w0w1=mean_w,
                p_exact=float(pn[q]),
                u_near=float(U[n, q]),
                entropy=float(ent[n]),
                n_eff=float(n_eff[n]),
                degenerate=bool(n_eff[n] >= 2.5 or U[n, q] < 0.85),
                top3=[(names[k], float(pn[k])) for k in top3],
            )
        )
    return out


def decide_map(
    probs: np.ndarray,
    theory_rows: Sequence[Dict],
    H: Optional[np.ndarray] = None,
    sigma_scale: float = 1.0,
    min_theta_sigma: float = 0.002,
    min_eps_sigma: float = 0.05,
) -> List[Dict]:
    """MAP decision rule: argmax_q p_q (Bayes-optimal for exact-hit)."""
    P = np.asarray(probs, dtype=np.float64)
    if P.ndim == 1:
        P = P[None, :]
    if H is None:
        H = build_near_hit_matrix(theory_rows)
    chosen = np.argmax(P, axis=-1)
    return _posterior_diagnostics(
        P, chosen, theory_rows, H, sigma_scale=sigma_scale,
        min_theta_sigma=min_theta_sigma, min_eps_sigma=min_eps_sigma,
    )


def build_lattice_126(
    theory_rows: Sequence[Dict],
    theta_tol: float = 0.021,
    eps_tol: float = 1.0001,
    w_tol: float = 1e-6,
) -> Tuple[List[Dict], np.ndarray, np.ndarray]:
    """Build the full 126-point Cartesian action lattice (6 theta x 7 eps x 3 w0/w1).

    Crucial for Direction C Bayes Decision Theory: because w0/w1 in {0.7, 0.9} only populate
    EVEN eps in {4, 6, 8, 10} in the 86-cascade table, odd eps_q in {5, 7, 9} act as valid
    near-hit bridges that simultaneously cover BOTH eps-1 and eps+1 when posterior mass splits
    across adjacent even eps values.
    Returns (action_rows_126, H_126x86, exact_map_126_to_86_or_neg1).
    """
    thetas = sorted({round(float(r["theta"]), 4) for r in theory_rows})
    eps_min = int(round(min(float(r["eps"]) for r in theory_rows)))
    eps_max = int(round(max(float(r["eps"]) for r in theory_rows)))
    epss = [float(e) for e in range(eps_min, eps_max + 1)]
    ws = sorted({round(float(r["w0w1"]), 4) for r in theory_rows})

    lookup = {
        (round(float(r["theta"]), 4), int(round(float(r["eps"]))), round(float(r["w0w1"]), 4)): i
        for i, r in enumerate(theory_rows)
    }
    actions: List[Dict] = []
    exact_idx: List[int] = []
    for w in ws:
        for t in thetas:
            for e in epss:
                k = (t, int(round(e)), w)
                ci = lookup.get(k, -1)
                cname = str(theory_rows[ci]["name"]) if ci >= 0 else f"bridge_th{t:.2f}_w{w:.1f}_eps{int(round(e))}"
                actions.append(dict(name=cname, theta=t, eps=e, w0w1=w, on_grid86=(ci >= 0)))
                exact_idx.append(ci)

    th_a = np.array([a["theta"] for a in actions], dtype=np.float64)
    ep_a = np.array([a["eps"] for a in actions], dtype=np.float64)
    w_a = np.array([a["w0w1"] for a in actions], dtype=np.float64)

    th_i = np.array([float(r["theta"]) for r in theory_rows], dtype=np.float64)
    ep_i = np.array([float(r["eps"]) for r in theory_rows], dtype=np.float64)
    w_i = np.array([float(r["w0w1"]) for r in theory_rows], dtype=np.float64)

    H126 = (
        (np.abs(th_a[:, None] - th_i[None, :]) <= theta_tol)
        & (np.abs(ep_a[:, None] - ep_i[None, :]) <= eps_tol)
        & (np.abs(w_a[:, None] - w_i[None, :]) < w_tol)
    ).astype(np.float64)
    return actions, H126, np.array(exact_idx, dtype=np.int64)


def decide_bayes_126(
    probs: np.ndarray,
    theory_rows: Sequence[Dict],
    exact_tiebreak: float = 0.05,
    sigma_scale: float = 1.0,
    min_theta_sigma: float = 0.002,
    min_eps_sigma: float = 0.05,
    min_w_sigma: float = 0.005,
) -> List[Dict]:
    """Bayes-optimal decision over the 126-node Cartesian lattice (including odd-eps bridges).

    Maximizes compound utility U_lambda(q) = sum_i p_i H126(q, i) + exact_tiebreak * p_exact(q).
    - exact_tiebreak = 1e-3: pure expected near-hit maximizer (uses odd-eps bridges whenever any
      secondary even-eps neighbor carries mass).
    - exact_tiebreak = 0.05..0.15: Pareto-optimal hybrid (preserves exact hits on confident spectra,
      activates odd-eps bridges ONLY when secondary even-eps mass exceeds ~exact_tiebreak!).
    """
    P = np.asarray(probs, dtype=np.float64)
    if P.ndim == 1:
        P = P[None, :]
    actions, H126, exact_idx = build_lattice_126(theory_rows)
    U_near = P @ H126.T  # (N, 126)
    P_exact = np.zeros_like(U_near)
    on_mask = exact_idx >= 0
    P_exact[:, on_mask] = P[:, exact_idx[on_mask]]
    U_tot = U_near + exact_tiebreak * P_exact
    chosen = np.argmax(U_tot, axis=-1)

    theta = np.array([float(r["theta"]) for r in theory_rows], dtype=np.float64)
    eps = np.array([float(r["eps"]) for r in theory_rows], dtype=np.float64)
    w = np.array([float(r["w0w1"]) for r in theory_rows], dtype=np.float64)
    names = [str(r["name"]) for r in theory_rows]
    ent = -np.sum(P * np.log(np.clip(P, 1e-15, 1.0)), axis=-1)
    n_eff = np.exp(ent)

    out: List[Dict] = []
    for n in range(len(P)):
        q = int(chosen[n])
        act = actions[q]
        pn = P[n]
        tq, eq, wq = act["theta"], act["eps"], act["w0w1"]
        st = max(sigma_scale * np.sqrt(float(np.sum(pn * (theta - tq) ** 2))), min_theta_sigma)
        se = max(sigma_scale * np.sqrt(float(np.sum(pn * (eps - eq) ** 2))), min_eps_sigma)
        sw = max(sigma_scale * np.sqrt(float(np.sum(pn * (w - wq) ** 2))), min_w_sigma)
        top3 = np.argsort(pn)[::-1][:3]
        out.append(
            dict(
                cascade=act["name"],
                class_idx=int(exact_idx[q]),
                on_grid86=bool(act["on_grid86"]),
                theta=float(tq),
                eps=float(eq),
                w0w1=float(wq),
                theta_sigma=float(st),
                eps_sigma=float(se),
                w0w1_sigma=float(sw),
                posterior_mean_theta=float(np.sum(pn * theta)),
                posterior_mean_eps=float(np.sum(pn * eps)),
                posterior_mean_w0w1=float(np.sum(pn * w)),
                p_exact=float(P_exact[n, q]),
                u_near=float(U_near[n, q]),
                entropy=float(ent[n]),
                n_eff=float(n_eff[n]),
                degenerate=bool(n_eff[n] >= 2.5 or U_near[n, q] < 0.85),
                top3=[(names[k], float(pn[k])) for k in top3],
            )
        )
    return out


def decide_bayes_near_hit(
    probs: np.ndarray,
    theory_rows: Sequence[Dict],
    H: Optional[np.ndarray] = None,
    exact_tiebreak: float = 1e-3,
    sigma_scale: float = 1.0,
    min_theta_sigma: float = 0.002,
    min_eps_sigma: float = 0.05,
) -> List[Dict]:
    """Bayes-optimal decision rule for expected near-hit utility with exact-hit tie-break:

        q* = argmax_q [ sum_i p_i * H(q, i) + exact_tiebreak * p_q ].

    Because the discrete grid spacing (dtheta=0.02, deps=1) equals the near-hit half-width,
    every off-grid tolerance box is a subset of an on-grid box, so the global optimum over
    R^2 x {0.7, 0.8, 0.9} always lies on the discrete lattice.
    """
    P = np.asarray(probs, dtype=np.float64)
    if P.ndim == 1:
        P = P[None, :]
    if H is None:
        H = build_near_hit_matrix(theory_rows)
    U = P @ H.T + exact_tiebreak * P
    chosen = np.argmax(U, axis=-1)
    return _posterior_diagnostics(
        P, chosen, theory_rows, H, sigma_scale=sigma_scale,
        min_theta_sigma=min_theta_sigma, min_eps_sigma=min_eps_sigma,
    )


def calibrate_sigma_scale(
    probs: np.ndarray,
    y_true: np.ndarray,
    theory_rows: Sequence[Dict],
    rule: str = "bayes",
    target_coverage: float = 0.92,
    min_theta_sigma: float = 0.002,
    min_eps_sigma: float = 0.05,
) -> float:
    """Calibrate a single positive multiplier c_sigma on fresh calibration data so joint 2-sigma
    coverage matches `target_coverage` (default 0.92, ~ 0.954^2 for 2D Gaussian joint 2-sigma),
    without trivially inflating sigmas on sharp exact-hit predictions.
    """
    H = build_near_hit_matrix(theory_rows)
    P = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    theta = np.array([float(r["theta"]) for r in theory_rows], dtype=np.float64)
    eps = np.array([float(r["eps"]) for r in theory_rows], dtype=np.float64)

    if rule == "map":
        chosen = np.argmax(P, axis=-1)
    else:
        chosen = np.argmax(P @ H.T + 1e-3 * P, axis=-1)

    dt = np.abs(theta[chosen] - theta[y])
    de = np.abs(eps[chosen] - eps[y])
    raw_st = np.sqrt(np.sum(P * (theta[None, :] - theta[chosen, None]) ** 2, axis=-1))
    raw_se = np.sqrt(np.sum(P * (eps[None, :] - eps[chosen, None]) ** 2, axis=-1))

    # Binary search over c in [0.5, 4.0]
    lo, hi = 0.5, 4.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        st = np.maximum(mid * raw_st, min_theta_sigma)
        se = np.maximum(mid * raw_se, min_eps_sigma)
        cov = float(np.mean((dt <= 2.0 * st + 1e-9) & (de <= 2.0 * se + 1e-9)))
        if cov < target_coverage:
            lo = mid
        else:
            hi = mid
    return float(hi)


def calibration_metrics(
    probs: np.ndarray,
    y_true: np.ndarray,
    theory_rows: Sequence[Dict],
    decisions: Optional[Sequence[Dict]] = None,
    n_bins: int = 10,
) -> Dict[str, float]:
    """Compute comprehensive probabilistic calibration, sharpness, and decision-quality metrics."""
    P = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    n = len(y)
    idx = np.arange(n)
    H = build_near_hit_matrix(theory_rows)
    theta = np.array([float(r["theta"]) for r in theory_rows], dtype=np.float64)
    eps = np.array([float(r["eps"]) for r in theory_rows], dtype=np.float64)

    p_true = np.clip(P[idx, y], 1e-15, 1.0)
    nll = float(-np.mean(np.log(p_true)))

    # Multiclass Brier score
    onehot = np.zeros_like(P)
    onehot[idx, y] = 1.0
    brier = float(np.mean(np.sum((P - onehot) ** 2, axis=-1)))

    # Top-1 ECE
    conf = np.max(P, axis=-1)
    pred_top1 = np.argmax(P, axis=-1)
    acc_top1 = (pred_top1 == y).astype(np.float64)
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(acc_top1[mask])) - float(np.mean(conf[mask])))

    # Near-hit calibration ECE (using U_near of chosen decision vs actual near-hit)
    if decisions is None:
        decisions = decide_bayes_near_hit(P, theory_rows, H=H)
    w = np.array([float(r["w0w1"]) for r in theory_rows], dtype=np.float64)
    pred_t = np.array([float(d["theta"]) for d in decisions], dtype=np.float64)
    pred_e = np.array([float(d["eps"]) for d in decisions], dtype=np.float64)
    pred_w = np.array([float(d["w0w1"]) for d in decisions], dtype=np.float64)
    dt = np.abs(pred_t - theta[y])
    de = np.abs(pred_e - eps[y])
    dw = np.abs(pred_w - w[y])
    exact = ((dt < 1e-6) & (de < 1e-6) & (dw < 1e-6)).astype(np.float64)
    near = ((dt <= 0.021) & (de <= 1.0001) & (dw < 1e-6)).astype(np.float64)
    u_conf = np.array([d["u_near"] for d in decisions], dtype=np.float64)
    near_ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (u_conf >= lo) & (u_conf <= hi if b == n_bins - 1 else u_conf < hi)
        if np.any(mask):
            near_ece += (np.sum(mask) / n) * abs(float(np.mean(near[mask])) - float(np.mean(u_conf[mask])))

    st = np.array([d["theta_sigma"] for d in decisions], dtype=np.float64)
    se = np.array([d["eps_sigma"] for d in decisions], dtype=np.float64)
    cover2s = float(np.mean((dt <= 2.0 * st + 1e-9) & (de <= 2.0 * se + 1e-9)))
    ent = np.array([d["entropy"] for d in decisions], dtype=np.float64)

    # Error-detection AUROC using entropy (higher entropy should predict non-exact / non-near)
    def _auroc(scores: np.ndarray, labels: np.ndarray) -> float:
        pos = scores[labels == 1]
        neg = scores[labels == 0]
        if len(pos) == 0 or len(neg) == 0:
            return float("nan")
        # Mann-Whitney U
        diff = pos[:, None] - neg[None, :]
        return float(np.mean((diff > 0) + 0.5 * (diff == 0)))

    return dict(
        n=float(n),
        exact=float(np.mean(exact)),
        near=float(np.mean(near)),
        mean_dtheta=float(np.mean(dt)),
        mean_deps=float(np.mean(de)),
        nll=nll,
        brier=brier,
        ece_top1=float(ece),
        ece_near=float(near_ece),
        cover2s=cover2s,
        mean_theta_sigma=float(np.mean(st)),
        mean_eps_sigma=float(np.mean(se)),
        mean_entropy=float(np.mean(ent)),
        entropy_auroc_exact_err=_auroc(ent, (1.0 - exact).astype(int)),
        entropy_auroc_near_err=_auroc(ent, (1.0 - near).astype(int)),
    )
