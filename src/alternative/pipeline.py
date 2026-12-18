"""End-to-end Direction B & C Amortized SBI Pipeline: training, calibration, ablations & inference.

Strictly adheres to scientific integrity:
  - Training uses ONLY fresh-seed synthetic simulations from `cascade_hunters.forward.make_pseudo`.
  - Calibration (temperature, adaptive temperature, ensemble log-pool weights, sigma multiplier)
    uses ONLY an independent fresh-seed calibration corpus (never the 60 dev labels!).
  - Zero forward-warping template search at inference time (~5-8 ms/spectrum total!).
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .canonicalize import CanonicalResult, canonicalize_spectrum
from .decision import (
    AdaptiveTemperatureCalibrator,
    TemperatureCalibrator,
    build_near_hit_matrix,
    calibrate_sigma_scale,
    calibration_metrics,
    decide_bayes_126,
    decide_bayes_near_hit,
    decide_map,
    fit_adaptive_temperature,
    fit_ensemble_weights,
    fit_temperature_scaling,
    log_softmax,
    softmax,
)
from .features import extract_all_views
from .sbi_models import AmortizedResidualMLP, LowRankSubspaceSBI, MultiScaleRFFLogReg


def _concat_views(data: Dict[str, np.ndarray], keys: Sequence[str]) -> np.ndarray:
    return np.concatenate([data[k] for k in keys], axis=-1).astype(np.float32)


def _concat_single(views: Dict[str, np.ndarray], keys: Sequence[str]) -> np.ndarray:
    return np.concatenate([views[k] for k in keys], axis=-1)[None, :].astype(np.float32)


class AlternativeSBISolver:
    """Amortized Simulation-Based Inference + Bayes-Optimal Decision Solver (Directions B & C)."""

    def __init__(self, theory_rows: Sequence[Dict]):
        self.theory_rows: List[Dict] = [dict(r) for r in theory_rows]
        self.n_classes: int = len(self.theory_rows)
        self.H: np.ndarray = build_near_hit_matrix(self.theory_rows)

        # Component models & their feature-view recipes
        self.models: Dict[str, object] = {}
        self.view_keys: Dict[str, Tuple[str, ...]] = {}
        self.temp_cals: Dict[str, TemperatureCalibrator] = {}
        self.adapt_cals: Dict[str, AdaptiveTemperatureCalibrator] = {}
        self.sigma_scales: Dict[str, float] = {}

        # Calibrated Bayesian log-pool ensemble over selected complementary models
        self.ensemble_members: List[str] = []
        self.ensemble_weights: Optional[np.ndarray] = None
        self.ensemble_use_adaptive: bool = False
        self.ensemble_adapt_cal: Optional[AdaptiveTemperatureCalibrator] = None
        self.ensemble_sigma_scale: float = 1.0

        # Active prediction mode ("ensemble" or any single model key) and rule ("bayes" or "map")
        self.active_model: str = "ensemble"
        self.decision_rule: str = "bayes"
        self.exact_tiebreak: float = 1e-3

        self.train_summary: Dict = {}

    def fit_and_calibrate(
        self,
        train_data: Dict[str, np.ndarray],
        calib_data: Dict[str, np.ndarray],
        verbose: bool = True,
    ) -> Dict[str, Dict[str, float]]:
        """Train all ablated SBI architectures on `train_data` and calibrate strictly on `calib_data`."""
        y_tr = train_data["y"]
        y_cal = calib_data["y"]
        q_cal = calib_data["quality"][:, 0]  # sym_resid: label-free quality/noise scalar
        C = self.n_classes

        # Define genuinely distinct architectures & view ablations
        specs = [
            (
                "strict_inv_rff",
                ("strict_inv",),
                MultiScaleRFFLogReg(n_rff=1536, gammas=(0.25, 0.75, 2.0), l2_reg=2e-4, n_epochs=55, seed=101),
                False,
            ),
            (
                "physics_inv_mlp",
                ("physics_span",),
                AmortizedResidualMLP(
                    n_pca=None, hidden_dim=320, n_blocks=2, dropout=0.15,
                    input_noise=0.05, label_smoothing=0.02, aux_weight=0.25,
                    lr=2e-3, weight_decay=1e-3, n_epochs=50, batch_size=256, seed=102,
                ),
                True,
            ),
            (
                "subspace_sbi_span",
                ("tensor_span", "physics_span"),
                LowRankSubspaceSBI(n_pca=220, pool_reg=0.04, subspace_rank=10, shrink_to_pooled=0.45, student_df=25.0),
                False,
            ),
            (
                "subspace_sbi_nom",
                ("tensor_nom", "physics_nom"),
                LowRankSubspaceSBI(n_pca=220, pool_reg=0.04, subspace_rank=10, shrink_to_pooled=0.45, student_df=25.0),
                False,
            ),
            (
                "subspace_sbi_core",
                ("tensor_core", "physics_core"),
                LowRankSubspaceSBI(n_pca=200, pool_reg=0.04, subspace_rank=10, shrink_to_pooled=0.45, student_df=25.0),
                False,
            ),
            (
                "neural_sbi_span",
                ("tensor_span", "physics_span"),
                AmortizedResidualMLP(
                    n_pca=256, hidden_dim=384, n_blocks=2, dropout=0.15,
                    input_noise=0.05, label_smoothing=0.02, aux_weight=0.25,
                    lr=2e-3, weight_decay=1e-3, n_epochs=55, batch_size=256, seed=203,
                ),
                True,
            ),
            (
                "neural_sbi_nom",
                ("tensor_nom", "physics_nom"),
                AmortizedResidualMLP(
                    n_pca=256, hidden_dim=384, n_blocks=2, dropout=0.15,
                    input_noise=0.05, label_smoothing=0.02, aux_weight=0.25,
                    lr=2e-3, weight_decay=1e-3, n_epochs=55, batch_size=256, seed=204,
                ),
                True,
            ),
            (
                "neural_sbi_core",
                ("tensor_core", "physics_core"),
                AmortizedResidualMLP(
                    n_pca=220, hidden_dim=384, n_blocks=2, dropout=0.15,
                    input_noise=0.05, label_smoothing=0.02, aux_weight=0.25,
                    lr=2e-3, weight_decay=1e-3, n_epochs=55, batch_size=256, seed=205,
                ),
                True,
            ),
        ]

        calib_reports: Dict[str, Dict[str, float]] = {}
        calib_logp: Dict[str, np.ndarray] = {}

        for name, keys, model, takes_rows in specs:
            t0 = time.perf_counter()
            X_tr = _concat_views(train_data, keys)
            X_cal = _concat_views(calib_data, keys)
            if takes_rows:
                model.fit(X_tr, y_tr, theory_rows=self.theory_rows, n_classes=C)
            else:
                model.fit(X_tr, y_tr, n_classes=C)
            dt = time.perf_counter() - t0

            logits_cal = model.predict_logits(X_cal)
            tcal = fit_temperature_scaling(logits_cal, y_cal)
            acal = fit_adaptive_temperature(logits_cal, q_cal, y_cal)
            probs_t = tcal.predict_proba(logits_cal)
            s_scale = calibrate_sigma_scale(probs_t, y_cal, self.theory_rows, rule="bayes", target_coverage=0.92)

            decs_map = decide_map(probs_t, self.theory_rows, H=self.H, sigma_scale=s_scale)
            decs_bayes = decide_bayes_near_hit(probs_t, self.theory_rows, H=self.H, sigma_scale=s_scale)
            m_map = calibration_metrics(probs_t, y_cal, self.theory_rows, decisions=decs_map)
            m_bayes = calibration_metrics(probs_t, y_cal, self.theory_rows, decisions=decs_bayes)

            self.models[name] = model
            self.view_keys[name] = keys
            self.temp_cals[name] = tcal
            self.adapt_cals[name] = acal
            self.sigma_scales[name] = s_scale
            calib_logp[name] = tcal.log_proba(logits_cal)

            calib_reports[name] = dict(
                train_sec=round(dt, 2),
                temp=round(tcal.temperature, 4),
                nll_raw=round(tcal.nll_before, 4),
                nll_temp=round(tcal.nll_after, 4),
                nll_adapt=round(acal.nll_after, 4),
                sigma_scale=round(s_scale, 3),
                map_exact=round(m_map["exact"], 4),
                map_near=round(m_map["near"], 4),
                bayes_exact=round(m_bayes["exact"], 4),
                bayes_near=round(m_bayes["near"], 4),
                ece_top1=round(m_bayes["ece_top1"], 4),
                cover2s=round(m_bayes["cover2s"], 4),
            )
            if verbose:
                r = calib_reports[name]
                print(
                    f"[alt] {name:18s} ({dt:5.1f}s) | T={r['temp']:.3f} NLL={r['nll_temp']:.3f} "
                    f"| MAP {r['map_exact']:.3f}/{r['map_near']:.3f} "
                    f"| Bayes {r['bayes_exact']:.3f}/{r['bayes_near']:.3f} | cov2s={r['cover2s']:.3f}"
                )

        # Fit calibrated Bayesian log-pool over complementary paradigms:
        # Generative Subspace SBI (span + nom + core) + Discriminative Residual MLP (span + nom + core) + Physics-Invariant
        self.ensemble_members = [
            "subspace_sbi_span",
            "subspace_sbi_nom",
            "subspace_sbi_core",
            "neural_sbi_span",
            "neural_sbi_nom",
            "neural_sbi_core",
            "physics_inv_mlp",
            "strict_inv_rff",
        ]
        lp_list = [calib_logp[m] for m in self.ensemble_members]
        w_ens, nll_ens = fit_ensemble_weights(lp_list, y_cal, l2_reg=2e-3)
        self.ensemble_weights = w_ens

        Z_ens = np.zeros_like(lp_list[0])
        for wm, lm in zip(w_ens, lp_list):
            Z_ens += wm * lm
        acal_ens = fit_adaptive_temperature(Z_ens, q_cal, y_cal)
        self.ensemble_adapt_cal = acal_ens
        # Enable quality-adaptive temperature ONLY if it strictly improves calibration NLL meaningfully
        self.ensemble_use_adaptive = bool(acal_ens.nll_after < nll_ens - 0.005)
        probs_ens = (
            acal_ens.predict_proba(Z_ens, q_cal) if self.ensemble_use_adaptive else softmax(Z_ens, axis=-1)
        )
        self.ensemble_sigma_scale = calibrate_sigma_scale(
            probs_ens, y_cal, self.theory_rows, rule="bayes", target_coverage=0.92
        )
        decs_ens_map = decide_map(probs_ens, self.theory_rows, H=self.H, sigma_scale=self.ensemble_sigma_scale)
        decs_ens_bayes = decide_bayes_near_hit(
            probs_ens, self.theory_rows, H=self.H, sigma_scale=self.ensemble_sigma_scale
        )
        m_emap = calibration_metrics(probs_ens, y_cal, self.theory_rows, decisions=decs_ens_map)
        m_ebayes = calibration_metrics(probs_ens, y_cal, self.theory_rows, decisions=decs_ens_bayes)

        calib_reports["ensemble"] = dict(
            weights={m: round(float(w), 4) for m, w in zip(self.ensemble_members, w_ens)},
            use_adaptive_temp=self.ensemble_use_adaptive,
            nll_const=round(nll_ens, 4),
            nll_adapt=round(acal_ens.nll_after, 4),
            sigma_scale=round(self.ensemble_sigma_scale, 3),
            map_exact=round(m_emap["exact"], 4),
            map_near=round(m_emap["near"], 4),
            bayes_exact=round(m_ebayes["exact"], 4),
            bayes_near=round(m_ebayes["near"], 4),
            ece_top1=round(m_ebayes["ece_top1"], 4),
            cover2s=round(m_ebayes["cover2s"], 4),
        )
        if verbose:
            r = calib_reports["ensemble"]
            print(
                f"[alt] {'ensemble':18s}          | NLL={r['nll_const']:.3f} (adapt={r['nll_adapt']:.3f}) "
                f"| MAP {r['map_exact']:.3f}/{r['map_near']:.3f} "
                f"| Bayes {r['bayes_exact']:.3f}/{r['bayes_near']:.3f} | weights={r['weights']}"
            )

        self.train_summary = calib_reports
        return calib_reports

    def predict_proba_from_views(
        self,
        views: Dict[str, np.ndarray],
        model_name: Optional[str] = None,
    ) -> Tuple[np.ndarray, float]:
        """Compute calibrated posterior probabilities (1, C) and sigma_scale from extracted views."""
        name = self.active_model if model_name is None else model_name
        if name == "ensemble":
            Z = np.zeros((1, self.n_classes), dtype=np.float64)
            for wm, m_name in zip(self.ensemble_weights, self.ensemble_members):
                if wm <= 1e-6:
                    continue
                x = _concat_single(views, self.view_keys[m_name])
                logits = self.models[m_name].predict_logits(x)
                Z += wm * self.temp_cals[m_name].log_proba(logits)
            if self.ensemble_use_adaptive and self.ensemble_adapt_cal is not None:
                q = np.array([float(views["quality"][0])], dtype=np.float64)
                probs = self.ensemble_adapt_cal.predict_proba(Z, q)
            else:
                probs = softmax(Z, axis=-1)
            return probs, self.ensemble_sigma_scale

        x = _concat_single(views, self.view_keys[name])
        logits = self.models[name].predict_logits(x)
        probs = self.temp_cals[name].predict_proba(logits)
        return probs, self.sigma_scales[name]

    def predict_one(
        self,
        bias: np.ndarray,
        gate: np.ndarray,
        didv: np.ndarray,
        current: Optional[np.ndarray] = None,
        model_name: Optional[str] = None,
        rule: Optional[str] = None,
        return_canonical: bool = False,
    ) -> Dict:
        """Full zero-template-search amortized inference on one STM spectrum."""
        cr = canonicalize_spectrum(bias, gate, didv, current)
        views = extract_all_views(cr)
        probs, s_scale = self.predict_proba_from_views(views, model_name=model_name)
        r_mode = self.decision_rule if rule is None else rule
        if r_mode == "map":
            dec = decide_map(probs, self.theory_rows, H=self.H, sigma_scale=s_scale)[0]
        elif r_mode == "bayes126_hybrid":
            dec = decide_bayes_126(probs, self.theory_rows, exact_tiebreak=0.05, sigma_scale=s_scale)[0]
        elif r_mode == "bayes126_pure":
            dec = decide_bayes_126(probs, self.theory_rows, exact_tiebreak=1e-3, sigma_scale=s_scale)[0]
        else:
            dec = decide_bayes_near_hit(
                probs, self.theory_rows, H=self.H, exact_tiebreak=self.exact_tiebreak, sigma_scale=s_scale
            )[0]
        dec["probs"] = probs[0]
        dec["sym_corr"] = cr.sym_corr
        dec["sym_resid"] = cr.sym_resid
        dec["est_cal"] = dict(
            v_cnp=cr.v_cnp, beta=cr.beta, dE0=cr.dE0,
            alpha1=cr.alpha1, gamma_slope=cr.gamma_slope, dv_span=cr.dv_span,
        )
        if return_canonical:
            dec["canonical"] = cr
        return dec

    def predict_batch_features(
        self,
        feat_dict: Dict[str, np.ndarray],
        model_name: Optional[str] = None,
        rule: Optional[str] = None,
    ) -> Tuple[np.ndarray, List[Dict]]:
        """Fast vectorized batch prediction from pre-extracted feature dict."""
        name = self.active_model if model_name is None else model_name
        r_mode = self.decision_rule if rule is None else rule
        if name == "ensemble":
            n = len(feat_dict["quality"])
            Z = np.zeros((n, self.n_classes), dtype=np.float64)
            for wm, m_name in zip(self.ensemble_weights, self.ensemble_members):
                if wm <= 1e-6:
                    continue
                X = _concat_views(feat_dict, self.view_keys[m_name])
                logits = self.models[m_name].predict_logits(X)
                Z += wm * self.temp_cals[m_name].log_proba(logits)
            if self.ensemble_use_adaptive and self.ensemble_adapt_cal is not None:
                probs = self.ensemble_adapt_cal.predict_proba(Z, feat_dict["quality"][:, 0])
            else:
                probs = softmax(Z, axis=-1)
            s_scale = self.ensemble_sigma_scale
        else:
            X = _concat_views(feat_dict, self.view_keys[name])
            logits = self.models[name].predict_logits(X)
            probs = self.temp_cals[name].predict_proba(logits)
            s_scale = self.sigma_scales[name]

        if r_mode == "map":
            decs = decide_map(probs, self.theory_rows, H=self.H, sigma_scale=s_scale)
        elif r_mode == "bayes126_hybrid":
            decs = decide_bayes_126(probs, self.theory_rows, exact_tiebreak=0.05, sigma_scale=s_scale)
        elif r_mode == "bayes126_pure":
            decs = decide_bayes_126(probs, self.theory_rows, exact_tiebreak=1e-3, sigma_scale=s_scale)
        else:
            decs = decide_bayes_near_hit(
                probs, self.theory_rows, H=self.H, exact_tiebreak=self.exact_tiebreak, sigma_scale=s_scale
            )
        return probs, decs

    def save(self, path: Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Path) -> "AlternativeSBISolver":
        with open(path, "rb") as f:
            return pickle.load(f)
