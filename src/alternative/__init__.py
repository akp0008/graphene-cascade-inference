"""Direction B & C: Model-Free Equivariant Self-Canonicalization, Invariant Representations,
Amortized Simulation-Based Inference (SBI), and Bayes-Optimal Decision Theory for Cascade Hunters.
"""

from .decision import (
    build_near_hit_matrix,
    calibrate_sigma_scale,
    calibration_metrics,
    decide_bayes_near_hit,
    decide_map,
    fit_adaptive_temperature,
    fit_ensemble_weights,
    fit_temperature_scaling,
    softmax,
)

__all__ = [
    "softmax",
    "build_near_hit_matrix",
    "fit_temperature_scaling",
    "fit_adaptive_temperature",
    "fit_ensemble_weights",
    "calibrate_sigma_scale",
    "decide_map",
    "decide_bayes_near_hit",
    "calibration_metrics",
]
