"""Physics-constrained self-calibrating profile-likelihood inverse solver for TBG STM cascades."""
from .sensor_fusion import FusedSpectrum, fuse_channels, build_trapezoidal_operator
from .self_calibration import SelfCalibration, self_calibrate
from .forward_fast import TheoryGridCache, profile_linear_nuisances, gate_to_nu_safe
from .inverter import PhysicsInverter, InversionResult
from .cascade_features import extract_intrinsic_cascade_features, decompose_structured_residuals

__all__ = [
    "FusedSpectrum",
    "fuse_channels",
    "build_trapezoidal_operator",
    "SelfCalibration",
    "self_calibrate",
    "TheoryGridCache",
    "profile_linear_nuisances",
    "gate_to_nu_safe",
    "PhysicsInverter",
    "InversionResult",
    "extract_intrinsic_cascade_features",
    "decompose_structured_residuals",
]
