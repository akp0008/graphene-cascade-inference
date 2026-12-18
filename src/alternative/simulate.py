"""Fresh-seed simulation corpus generator for Direction B amortized SBI training & calibration.

Strictly uses the official forward simulator (`cascade_hunters.forward.make_pseudo`) with
documented, isolated seed namespaces strictly disjoint from `@verifier`'s `src/eval/` seeds:
  - ALT_TRAIN_SEED_BASE = 2026_700_000
  - ALT_CALIB_SEED_BASE = 2026_800_000

Scientific integrity safeguards:
  - Never touches dev or test spectra or answers.
  - Injects realistic physical `current_noise` (0.005-0.012 nA) into training draws so no
    downstream model can exploit the `_pseudo_set.params_for` artifact `current_noise=0.0`.
  - Runs completely in RAM (no large raw spectrum files written to disk).
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .canonicalize import canonicalize_spectrum
from .features import extract_all_views

ALT_TRAIN_SEED_BASE = 2026_710_000
ALT_CALIB_SEED_BASE = 2026_810_000
ALT_CALIB_STRESS_SEED_BASE = 2026_850_000

# Worker globals (populated once per process to avoid pickling theory arrays repeatedly)
_WORKER_CASCADES = None
_WORKER_NAMES = None
_WORKER_GRID = None


def _init_worker(data_dir_str: Optional[str]) -> None:
    """Initialize theory cascades once per worker process (1 BLAS thread per worker)."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    if data_dir_str:
        os.environ["CASCADE_HUNTERS_DATA"] = data_dir_str

    from cascade_hunters.forward import Grid
    from cascade_hunters.io import load_theory, theory_index

    global _WORKER_CASCADES, _WORKER_NAMES, _WORKER_GRID
    rows = theory_index()
    _WORKER_NAMES = [r["name"] for r in rows]
    _WORKER_CASCADES = [load_theory(r["name"], mirror=True) for r in rows]
    _WORKER_GRID = Grid.like("wong2020-low")


def sample_sbi_train_params(
    rng: np.random.Generator,
) -> Tuple[Dict[str, float], str, Tuple[float, float], float, bool]:
    """Sample a diverse, physically grounded distortion vector for amortized SBI training.

    Domain-randomized physics mixture (strictly from official forward model + realistic STM
    acquisition variations; zero peeking at dev/val_indep/val_ood):
      - 55%: Official 4 profiles at continuous scale s ~ Uniform(0.35, 2.35), realistic current_noise
             on 60% of draws (prevents sigma_I=0 exploitation).
      - 20%: Heavy-warp & heavy-broadening / uncapped r_cf stress (wider V_cnp, dV_per_nu, c_nl,
             gamma_tip, dE0, T_exp, V_mod, sigma_E, r_cf up to 0.55).
      - 25%: Partial-window & missing-current STM augmentation (symmetric & strongly asymmetric
             gate cropping + optional bias narrowing to +-48..75 mV + current=None on 30% of draws).
    Returns (params_dict, profile_tag, (crop_lo_frac, crop_hi_frac), bias_lim_mV, drop_current).
    """
    from cascade_hunters.forward import DEFAULT_PRIOR, PROFILES, params_for, sample_params

    u = float(rng.random())
    crop_lo, crop_hi = 0.0, 0.0
    bias_lim = 75.0
    drop_current = bool(rng.random() < 0.12)

    if u < 0.55:
        prof = str(rng.choice(["noisy-tip", "warm-broad", "miscalibrated", "mixed"]))
        scale = float(rng.uniform(0.35, 2.35))
        p = params_for(PROFILES[prof], scale, rng, jitter=(0.7, 1.3))
        if rng.random() < 0.65:
            p["current_noise"] = float(rng.uniform(0.002, 0.012))
        return p, prof, (0.0, 0.0), bias_lim, drop_current
    elif u < 0.75:
        scale = float(rng.uniform(1.3, 2.8))
        p = params_for(PROFILES["mixed"], scale, rng, jitter=(0.7, 1.3))
        if rng.random() < 0.55:
            # Strong calibration warps (e.g. Oh 2021 V_cnp/lever-arm spread, Zhang 2026 tip gating)
            p["V_cnp"] = float(rng.uniform(-4.0, 4.0))
            p["dV_per_nu"] = float(rng.uniform(7.8, 12.2))
            p["c_nl"] = float(rng.uniform(-0.22, 0.22))
            p["gamma_tip"] = float(rng.uniform(-2.2, 2.2))
            p["dE0"] = float(rng.uniform(-2.2, 2.2))
        if rng.random() < 0.55:
            # Heavy tip/broadening regime (uncapped r_cf, warm T_exp, strong lock-in/glitches)
            p["r_cf"] = float(rng.uniform(0.10, 0.58))
            p["T_exp"] = float(rng.uniform(1.5, 8.0))
            p["V_mod"] = float(rng.uniform(0.6, 3.2))
            p["sigma_E"] = float(rng.uniform(0.3, 2.8))
            p["p_glitch"] = float(rng.uniform(0.0, 0.08))
        p["current_noise"] = float(rng.uniform(0.003, 0.015))
        return p, "stress-warp-broad", (0.0, 0.0), bias_lim, drop_current
    else:
        # Partial-window acquisition (symmetric or strongly asymmetric gate window + narrower bias)
        if rng.random() < 0.7:
            prof = str(rng.choice(["mixed", "miscalibrated", "noisy-tip", "warm-broad"]))
            p = params_for(PROFILES[prof], float(rng.uniform(0.5, 2.0)), rng, jitter=(0.7, 1.3))
        else:
            p = sample_params(DEFAULT_PRIOR, rng)
            p["c_nl"] = float(rng.uniform(-0.14, 0.14))
            p["gamma_tip"] = float(rng.uniform(-1.4, 1.4))
            p["V_cnp"] = float(rng.uniform(-2.5, 2.5))
            p["dV_per_nu"] = float(rng.uniform(8.2, 11.2))
            p["dE0"] = float(rng.uniform(-1.6, 1.6))
        p["current_noise"] = float(rng.uniform(0.003, 0.014))
        # Symmetric OR one-sided asymmetric gate crop (always keeping at least ~8 V on minor side!)
        if rng.random() < 0.50:
            # Strongly asymmetric window (like Wong 2020 high-res or partial one-sided sweep)
            side = int(rng.choice([0, 1]))
            big_crop = float(rng.uniform(0.12, 0.36))
            small_crop = float(rng.uniform(0.00, 0.10))
            crop_lo, crop_hi = (big_crop, small_crop) if side == 0 else (small_crop, big_crop)
        else:
            # Roughly symmetric outer cropping (missing +-nu_max edges)
            crop_lo = float(rng.uniform(0.05, 0.24))
            crop_hi = float(rng.uniform(0.05, 0.24))
        if rng.random() < 0.65:
            bias_lim = float(rng.uniform(48.0, 68.0))
        drop_current = bool(rng.random() < 0.28)
        return p, "partial-window", (crop_lo, crop_hi), bias_lim, drop_current


def sample_nominal_calib_params(rng: np.random.Generator, profile: str, level: str) -> Dict[str, float]:
    """Sample strictly from the official nominal profile & level distribution for calibration."""
    from cascade_hunters.forward import LEVELS, PROFILES, params_for

    p = params_for(PROFILES[profile], LEVELS[level], rng, jitter=(0.7, 1.3))
    return p


def _simulate_chunk(task: Tuple[str, int, List[Tuple[int, int, str, str]]]) -> Dict[str, np.ndarray]:
    """Worker routine: simulate a chunk of spectra, self-canonicalize, and extract all views."""
    from cascade_hunters.forward import make_pseudo

    mode, base_seed, specs = task
    n = len(specs)
    ys = np.empty(n, dtype=np.int64)
    meta_prof = []
    meta_lev = []
    strict_list = []
    phys_span_list = []
    phys_nom_list = []
    phys_core_list = []
    tens_span_list = []
    tens_nom_list = []
    tens_core_list = []
    qual_list = []
    canon_diag = np.empty((n, 10), dtype=np.float32)

    for k, (idx_global, cls_idx, prof, lev) in enumerate(specs):
        rng = np.random.default_rng(base_seed + idx_global)
        if mode in ("train", "calib_stress"):
            p, prof_tag, (crop_lo, crop_hi), bias_lim, drop_current = sample_sbi_train_params(rng)
        else:
            p = sample_nominal_calib_params(rng, prof, lev)
            prof_tag, crop_lo, crop_hi, bias_lim, drop_current = prof, 0.0, 0.0, 75.0, False

        pe = make_pseudo(_WORKER_CASCADES[cls_idx], p, _WORKER_GRID, rng, max_nu_gap=0.151)
        bias, gate, didv, current = pe["bias"], pe["gate"], pe["didv"], pe["current"]

        if (crop_lo > 0.0 or crop_hi > 0.0) and len(gate) > 30:
            n_g = len(gate)
            c_lo = int(round(crop_lo * n_g))
            c_hi = int(round(crop_hi * n_g))
            if n_g - c_lo - c_hi >= 26:
                gate = gate[c_lo : n_g - c_hi]
                didv = didv[:, c_lo : n_g - c_hi]
                current = current[:, c_lo : n_g - c_hi]

        if bias_lim < 74.0:
            bsel = np.abs(bias) <= bias_lim
            if np.sum(bsel) >= 80:
                bias = bias[bsel]
                didv = didv[bsel, :]
                current = current[bsel, :]

        cur_in = None if drop_current else current
        cr = canonicalize_spectrum(bias, gate, didv, cur_in)
        views = extract_all_views(cr)

        ys[k] = cls_idx
        meta_prof.append(prof_tag)
        meta_lev.append(lev)
        strict_list.append(views["strict_inv"])
        phys_span_list.append(views["physics_span"])
        phys_nom_list.append(views["physics_nom"])
        phys_core_list.append(views["physics_core"])
        tens_span_list.append(views["tensor_span"])
        tens_nom_list.append(views["tensor_nom"])
        tens_core_list.append(views["tensor_core"])
        qual_list.append(views["quality"])

        true_beta = p["c_nl"] / (p["dV_per_nu"] ** 2)
        true_gamma_slope = p["gamma_tip"] / p["dV_per_nu"]
        canon_diag[k] = [
            cr.v_cnp - p["V_cnp"],
            cr.beta - true_beta,
            cr.dE0 - p["dE0"],
            cr.gamma_slope - true_gamma_slope,
            cr.dv_span - p["dV_per_nu"],
            cr.sym_corr,
            cr.sym_resid,
            cr.radon_sharpness,
            float(cr.edges_look_full),
            float(crop_lo + crop_hi),
        ]

    return dict(
        y=ys,
        strict_inv=np.stack(strict_list, axis=0),
        physics_span=np.stack(phys_span_list, axis=0),
        physics_nom=np.stack(phys_nom_list, axis=0),
        physics_core=np.stack(phys_core_list, axis=0),
        tensor_span=np.stack(tens_span_list, axis=0),
        tensor_nom=np.stack(tens_nom_list, axis=0),
        tensor_core=np.stack(tens_core_list, axis=0),
        quality=np.stack(qual_list, axis=0),
        canon_diag=canon_diag,
        profile=np.array(meta_prof, dtype=object),
        level=np.array(meta_lev, dtype=object),
    )


def generate_corpus(
    mode: str,
    n_per_class: int,
    base_seed: Optional[int] = None,
    n_workers: int = 4,
    data_dir_str: Optional[str] = None,
    n_classes: int = 86,
) -> Dict[str, np.ndarray]:
    """Generate a balanced labelled SBI feature corpus across all `n_classes` theories in RAM.

    Parameters
    ----------
    mode : {"train", "calib"}
        "train" uses the diverse SBI mixture (including stress/OOD/current_noise);
        "calib" uses strictly the official 4 profiles x 3 levels for honest posterior calibration.
    n_per_class : int
        Number of simulated spectra per theory class (total N = n_per_class * n_classes).
    base_seed : int, optional
        Defaults to ALT_TRAIN_SEED_BASE (train) or ALT_CALIB_SEED_BASE (calib).
    n_workers : int
        Number of worker processes (strictly <= 4-6 per host CPU cap).
    """
    if base_seed is None:
        base_seed = ALT_TRAIN_SEED_BASE if mode == "train" else ALT_CALIB_SEED_BASE
    if data_dir_str is None:
        data_dir_str = os.environ.get("CASCADE_HUNTERS_DATA")

    profiles = ["noisy-tip", "warm-broad", "miscalibrated", "mixed"]
    levels = ["easy", "medium", "hard"]

    specs: List[Tuple[int, int, str, str]] = []
    idx_global = 0
    for c in range(n_classes):
        for r in range(n_per_class):
            prof = profiles[(c + r) % len(profiles)]
            lev = levels[(r // len(profiles) + c) % len(levels)]
            specs.append((idx_global, c, prof, lev))
            idx_global += 1

    # Partition into balanced chunks across workers
    n_chunks = max(n_workers * 4, 1)
    chunks = [specs[i::n_chunks] for i in range(n_chunks) if specs[i::n_chunks]]
    tasks = [(mode, base_seed, ch) for ch in chunks]

    if n_workers <= 1:
        _init_worker(data_dir_str)
        parts = [_simulate_chunk(t) for t in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_worker,
            initargs=(data_dir_str,),
        ) as ex:
            parts = list(ex.map(_simulate_chunk, tasks))

    merged: Dict[str, np.ndarray] = {}
    for key in parts[0]:
        merged[key] = np.concatenate([p[key] for p in parts], axis=0)
    return merged
