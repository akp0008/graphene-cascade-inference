"""Generate independent, leak-free synthetic validation & calibration benchmarks for Cascade Hunters.

Owned by @verifier. Generates three strictly disjoint synthetic benchmarks under `work/verifier/benchmarks/`:
  1. `val_indep`   (288 spectra: 96/level, 24/(level, profile) cell) — master SeedSequence(910_001)
  2. `calib_indep` (192 spectra: 64/level, 16/(level, profile) cell) — master SeedSequence(910_002)
  3. `val_ood`     (144 spectra: 48/level, 16/(level, ood_profile))  — master SeedSequence(910_003)

Storage layout (disk-efficient single compressed NPZ for public arrays + standard CSV/JSON answers):
  work/verifier/benchmarks/<split>/
    public_spectra.npz        # public inputs ONLY (ids, bias, gate, didv, current, meta_json) — float32 quantized as in HF export
    answers.csv               # id,level,theta,eps,w0w1,cascade,profile (hidden from predict_fn)
    truth.json                # full nuisance ground truth keyed by id (for verifier forensic diagnostics)
    baseline_predictions.csv  # cached official Baseline predictions on this split
    manifest.json             # exact generation metadata, SHA256 checksums, seed documentation

Anti-leakage guarantees:
  - Uses `np.random.SeedSequence(master_seed).spawn(...)`, whose 128-bit hash-mixed stream is mathematically
    disjoint from any integer seed `np.random.default_rng(k)` used by solvers (solvers must also avoid 910_000_000..919_999_999).
  - Sample IDs are randomly permuted (`indep_XXXX`, `calib_XXXX`, `ood_XXXX`) and rows are sorted by ID so sample
    ordering and ID numbers reveal zero information about level, profile, or generating theory cascade.
  - All spectral arrays (`bias`, `gate`, `didv`, `current`) are cast to `np.float32` on save and cast back to `float64`
    on load, matching `upstream/cascade-hunters/src/cascade_hunters/_pseudo_set.py` and `io.py` line-for-line.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_CH_SRC = REPO_ROOT / "upstream" / "cascade-hunters" / "src"
if str(UPSTREAM_CH_SRC) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_CH_SRC))

DEFAULT_DATA_DIR = REPO_ROOT / "data" / "cascade-hunters"
if "CASCADE_HUNTERS_DATA" not in os.environ and DEFAULT_DATA_DIR.exists():
    os.environ["CASCADE_HUNTERS_DATA"] = str(DEFAULT_DATA_DIR)

from cascade_hunters._pseudo_set import DV, LEVELS, PROFILES, label, params_for
from cascade_hunters._pseudoexp import Grid, make_pseudo, nuisance_off
from cascade_hunters.baseline import Baseline
from cascade_hunters.io import dev_answers, load_pseudo, load_theory, pseudo_ids, theory_index

BENCHMARK_ROOT = REPO_ROOT / "work" / "verifier" / "benchmarks"

VERIFIER_SEEDS = {
    "val_indep": 910_001,
    "calib_indep": 910_002,
    "val_ood": 910_003,
}

OOD_PROFILES = (
    "ood-severe-warp",
    "ood-partial-window",
    "ood-heavy-tip-broad",
)
OOD_LEVEL_SCALES = {
    "easy": 0.70,
    "medium": 1.00,
    "hard": 1.35,
}


def _sample_ood_params_and_grid(
    ood_profile: str,
    level: str,
    rng: np.random.Generator,
) -> Tuple[dict, Grid, dict]:
    """Generate realistic out-of-distribution nuisance parameters and acquisition grid."""
    s = OOD_LEVEL_SCALES[level]
    base_grid = Grid.like("wong2020-low")
    extra_meta = {"ood_regime": ood_profile}

    if ood_profile == "ood-severe-warp":
        # Stronger gate offset, lever-arm error, quadratic nonlinearity, bias offset & tip gating
        # inspired by real calibration spreads (e.g. Oh 2021 V_cnp=3.5V, V_per_nu=12.12V; Zhang 2026 tip/bias gating).
        p = params_for(PROFILES["noisy-tip"], 1.0, rng, jitter=(0.7, 1.3))
        p.update(params_for(PROFILES["warm-broad"], 0.8, rng, jitter=(0.7, 1.2)))
        # Re- zero unaffected and override calibration warps cleanly:
        p["T_exp"] = float(rng.uniform(1.0, 4.0))
        p["V_mod"] = float(rng.uniform(0.5, 1.5))
        p["sigma_E"] = float(rng.uniform(0.3, 1.5))
        p["sigma_nu"] = float(rng.uniform(0.01, 0.04))
        p["r_cf"] = float(rng.uniform(0.05, 0.28))
        p["noise_white"] = float(rng.uniform(0.02, 0.05))
        p["noise_floor"] = float(rng.uniform(0.008, 0.02))
        p["noise_pink"] = float(rng.uniform(0.005, 0.018))
        p["col_jitter"] = float(rng.uniform(0.03, 0.07))
        p["p_glitch"] = float(rng.uniform(0.0, 0.03))
        p["kappa"] = float(rng.choice([-1, 1]) * rng.uniform(0.08, 0.25))
        p["c1"] = float(rng.choice([-1, 1]) * rng.uniform(0.5e-3, 1.8e-3))
        p["c2"] = float(rng.choice([-1, 1]) * rng.uniform(2e-6, 9e-6))

        p["V_cnp"] = float(rng.choice([-1, 1]) * s * rng.uniform(1.1, 2.4))
        rel_dv = float(rng.choice([-1, 1]) * s * rng.uniform(0.06, 0.12))
        p["dV_per_nu"] = float(DV * (1.0 + rel_dv))
        p["c_nl"] = float(rng.choice([-1, 1]) * s * rng.uniform(0.09, 0.17))
        p["dE0"] = float(rng.choice([-1, 1]) * s * rng.uniform(0.9, 1.8))
        p["gamma_tip"] = float(rng.choice([-1, 1]) * s * rng.uniform(0.8, 1.5))
        p["current_noise"] = float(rng.uniform(0.004, 0.010))
        return p, base_grid, extra_meta

    if ood_profile == "ood-partial-window":
        # Partial or asymmetric gate acquisition window (missing one or both nu = +-4 band edges),
        # inspired by Wong 2020 fig1c_high_res (-40..+2.6 V) or partial sweeps, plus medium-to-hard mixed distortion.
        p = params_for(PROFILES["mixed"], 1.0 * s, rng, jitter=(0.75, 1.25))
        p["current_noise"] = float(rng.uniform(0.004, 0.010))
        window_kind = int(rng.integers(3))
        if window_kind == 0:
            # Hole-heavy sweep (e.g. nu ~ -4 .. +1.5)
            g_min = float(rng.uniform(-48.0, -38.0))
            g_max = float(rng.uniform(8.0, 20.0))
            n_g = int(rng.integers(75, 105))
            extra_meta["window_kind"] = "hole_dominant"
        elif window_kind == 1:
            # Electron-heavy sweep (e.g. nu ~ -1.5 .. +4)
            g_min = float(rng.uniform(-20.0, -8.0))
            g_max = float(rng.uniform(38.0, 48.0))
            n_g = int(rng.integers(75, 105))
            extra_meta["window_kind"] = "electron_dominant"
        else:
            # Symmetric interior crop (missing both +-4 band edges: e.g. -31..+31 V -> nu ~ -3.2..+3.2)
            lim = float(rng.uniform(27.0, 33.5))
            g_min, g_max = -lim, lim
            n_g = int(rng.integers(71, 95))
            extra_meta["window_kind"] = "interior_symmetric_crop"
        # Optional narrower bias range (e.g. +-55 mV like Oh 2021 +-40 mV / medium bias sweep)
        b_lim = float(rng.choice([75.0, 62.0, 52.0]))
        n_b = 188 if b_lim > 70 else int(round(188 * (b_lim / 75.0)))
        p["V_set"] = float(-b_lim)
        grid = Grid(np.linspace(-b_lim, b_lim - 0.4, n_b), np.linspace(g_min, g_max, n_g))
        return p, grid, extra_meta

    if ood_profile == "ood-heavy-tip-broad":
        # Uncapped c-orbital weight (r_cf up to 0.55), stronger tip background & thermal/inhomogeneity broadening,
        # higher glitch rate + moderate calibration drift.
        p = nuisance_off()
        p["r_cf"] = float(np.clip(s * rng.uniform(0.28, 0.45), 0.20, 0.60))
        p["T_exp"] = float(s * rng.uniform(4.0, 6.2))
        p["V_mod"] = float(s * rng.uniform(1.6, 2.4))
        p["sigma_E"] = float(s * rng.uniform(1.4, 2.3))
        p["sigma_nu"] = float(s * rng.uniform(0.035, 0.060))
        p["kappa"] = float(rng.choice([-1, 1]) * s * rng.uniform(0.22, 0.38))
        p["c1"] = float(rng.choice([-1, 1]) * s * rng.uniform(1.5e-3, 2.8e-3))
        p["c2"] = float(rng.choice([-1, 1]) * s * rng.uniform(7e-6, 1.4e-5))
        p["noise_white"] = float(s * rng.uniform(0.04, 0.07))
        p["noise_floor"] = float(s * rng.uniform(0.015, 0.03))
        p["noise_pink"] = float(s * rng.uniform(0.012, 0.025))
        p["col_jitter"] = float(s * rng.uniform(0.05, 0.10))
        p["p_glitch"] = float(min(0.08, s * rng.uniform(0.025, 0.055)))
        p["V_cnp"] = float(rng.choice([-1, 1]) * rng.uniform(0.3, 1.1))
        p["dV_per_nu"] = float(DV * (1.0 + rng.choice([-1, 1]) * rng.uniform(0.02, 0.05)))
        p["c_nl"] = float(rng.choice([-1, 1]) * rng.uniform(0.02, 0.07))
        p["dE0"] = float(rng.choice([-1, 1]) * rng.uniform(0.3, 0.9))
        p["gamma_tip"] = float(rng.choice([-1, 1]) * rng.uniform(0.2, 0.8))
        p["current_noise"] = float(s * rng.uniform(0.005, 0.012))
        return p, base_grid, extra_meta

    raise ValueError(f"Unknown OOD profile: {ood_profile}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _generate_split(
    split_name: str,
    id_prefix: str,
    master_seed: int,
    n_per_level: int,
    is_ood: bool,
    cascades_cache: Dict[str, object],
    cascade_names: List[str],
    baseline_model: Baseline,
) -> dict:
    t0 = time.perf_counter()
    split_dir = BENCHMARK_ROOT / split_name
    split_dir.mkdir(parents=True, exist_ok=True)

    root_ss = np.random.SeedSequence(master_seed)
    meta_ss, *sample_ss_list = root_ss.spawn(1 + n_per_level * len(LEVELS))
    meta_rng = np.random.default_rng(meta_ss)

    total_n = n_per_level * len(LEVELS)
    raw_ids = meta_rng.permutation(10000)[:total_n]

    profs_pool = list(OOD_PROFILES) if is_ood else list(PROFILES.keys())

    npz_payload = {}
    public_ids = []
    answers_rows = []
    truth_map = {}

    sample_idx = 0
    for level, scale in LEVELS.items():
        # Exact stratification across profiles within each difficulty level
        level_profs = [profs_pool[i % len(profs_pool)] for i in range(n_per_level)]
        meta_rng.shuffle(level_profs)

        for prof in level_profs:
            child_ss = sample_ss_list[sample_idx]
            r = np.random.default_rng(child_ss)
            name = cascade_names[int(meta_rng.integers(len(cascade_names)))]
            cas = cascades_cache[name]

            if is_ood:
                p, grid, ood_meta = _sample_ood_params_and_grid(prof, level, r)
                families = [prof]
            else:
                p = params_for(PROFILES[prof], scale, r, jitter=(0.7, 1.3))
                grid = Grid.like("wong2020-low")
                ood_meta = {}
                families = PROFILES[prof]

            pe = make_pseudo(cas, p, grid, r, max_nu_gap=0.151)
            pid = f"{id_prefix}_{int(raw_ids[sample_idx]):04d}"
            sample_idx += 1

            # Exact float32 quantization matching _pseudo_set.py line 109
            b32 = pe["bias"].astype(np.float32)
            g32 = pe["gate"].astype(np.float32)
            d32 = pe["didv"].astype(np.float32)
            c32 = pe["current"].astype(np.float32)

            pub_meta = dict(
                id=pid,
                level=level,
                units=dict(bias="mV", gate="V", didv="nS", current="nA"),
                layout="arrays (n_bias, n_gate)",
                nominal_gate_calibration=dict(V_cnp=0.0, dV_per_nu=DV),
                setpoint=dict(V_set=p["V_set"], I_set=p["I_set"]),
            )

            npz_payload[f"{pid}__bias"] = b32
            npz_payload[f"{pid}__gate"] = g32
            npz_payload[f"{pid}__didv"] = d32
            npz_payload[f"{pid}__current"] = c32
            npz_payload[f"{pid}__meta"] = np.array(json.dumps(pub_meta))
            public_ids.append(pid)

            lbl = label(name)
            answers_rows.append(
                dict(
                    id=pid,
                    level=level,
                    theta=lbl["theta"],
                    eps=lbl["eps"],
                    w0w1=lbl["w0w1"],
                    cascade=name,
                    profile=prof,
                )
            )
            truth_map[pid] = dict(
                id=pid,
                level=level,
                profile=prof,
                families=families,
                cascade=name,
                **lbl,
                params=p,
                ood_meta=ood_meta,
                seed_entropy=int(master_seed),
                spawn_key=list(child_ss.spawn_key),
                glitch_columns=pe["truth"]["glitch_columns"],
            )

    # Sort public_ids & answers_rows by ID so ordering leaks nothing about level or profile
    public_ids.sort()
    answers_rows.sort(key=lambda row: row["id"])
    npz_payload["__ids__"] = np.array(public_ids)

    npz_path = split_dir / "public_spectra.npz"
    np.savez_compressed(npz_path, **npz_payload)

    ans_path = split_dir / "answers.csv"
    with open(ans_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["id", "level", "theta", "eps", "w0w1", "cascade", "profile"]
        )
        writer.writeheader()
        writer.writerows(answers_rows)

    truth_path = split_dir / "truth.json"
    truth_path.write_text(json.dumps(truth_map, indent=1, sort_keys=True))

    # Run & cache official Baseline on the float32->float64 loaded arrays
    # Note: for OOD splits where bias grid differs from wong2020-low, interpolate didv onto baseline_model.bias
    t_base0 = time.perf_counter()
    base_rows = []
    for pid in public_ids:
        b = npz_payload[f"{pid}__bias"].astype(float)
        g = npz_payload[f"{pid}__gate"].astype(float)
        d = npz_payload[f"{pid}__didv"].astype(float)
        if len(b) == len(baseline_model.bias) and np.allclose(b, baseline_model.bias, atol=1e-4):
            d_aligned = d
        else:
            d_aligned = np.column_stack([np.interp(baseline_model.bias, b, d[:, j]) for j in range(d.shape[1])])
        pred = baseline_model.predict(d_aligned, g)
        base_rows.append(
            dict(
                id=pid,
                theta=pred["theta"],
                eps=pred["eps"],
                w0w1=pred["w0w1"],
                cascade=pred["cascade"],
                corr_score=round(pred["score"], 6),
            )
        )
    base_runtime = time.perf_counter() - t_base0

    base_path = split_dir / "baseline_predictions.csv"
    with open(base_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["id", "theta", "eps", "w0w1"], extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(base_rows)

    distinct_cascades = len({r["cascade"] for r in answers_rows})
    manifest = dict(
        split=split_name,
        n_total=total_n,
        n_per_level=n_per_level,
        is_ood=is_ood,
        profiles=profs_pool,
        master_seed=master_seed,
        rng_scheme="np.random.SeedSequence(master_seed).spawn(1 + n_total)",
        distinct_cascades_sampled=distinct_cascades,
        total_theory_cascades=len(cascade_names),
        generation_time_sec=round(time.perf_counter() - t0, 3),
        baseline_eval_time_sec=round(base_runtime, 4),
        files=dict(
            public_spectra_npz=dict(
                size_bytes=npz_path.stat().st_size, sha256=_sha256_file(npz_path)
            ),
            answers_csv=dict(
                size_bytes=ans_path.stat().st_size, sha256=_sha256_file(ans_path)
            ),
            baseline_predictions_csv=dict(
                size_bytes=base_path.stat().st_size, sha256=_sha256_file(base_path)
            ),
        ),
    )
    (split_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def cache_dev_baseline(baseline_model: Baseline) -> dict:
    """Cache official Baseline predictions + runtime on `dev` under work/verifier/benchmarks/dev/."""
    dev_dir = BENCHMARK_ROOT / "dev"
    dev_dir.mkdir(parents=True, exist_ok=True)
    pids = pseudo_ids("dev")
    t0 = time.perf_counter()
    rows = []
    for pid in pids:
        pe = load_pseudo(pid, "dev")
        pred = baseline_model.predict(pe["didv"], pe["gate"])
        rows.append(
            dict(
                id=pid,
                theta=pred["theta"],
                eps=pred["eps"],
                w0w1=pred["w0w1"],
                cascade=pred["cascade"],
                corr_score=round(pred["score"], 6),
            )
        )
    elapsed = time.perf_counter() - t0
    base_path = dev_dir / "baseline_predictions.csv"
    with open(base_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["id", "theta", "eps", "w0w1"], extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)
    info = dict(split="dev", n_total=len(rows), baseline_eval_time_sec=round(elapsed, 4))
    (dev_dir / "manifest.json").write_text(json.dumps(info, indent=2))
    return info


def generate_all(min_free_mb: float = 250.0) -> dict:
    free_mb = shutil.disk_usage(REPO_ROOT).free / (1024 * 1024)
    if free_mb < min_free_mb:
        raise RuntimeError(
            f"Insufficient free disk space ({free_mb:.1f} MB < {min_free_mb:.1f} MB required). "
            f"Refusing to write benchmark NPZ files to prevent ENOSPC."
        )
    BENCHMARK_ROOT.mkdir(parents=True, exist_ok=True)
    idx = theory_index()
    cascade_names = sorted(r["name"] for r in idx)
    cascades_cache = {name: load_theory(name, mirror=True) for name in cascade_names}
    baseline_model = Baseline()

    summary = {"reserved_seed_sequences": VERIFIER_SEEDS, "splits": {}}
    summary["splits"]["dev"] = cache_dev_baseline(baseline_model)
    summary["splits"]["val_indep"] = _generate_split(
        split_name="val_indep",
        id_prefix="indep",
        master_seed=VERIFIER_SEEDS["val_indep"],
        n_per_level=96,
        is_ood=False,
        cascades_cache=cascades_cache,
        cascade_names=cascade_names,
        baseline_model=baseline_model,
    )
    summary["splits"]["calib_indep"] = _generate_split(
        split_name="calib_indep",
        id_prefix="calib",
        master_seed=VERIFIER_SEEDS["calib_indep"],
        n_per_level=64,
        is_ood=False,
        cascades_cache=cascades_cache,
        cascade_names=cascade_names,
        baseline_model=baseline_model,
    )
    summary["splits"]["val_ood"] = _generate_split(
        split_name="val_ood",
        id_prefix="ood",
        master_seed=VERIFIER_SEEDS["val_ood"],
        n_per_level=48,
        is_ood=True,
        cascades_cache=cascades_cache,
        cascade_names=cascade_names,
        baseline_model=baseline_model,
    )
    (BENCHMARK_ROOT / "suite_manifest.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    res = generate_all()
    print(json.dumps(res, indent=2))
