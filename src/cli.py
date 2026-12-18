"""Unified reproducible CLI for Cascade Hunters (MIC Hackathon 3, Challenge 2.3).

Supports all three independent paradigms plus calibrated Bayesian log-pooled consensus:
  - `inference`   : Pure dI/dV joint self-calibration + BLAS 5D screen + Voronoi-LP profile-likelihood (`src/inference/`)
  - `physics`     : Joint (I, dI/dV) Wiener fusion + physical profile-likelihood inverter (`src/physics/`)
  - `alternative` : Zero-template equivariant self-canonicalization + amortized SBI (`src/alternative/`)
  - `consensus`   : Calibrated Bayesian log-pooled posterior across paradigms with half-grid quadrature floor

Examples:
    python -m src.cli --solver inference --split dev --workers 4 --out results/dev_inference.csv
    python -m src.cli --solver consensus --split test --workers 4 --out submissions/test_predictions.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Respect CPU thread cap before importing NumPy/SciPy
_DEFAULT_THREADS = os.environ.get("OMP_NUM_THREADS", "4")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, _DEFAULT_THREADS)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
UPSTREAM_CH_SRC = PROJECT_ROOT / "upstream" / "cascade-hunters" / "src"
if UPSTREAM_CH_SRC.exists() and str(UPSTREAM_CH_SRC) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_CH_SRC))
os.environ.setdefault("CASCADE_HUNTERS_DATA", str(PROJECT_ROOT / "data" / "cascade-hunters"))

import numpy as np

from src.shared.data import load_theory_index, write_submission_csv
from src.shared.theory_cache import TheoryBank
from src.inference.solver import CalibrationParams, CascadeInferenceSolver, choose_decision


def _load_samples(split: str, limit: int | None = None) -> list[dict[str, Any]]:
    """Load public samples cleanly for dev, test, or src/eval synthetic splits."""
    if split in ("dev", "test"):
        import cascade_hunters as ch

        ids = ch.pseudo_ids(split)
        if limit is not None:
            ids = ids[:limit]
        samples = []
        for pid in ids:
            pe = ch.load_pseudo(pid, split)
            samples.append({
                "id": pid,
                "bias": pe["bias"],
                "gate": pe["gate"],
                "didv": pe["didv"],
                "current": pe["current"],
                "meta": pe["meta"],
            })
        return samples

    from src.eval import load_benchmark_public

    samples = load_benchmark_public(split)
    return samples[:limit] if limit is not None else samples


def _align_probs(
    probs: np.ndarray,
    src_names: list[str],
    target_names: list[str],
) -> np.ndarray:
    """Reorder columns of (N, 86) posterior matrix to match target_names."""
    if src_names == target_names:
        return probs.astype(np.float64)
    idx_map = {n: i for i, n in enumerate(src_names)}
    perm = [idx_map[n] for n in target_names]
    return probs[:, perm].astype(np.float64)


def log_pool_posteriors(
    prob_list: list[np.ndarray],
    weights: list[float] | None = None,
    eps_clip: float = 1e-12,
) -> np.ndarray:
    """Calibrated Bayesian geometric/log-linear pooling of (N, 86) posterior matrices."""
    if not prob_list:
        raise ValueError("Empty posterior list for log-pooling")
    n_models = len(prob_list)
    wts = [1.0 / n_models] * n_models if weights is None else [w / sum(weights) for w in weights]
    log_p = np.zeros_like(prob_list[0], dtype=np.float64)
    for w, P in zip(wts, prob_list):
        log_p += w * np.log(np.clip(P, eps_clip, 1.0))
    log_p -= np.max(log_p, axis=1, keepdims=True)
    pooled = np.exp(log_p)
    pooled /= np.sum(pooled, axis=1, keepdims=True)
    return pooled


def _run_inference_probs(
    samples: list[dict[str, Any]],
    bank: TheoryBank,
    workers: int,
    decision_rule: str,
) -> tuple[np.ndarray, float]:
    calib = CalibrationParams(beta=15.0287, sigma_floor_theta=0.005, sigma_floor_eps=0.25, sigma_floor_w0w1=0.01)
    calib_file = PROJECT_ROOT / "work" / "inference" / "calibration_v2.json"
    if calib_file.exists():
        cd = json.loads(calib_file.read_text())
        calib = CalibrationParams(
            beta=float(cd["beta"]),
            sigma_floor_theta=float(cd["sigma_floor_theta"]),
            sigma_floor_eps=float(cd["sigma_floor_eps"]),
            sigma_floor_w0w1=float(cd["sigma_floor_w0w1"]),
        )
    solver = CascadeInferenceSolver(bank=bank, decision_rule=decision_rule, calib=calib)
    sample_map = {s["id"]: s for s in samples}
    t0 = time.perf_counter()
    preds = solver.predict_dataset(sample_map, n_workers=workers)
    dt = time.perf_counter() - t0
    P = np.vstack([preds[s["id"]]["probs"] for s in samples]).astype(np.float64)
    return P, dt


def _run_physics_probs(
    samples: list[dict[str, Any]],
    target_names: list[str],
    workers: int,
) -> tuple[np.ndarray, float]:
    from src.physics import PhysicsInverter, TheoryGridCache

    cache = TheoryGridCache()
    inv = PhysicsInverter(
        cache=cache,
        temp_scale=4.0,
        unc_scale=0.65,
        decision_rule="bayes_126",
    )
    t0 = time.perf_counter()
    results = inv.predict_batch(samples, n_workers=workers)
    dt = time.perf_counter() - t0
    src_names = [t.name for t in cache.theories]
    P = np.vstack([r.posterior for r in results]).astype(np.float64)
    return _align_probs(P, src_names, target_names), dt


def _run_alternative_probs(
    samples: list[dict[str, Any]],
    target_names: list[str],
) -> tuple[np.ndarray, float]:
    from src.alternative.pipeline import AlternativeSBISolver

    pkl_path = PROJECT_ROOT / "work" / "alternative" / "sbi_solver_v2.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(
            f"Pre-trained SBI model not found at {pkl_path}. "
            "Train it first (~90s) via: "
            "python -m src.alternative.run_experiment --n-train 180 --n-calib 20 --n-calib-stress 12 --tag _v2 --workers 4"
        )
    solver = AlternativeSBISolver.load(pkl_path)
    src_names = [r["name"] for r in solver.theory_rows]
    t0 = time.perf_counter()
    probs_list = []
    for s in samples:
        dec = solver.predict_one(s["bias"], s["gate"], s["didv"], s.get("current"))
        probs_list.append(dec["probs"])
    dt = time.perf_counter() - t0
    P = np.vstack(probs_list).astype(np.float64)
    return _align_probs(P, src_names, target_names), dt


def run_cli(
    solver_name: str = "inference",
    split: str = "dev",
    out_path: str | Path | None = None,
    workers: int = 4,
    decision_rule: str = "eu_126",
    include_sigmas: bool = True,
    limit: int | None = None,
) -> dict[str, Any]:
    workers = max(1, min(int(workers), 4))
    if workers > 1:
        for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[_v] = "1"

    samples = _load_samples(split, limit=limit)
    ids = [s["id"] for s in samples]
    # Strip sample IDs and metadata before inference so all solvers operate strictly on raw spectral arrays
    anon_samples = [
        {
            "id": f"anon_{i:04d}",
            "bias": s["bias"],
            "gate": s["gate"],
            "didv": s["didv"],
            "current": s.get("current"),
            "meta": {},
        }
        for i, s in enumerate(samples)
    ]
    bank = TheoryBank()
    target_names = bank.names

    t_total = 0.0
    if solver_name == "inference":
        P, dt = _run_inference_probs(anon_samples, bank, workers, decision_rule)
        t_total = dt
    elif solver_name == "physics":
        P, dt = _run_physics_probs(anon_samples, target_names, workers)
        t_total = dt
    elif solver_name == "alternative":
        P, dt = _run_alternative_probs(anon_samples, target_names)
        t_total = dt
    elif solver_name == "consensus":
        P_inf, dt_inf = _run_inference_probs(anon_samples, bank, workers, decision_rule)
        P_phy, dt_phy = _run_physics_probs(anon_samples, target_names, workers)
        prob_list = [P_inf, P_phy]
        t_total = dt_inf + dt_phy
        alt_pkl = PROJECT_ROOT / "work" / "alternative" / "sbi_solver_v2.pkl"
        if alt_pkl.exists():
            P_alt, dt_alt = _run_alternative_probs(anon_samples, target_names)
            prob_list.append(P_alt)
            t_total += dt_alt
        P = log_pool_posteriors(prob_list)
    else:
        raise ValueError(f"Unknown solver={solver_name!r}")

    calib_floor = CalibrationParams(
        beta=15.0,
        sigma_floor_theta=0.005,
        sigma_floor_eps=0.25,
        sigma_floor_w0w1=0.01,
    )
    rows = []
    for i, pid in enumerate(ids):
        dec = choose_decision(bank, P[i], decision_rule=decision_rule, calib=calib_floor)
        rows.append({
            "id": pid,
            "theta": dec["theta"],
            "eps": dec["eps"],
            "w0w1": dec["w0w1"],
            "theta_sigma": dec["theta_sigma"],
            "eps_sigma": dec["eps_sigma"],
            "w0w1_sigma": dec["w0w1_sigma"],
        })

    if out_path is not None:
        out_csv = write_submission_csv(rows, out_path, include_sigmas=include_sigmas)
        print(f"Wrote {len(rows)} predictions -> {out_csv} ({t_total:.2f}s, {1e3*t_total/len(rows):.1f} ms/spec)")
    else:
        out_csv = None
        print(f"Completed {len(rows)} predictions with solver={solver_name} ({t_total:.2f}s)")

    summary: dict[str, Any] = {
        "solver": solver_name,
        "split": split,
        "n_samples": len(rows),
        "decision_rule": decision_rule,
        "runtime_sec": round(t_total, 3),
        "ms_per_spectrum": round(1e3 * t_total / max(len(rows), 1), 2),
        "out_csv": str(out_csv) if out_csv else None,
    }

    if split == "test" and limit is None and out_csv is not None:
        from src.eval import validate_submission_csv

        chk = validate_submission_csv(out_csv, split="test")
        summary["validation"] = chk
        print("Test CSV schema validation:", json.dumps(chk, indent=2))
    elif split in ("dev", "val_indep", "calib_indep", "val_ood") and limit is None:
        from src.eval import evaluate_predictions, format_evaluation_report

        pred_map = {r["id"]: r for r in rows}
        ev = evaluate_predictions(pred_map, split=split, runtime_sec=t_total, solver_name=f"cli_{solver_name}")
        print("\n" + format_evaluation_report(ev))
        summary["weighted_near_hit"] = ev["overall_weighted_near"]
        summary["unweighted_exact"] = ev["overall_unweighted_exact"]

    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--solver", choices=["inference", "physics", "alternative", "consensus"], default="inference")
    ap.add_argument("--split", choices=["dev", "test", "val_indep", "calib_indep", "val_ood"], default="dev")
    ap.add_argument("--out", type=str, default=None, help="Output CSV path")
    ap.add_argument("--workers", type=int, default=4, help="Parallel worker processes (max 4)")
    ap.add_argument("--decision-rule", choices=["eu_126", "eu_86", "map"], default="eu_126")
    ap.add_argument("--no-sigmas", action="store_true", help="Write 4-column CSV without sigma columns")
    ap.add_argument("--limit", type=int, default=None, help="Optional limit on number of spectra (smoke testing)")
    args = ap.parse_args()

    run_cli(
        solver_name=args.solver,
        split=args.split,
        out_path=args.out,
        workers=args.workers,
        decision_rule=args.decision_rule,
        include_sigmas=not args.no_sigmas,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
