"""Calibrate on `calib_indep` and evaluate on `src/eval/` benchmarks (`val_indep`, `val_ood`, `dev`, `test`).

Strictly follows anti-leakage hygiene:
- Temperature `beta` and uncertainty quadrature floors are fitted ONLY on `calib_indep` (192 spectra).
- `val_indep` (288), `val_ood` (144), and `dev` (60) are strictly held-out evaluation splits.
- Outputs compact JSON refined candidate logs + schema-compliant CSVs + `(N, 86)` posterior matrices.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.eval import (
    evaluate_posteriors,
    evaluate_predictions,
    format_evaluation_report,
    load_benchmark_answers,
    load_benchmark_public,
    validate_submission_csv,
)
from src.shared.data import write_submission_csv
from src.shared.theory_cache import TheoryBank
from src.inference.refine import RefineCandidateResult
from src.inference.solver import (
    CalibrationParams,
    CascadeInferenceSolver,
    choose_decision,
    compute_posterior_from_refined,
    fit_temperature_and_floors,
)


def serialize_preds(preds: dict[str, dict]) -> dict[str, dict]:
    """Strip numpy arrays into compact JSON-serializable refined MSE summaries."""
    out = {}
    for pid, pr in sorted(preds.items()):
        out[pid] = {
            "id": pid,
            "elapsed_s": round(float(pr["elapsed_s"]), 4),
            "sym_corr": round(float(pr["sym_corr"]), 5),
            "best_mse": float(pr["best_mse"]),
            "best_r2": round(float(pr["best_r2"]), 5),
            "best_params": {k: round(float(v), 5) for k, v in pr["best_params"].items()},
            "shortlist": [int(i) for i in pr["shortlist"]],
            "refined": [
                {
                    "th_idx": int(r.th_idx),
                    "name": r.name,
                    "mse": float(r.mse),
                    "mse_didv": float(r.mse_didv),
                    "mse_current": float(r.mse_current),
                    "r2_didv": round(float(r.r2_didv), 5),
                }
                for r in pr["refined"]
            ],
        }
    return out


def deserialize_refined(saved: dict[str, dict]) -> dict[str, list[RefineCandidateResult]]:
    out = {}
    for pid, rec in saved.items():
        out[pid] = [
            RefineCandidateResult(
                th_idx=int(r["th_idx"]),
                name=str(r["name"]),
                mse=float(r["mse"]),
                mse_didv=float(r["mse_didv"]),
                mse_current=float(r["mse_current"]),
                r2_didv=float(r["r2_didv"]),
                params={},
            )
            for r in rec["refined"]
        ]
    return out


def build_posterior_matrix(
    bank: TheoryBank,
    ids: list[str],
    refined_map: dict[str, list[RefineCandidateResult]],
    beta: float,
) -> np.ndarray:
    P = np.zeros((len(ids), bank.n_theories), dtype=np.float64)
    for i, pid in enumerate(ids):
        P[i] = compute_posterior_from_refined(bank.n_theories, refined_map[pid], beta)
    return P


def rows_from_posteriors(
    bank: TheoryBank,
    ids: list[str],
    P: np.ndarray,
    decision_rule: str,
    calib: CalibrationParams,
) -> list[dict]:
    rows = []
    for i, pid in enumerate(ids):
        dec = choose_decision(bank, P[i], decision_rule=decision_rule, calib=calib)
        rows.append({
            "id": pid,
            "theta": dec["theta"],
            "eps": dec["eps"],
            "w0w1": dec["w0w1"],
            "theta_sigma": dec["theta_sigma"],
            "eps_sigma": dec["eps_sigma"],
            "w0w1_sigma": dec["w0w1_sigma"],
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["calib_indep", "val_indep", "val_ood", "dev", "test"], required=True)
    ap.add_argument("--tag", type=str, default="v1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--weight_mode", choices=["uniform", "heteroscedastic"], default="uniform")
    ap.add_argument("--lambda_I", type=float, default=0.0)
    ap.add_argument("--emax", type=float, default=74.0)
    ap.add_argument("--top_k", type=int, default=16)
    ap.add_argument("--max_nm_iter", type=int, default=75)
    ap.add_argument("--fit_calib", action="store_true", help="Fit beta & sigma floors on this split (ONLY use on calib_indep!)")
    ap.add_argument("--calib_json", type=str, default="work/inference/calibration.json")
    ap.add_argument("--decision_rule", choices=["map", "eu_86", "eu_126"], default="eu_126")
    ap.add_argument("--reuse_refined", action="store_true", help="Reload saved refined JSON instead of re-running inference")
    ap.add_argument("--out_dir", type=str, default="work/inference")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    refined_path = out_dir / f"{args.split}_{args.tag}_refined.json"

    t0 = time.perf_counter()
    bank = TheoryBank()
    t_bank = time.perf_counter() - t0
    print(f"TheoryBank built in {t_bank:.2f}s ({bank.n_theories} cascades)")

    samples_list = load_benchmark_public(args.split)
    ids = [s["id"] for s in samples_list]

    if args.reuse_refined and refined_path.exists():
        raw = json.loads(refined_path.read_text())
        wall_s = float(raw["wall_s"])
        saved_preds = raw["preds"]
        print(f"Loaded cached refined results from {refined_path} (orig wall_s={wall_s:.2f}s)")
    else:
        samples = {s["id"]: s for s in samples_list}
        solver = CascadeInferenceSolver(
            bank=bank,
            top_k=args.top_k,
            emax_refine=args.emax,
            weight_mode=args.weight_mode,
            lambda_I=args.lambda_I,
            max_nm_iter=args.max_nm_iter,
            decision_rule=args.decision_rule,
        )
        t1 = time.perf_counter()
        preds = solver.predict_dataset(samples, n_workers=args.workers)
        wall_s = time.perf_counter() - t1
        saved_preds = serialize_preds(preds)
        refined_path.write_text(json.dumps({
            "split": args.split,
            "tag": args.tag,
            "bank_s": round(t_bank, 3),
            "wall_s": round(wall_s, 3),
            "config": {
                "weight_mode": args.weight_mode,
                "lambda_I": args.lambda_I,
                "emax": args.emax,
                "top_k": args.top_k,
                "max_nm_iter": args.max_nm_iter,
            },
            "preds": saved_preds,
        }, indent=1))
        print(f"Ran {len(ids)} spectra on {args.split} in {wall_s:.2f}s ({wall_s/len(ids):.3f}s wall/spec) -> {refined_path}")

    refined_map = deserialize_refined(saved_preds)

    # Fit or load calibration
    calib_path = Path(args.calib_json)
    if args.fit_calib:
        if args.split != "calib_indep":
            raise ValueError("--fit_calib is strictly permitted ONLY on calib_indep!")
        ans = load_benchmark_answers(args.split)
        true_indices = [bank.name_to_idx[ans[pid]["cascade"]] for pid in ids]
        calib = fit_temperature_and_floors(
            bank=bank,
            refined_list=[refined_map[pid] for pid in ids],
            true_indices=true_indices,
            decision_rule=args.decision_rule,
            target_coverage=0.95,
        )
        calib_path.parent.mkdir(parents=True, exist_ok=True)
        calib_path.write_text(json.dumps({
            "fitted_on": args.split,
            "tag": args.tag,
            "decision_rule": args.decision_rule,
            "beta": calib.beta,
            "sigma_floor_theta": calib.sigma_floor_theta,
            "sigma_floor_eps": calib.sigma_floor_eps,
            "sigma_floor_w0w1": calib.sigma_floor_w0w1,
        }, indent=2) + "\n")
        print(f"Fitted calibration on calib_indep -> {calib_path}: {calib}")
    elif calib_path.exists():
        cd = json.loads(calib_path.read_text())
        calib = CalibrationParams(
            beta=float(cd["beta"]),
            sigma_floor_theta=float(cd["sigma_floor_theta"]),
            sigma_floor_eps=float(cd["sigma_floor_eps"]),
            sigma_floor_w0w1=float(cd["sigma_floor_w0w1"]),
        )
        print(f"Loaded calibration from {calib_path}: {calib}")
    else:
        calib = CalibrationParams()
        print(f"Using default calibration: {calib}")

    # Build calibrated posterior matrix (N, 86)
    P = build_posterior_matrix(bank, ids, refined_map, calib.beta)
    np.savez_compressed(
        out_dir / f"{args.split}_{args.tag}_posteriors.npz",
        ids=np.array(ids),
        cascade_names=np.array(bank.names),
        probs=P.astype(np.float32),
    )

    # Write CSV for chosen decision rule
    rows = rows_from_posteriors(bank, ids, P, args.decision_rule, calib)
    csv_path = out_dir / f"{args.split}_{args.tag}_{args.decision_rule}.csv"
    write_submission_csv(rows, csv_path, include_sigmas=True)

    if args.split == "test":
        chk = validate_submission_csv(csv_path, split="test")
        print("Test CSV validation:", json.dumps(chk, indent=2))
        return

    # Shortlist recall diagnostic + full verifier evaluation
    ans = load_benchmark_answers(args.split)
    n_sl = sum(
        1 for pid in ids
        if bank.name_to_idx[ans[pid]["cascade"]] in saved_preds[pid]["shortlist"]
    )
    print(f"\nShortlist recall on {args.split}: {n_sl}/{len(ids)} ({100.0*n_sl/len(ids):.2f}%)")

    # Compare MAP vs eu_86 vs eu_126 via verifier's evaluate_posteriors
    post_res = evaluate_posteriors(P, bank.names, ids, split=args.split)
    print("\n--- Posterior & Decision Rule Comparison (src/eval/evaluate_posteriors) ---")
    print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in post_res.items()}, indent=2))

    # Full official report for chosen decision rule CSV
    eval_res = evaluate_predictions(
        csv_path,
        split=args.split,
        runtime_sec=wall_s,
        solver_name=f"inference_{args.tag}_{args.decision_rule}",
    )
    print("\n" + format_evaluation_report(eval_res))
    eval_json = out_dir / f"{args.split}_{args.tag}_{args.decision_rule}_eval.json"
    eval_json.write_text(json.dumps(eval_res, indent=2) + "\n")
    print(f"Saved eval report -> {eval_json}")


if __name__ == "__main__":
    main()
