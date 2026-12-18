"""CLI runner for benchmarking, calibrating, and generating submissions with CascadeInferenceSolver."""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.shared.data import (
    configure_environment,
    load_dev_answers,
    load_dev_split,
    load_test_split,
    write_submission_csv,
)
from src.shared.theory_cache import TheoryBank
from src.inference.solver import (
    CalibrationParams,
    CascadeInferenceSolver,
    choose_decision,
    compute_posterior_from_refined,
)

configure_environment(max_threads=4)
import numpy as np
from cascade_hunters.score import report, score


def evaluate_predictions(
    preds: dict[str, dict],
    answers: dict[str, dict],
    bank: TheoryBank,
    decision_rule: str = "expected_near_hit",
    calib: CalibrationParams | None = None,
) -> dict:
    """Score predictions (optionally re-deciding from stored refined lists with new calib/rule)."""
    sub = {}
    by_profile = collections.defaultdict(lambda: {"n": 0, "exact": 0, "near": 0, "in_shortlist": 0})
    failures = []
    times = []
    for pid, ans in answers.items():
        pr = preds[pid]
        times.append(pr["elapsed_s"])
        if calib is not None and "refined" in pr:
            probs = compute_posterior_from_refined(bank.n_theories, pr["refined"], calib.beta)
            dec = choose_decision(bank, probs, decision_rule=decision_rule, calib=calib)
            th, ep, w = dec["theta"], dec["eps"], dec["w0w1"]
            ts, es, ws = dec["theta_sigma"], dec["eps_sigma"], dec["w0w1_sigma"]
            pred_cas = bank.names[dec["q_idx"]]
        else:
            th, ep, w = pr["theta"], pr["eps"], pr["w0w1"]
            ts, es, ws = pr["theta_sigma"], pr["eps_sigma"], pr["w0w1_sigma"]
            pred_cas = pr["cascade"]

        sub[pid] = {
            "id": pid,
            "theta": th,
            "eps": ep,
            "w0w1": w,
            "theta_sigma": ts,
            "eps_sigma": es,
            "w0w1_sigma": ws,
        }
        dt = abs(th - float(ans["theta"]))
        de = abs(ep - float(ans["eps"]))
        same_w = abs(w - float(ans["w0w1"])) < 1e-6
        exact = int(dt < 1e-6 and de < 1e-6 and same_w)
        near = int(dt <= 0.021 and de <= 1.0001 and same_w)
        true_idx = bank.name_to_idx[ans["cascade"]]
        in_sl = int(true_idx in pr["shortlist"])

        prof = ans.get("profile", "unknown")
        by_profile[prof]["n"] += 1
        by_profile[prof]["exact"] += exact
        by_profile[prof]["near"] += near
        by_profile[prof]["in_shortlist"] += in_sl

        if not near:
            failures.append({
                "id": pid,
                "level": ans.get("level"),
                "profile": prof,
                "true_cascade": ans["cascade"],
                "pred_cascade": pred_cas,
                "in_shortlist": bool(in_sl),
                "dtheta": round(dt, 4),
                "deps": round(de, 4),
                "same_w": bool(same_w),
                "best_mse": pr["best_mse"],
                "best_r2": pr["best_r2"],
                "sym_corr": pr["sym_corr"],
                "best_params": pr["best_params"],
            })

    sc = score(sub, answers)
    n_tot = len(answers)
    n_sl = sum(v["in_shortlist"] for v in by_profile.values())
    return {
        "official_scores": sc,
        "official_report": report(sc),
        "shortlist_recall": f"{n_sl}/{n_tot}",
        "by_profile": dict(by_profile),
        "mean_s_per_spectrum": float(np.mean(times)) if times else 0.0,
        "failures": failures,
        "submission_rows": list(sub.values()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--weight_mode", choices=["uniform", "heteroscedastic"], default="uniform")
    ap.add_argument("--lambda_I", type=float, default=0.0)
    ap.add_argument("--emax", type=float, default=74.0)
    ap.add_argument("--top_k", type=int, default=16)
    ap.add_argument("--max_nm_iter", type=int, default=75)
    ap.add_argument("--decision_rule", choices=["expected_near_hit", "map"], default="expected_near_hit")
    ap.add_argument("--beta", type=float, default=22.0)
    ap.add_argument("--out_csv", type=str, default="")
    ap.add_argument("--out_json", type=str, default="")
    args = ap.parse_args()

    t0 = time.perf_counter()
    bank = TheoryBank()
    t_bank = time.perf_counter() - t0
    print(f"TheoryBank built in {t_bank:.2f}s ({bank.n_theories} cascades)")

    calib = CalibrationParams(beta=args.beta)
    solver = CascadeInferenceSolver(
        bank=bank,
        top_k=args.top_k,
        emax_refine=args.emax,
        weight_mode=args.weight_mode,
        lambda_I=args.lambda_I,
        max_nm_iter=args.max_nm_iter,
        decision_rule=args.decision_rule,
        calib=calib,
    )

    samples = load_dev_split() if args.split == "dev" else load_test_split()
    t1 = time.perf_counter()
    preds = solver.predict_dataset(samples, n_workers=args.workers)
    t_run = time.perf_counter() - t1
    print(f"Predicted {len(samples)} {args.split} spectra in {t_run:.2f}s ({t_run/len(samples):.3f}s wall/spec)")

    if args.split == "dev":
        ans = load_dev_answers()
        for rule in ("map", "expected_near_hit"):
            ev = evaluate_predictions(preds, ans, bank, decision_rule=rule, calib=calib)
            print(f"\n=== DEV ({rule}) ===")
            print(ev["official_report"])
            print("Shortlist recall:", ev["shortlist_recall"])
            print("By profile:", json.dumps(ev["by_profile"]))
            if rule == args.decision_rule:
                if args.out_csv:
                    write_submission_csv(ev["submission_rows"], args.out_csv, include_sigmas=True)
                    print(f"Wrote {args.out_csv}")
                if args.out_json:
                    ev_save = {k: v for k, v in ev.items() if k != "submission_rows"}
                    ev_save["wall_s"] = round(t_run, 3)
                    ev_save["bank_s"] = round(t_bank, 3)
                    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
                    Path(args.out_json).write_text(json.dumps(ev_save, indent=2) + "\n")
                    print(f"Wrote {args.out_json}")
    else:
        rows = [
            {
                "id": pid,
                "theta": pr["theta"],
                "eps": pr["eps"],
                "w0w1": pr["w0w1"],
                "theta_sigma": pr["theta_sigma"],
                "eps_sigma": pr["eps_sigma"],
                "w0w1_sigma": pr["w0w1_sigma"],
            }
            for pid, pr in sorted(preds.items())
        ]
        if args.out_csv:
            write_submission_csv(rows, args.out_csv, include_sigmas=True)
            print(f"Wrote {args.out_csv} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
