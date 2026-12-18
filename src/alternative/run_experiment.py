"""Train, calibrate, ablate, and evaluate the Direction B & C Amortized SBI Solver.

Usage:
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
    CASCADE_HUNTERS_DATA=data/cascade-hunters \
    .venv/bin/python -m src.alternative.run_experiment --n-train 120 --n-calib 24 --workers 4
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
UPSTREAM_SRC = REPO_ROOT / "upstream" / "cascade-hunters" / "src"
if str(UPSTREAM_SRC) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_SRC))

DEFAULT_DATA = REPO_ROOT / "data" / "cascade-hunters"
if "CASCADE_HUNTERS_DATA" not in os.environ and DEFAULT_DATA.exists():
    os.environ["CASCADE_HUNTERS_DATA"] = str(DEFAULT_DATA)

from cascade_hunters.io import theory_index
from src.alternative.canonicalize import canonicalize_spectrum
from src.alternative.decision import calibration_metrics
from src.alternative.features import extract_all_views
from src.alternative.pipeline import AlternativeSBISolver
from src.alternative.simulate import (
    ALT_CALIB_SEED_BASE,
    ALT_CALIB_STRESS_SEED_BASE,
    ALT_TRAIN_SEED_BASE,
    generate_corpus,
)


def _extract_split_features(samples: List[Dict]) -> Tuple[Dict[str, np.ndarray], float]:
    t0 = time.perf_counter()
    strict_l, ps_l, pn_l, pc_l, ts_l, tn_l, tc_l, q_l = [], [], [], [], [], [], [], []
    for s in samples:
        cr = canonicalize_spectrum(s["bias"], s["gate"], s["didv"], s.get("current"))
        v = extract_all_views(cr)
        strict_l.append(v["strict_inv"])
        ps_l.append(v["physics_span"])
        pn_l.append(v["physics_nom"])
        pc_l.append(v["physics_core"])
        ts_l.append(v["tensor_span"])
        tn_l.append(v["tensor_nom"])
        tc_l.append(v["tensor_core"])
        q_l.append(v["quality"])
    dt = time.perf_counter() - t0
    feats = dict(
        strict_inv=np.stack(strict_l, axis=0),
        physics_span=np.stack(ps_l, axis=0),
        physics_nom=np.stack(pn_l, axis=0),
        physics_core=np.stack(pc_l, axis=0),
        tensor_span=np.stack(ts_l, axis=0),
        tensor_nom=np.stack(tn_l, axis=0),
        tensor_core=np.stack(tc_l, axis=0),
        quality=np.stack(q_l, axis=0),
    )
    return feats, dt


def _write_preds_csv(path: Path, ids: List[str], decs: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["id", "theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for pid, d in zip(ids, decs):
            w.writerow(
                dict(
                    id=pid,
                    theta=f"{d['theta']:.2f}",
                    eps=f"{d['eps']:.0f}",
                    w0w1=f"{d['w0w1']:.1f}",
                    theta_sigma=f"{d['theta_sigma']:.4f}",
                    eps_sigma=f"{d['eps_sigma']:.4f}",
                    w0w1_sigma=f"{d['w0w1_sigma']:.4f}",
                )
            )


def evaluate_on_split(
    solver: AlternativeSBISolver,
    split: str,
    out_dir: Path,
    model_names: List[str],
    tag: str = "",
) -> Optional[Dict]:
    from src.eval.evaluate import evaluate_predictions, format_evaluation_report, load_benchmark_public

    try:
        samples = load_benchmark_public(split)
    except FileNotFoundError:
        print(f"[alt] Split '{split}' not yet generated; skipping.")
        return None

    ids = [s["id"] for s in samples]
    feats, feat_sec = _extract_split_features(samples)
    print(f"\n=== Split: {split} (n={len(samples)}, canonicalize+features={feat_sec:.2f}s, {1e3*feat_sec/len(samples):.1f} ms/spec) ===")

    # Load ground truth cascade indices strictly for probabilistic NLL/ECE diagnostics (post-prediction)
    from src.eval.evaluate import evaluate_posteriors, load_benchmark_answers
    ans_map = load_benchmark_answers(split)
    cascade_names = [r["name"] for r in solver.theory_rows]
    name_to_idx = {n: i for i, n in enumerate(cascade_names)}
    y_true = np.array([name_to_idx[ans_map[pid]["cascade"]] for pid in ids], dtype=np.int64)

    split_report = dict(split=split, n=len(samples), feat_sec=round(feat_sec, 3), models={})
    for m_name in model_names:
        rules = ("map", "bayes", "bayes126_hybrid", "bayes126_pure") if m_name == "ensemble" else ("map", "bayes")
        for rule in rules:
            t0 = time.perf_counter()
            probs, decs = solver.predict_batch_features(feats, model_name=m_name, rule=rule)
            inf_sec = time.perf_counter() - t0
            total_sec = feat_sec + inf_sec

            pred_dict = {
                pid: dict(
                    id=pid,
                    theta=d["theta"],
                    eps=d["eps"],
                    w0w1=d["w0w1"],
                    theta_sigma=d["theta_sigma"],
                    eps_sigma=d["eps_sigma"],
                    w0w1_sigma=d["w0w1_sigma"],
                )
                for pid, d in zip(ids, decs)
            }
            ev = evaluate_predictions(pred_dict, split=split, runtime_sec=total_sec, solver_name=f"alt:{m_name}:{rule}")
            cm = calibration_metrics(probs, y_true, solver.theory_rows, decisions=decs)

            key = f"{m_name}__{rule}"
            pvb = ev.get("paired_vs_baseline") or {}
            split_report["models"][key] = dict(
                overall_weighted_near=ev["overall_weighted_near"],
                unweighted_near=ev["overall_unweighted_near"],
                exact=ev["overall_unweighted_exact"],
                by_level={k: dict(exact=v["exact"], near=v["near"], cover2s=v["coverage_2sigma"]) for k, v in ev["by_level"].items()},
                by_profile={k: dict(exact=v["exact"], near=v["near"], n=v["n"]) for k, v in ev["by_profile"].items()},
                paired_vs_baseline=pvb,
                cal_metrics=cm,
                runtime_sec=round(total_sec, 3),
                ms_per_spec=round(1e3 * total_sec / len(samples), 2),
            )
            ov = ev["overall_weighted_near"]
            ex = ev["overall_unweighted_exact"]
            nr = ev["overall_unweighted_near"]
            wl = f"+{pvb.get('near_wins', pvb.get('wins_near', 0))}/-{pvb.get('near_losses', pvb.get('losses_near', 0))}" if pvb else ""
            print(
                f"  {key:28s} | wt_near={ov:.4f} exact={ex:.4f} near={nr:.4f} "
                f"| NLL={cm['nll']:.3f} ECE={cm['ece_top1']:.3f} cov2s={cm['cover2s']:.3f} "
                f"s_th={cm['mean_theta_sigma']:.4f} s_ep={cm['mean_eps_sigma']:.3f} "
                f"H_auroc={cm['entropy_auroc_near_err']:.3f} | vsB {wl}"
            )
            if m_name == "ensemble" and rule == "bayes":
                _write_preds_csv(out_dir / f"preds_{split}{tag}_ensemble_bayes.csv", ids, decs)
                post_ev = evaluate_posteriors(probs, cascade_names, ids, split=split)
                split_report["ensemble_posterior_eval"] = post_ev
                print(format_evaluation_report(ev))
                print(f"  [posterior-eval {split}] {json.dumps(post_ev, default=str)[:450]}")
            elif m_name == "ensemble" and rule in ("map", "bayes126_hybrid"):
                _write_preds_csv(out_dir / f"preds_{split}{tag}_ensemble_{rule}.csv", ids, decs)
    return split_report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=160, help="Simulations per class for training")
    ap.add_argument("--n-calib", type=int, default=20, help="Nominal simulations per class for calibration")
    ap.add_argument("--n-calib-stress", type=int, default=10, help="Stress/partial-window calib simulations per class")
    ap.add_argument("--workers", type=int, default=4, help="Worker processes (<= 4-6)")
    ap.add_argument("--tag", type=str, default="_v2", help="Output filename tag")
    ap.add_argument("--out-dir", type=str, default="work/alternative", help="Output directory")
    ap.add_argument("--load", type=str, default="", help="Skip training and load existing .pkl")
    args = ap.parse_args()

    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = theory_index()

    if args.load:
        solver = AlternativeSBISolver.load(Path(args.load))
        print(f"[alt] Loaded solver from {args.load}")
        summary = dict(loaded_from=args.load, train_summary=solver.train_summary)
    else:
        print(
            f"[alt] Simulating fresh-seed SBI corpora (n_train={args.n_train}x{len(rows)}={args.n_train*len(rows)}, "
            f"n_calib={args.n_calib}x{len(rows)} + stress {args.n_calib_stress}x{len(rows)}, workers={args.workers})..."
        )
        t0 = time.perf_counter()
        train_data = generate_corpus("train", n_per_class=args.n_train, base_seed=ALT_TRAIN_SEED_BASE, n_workers=args.workers, n_classes=len(rows))
        t_tr = time.perf_counter() - t0
        t1 = time.perf_counter()
        calib_nom = generate_corpus("calib", n_per_class=args.n_calib, base_seed=ALT_CALIB_SEED_BASE, n_workers=args.workers, n_classes=len(rows))
        if args.n_calib_stress > 0:
            calib_str = generate_corpus("calib_stress", n_per_class=args.n_calib_stress, base_seed=ALT_CALIB_STRESS_SEED_BASE, n_workers=args.workers, n_classes=len(rows))
            calib_data = {k: np.concatenate([calib_nom[k], calib_str[k]], axis=0) for k in calib_nom}
        else:
            calib_data = calib_nom
        t_ca = time.perf_counter() - t1

        # Summarize model-free self-canonicalization recovery on fresh nominal calib split
        cd = calib_nom["canon_diag"]
        canon_summary = dict(
            v_cnp_mae=round(float(np.mean(np.abs(cd[:, 0]))), 4),
            v_cnp_p90=round(float(np.percentile(np.abs(cd[:, 0]), 90)), 4),
            beta_mae=round(float(np.mean(np.abs(cd[:, 1]))), 6),
            dE0_mae=round(float(np.mean(np.abs(cd[:, 2]))), 4),
            dv_span_mae=round(float(np.mean(np.abs(cd[:, 4]))), 4),
            sym_corr_med=round(float(np.median(cd[:, 5])), 4),
            sym_corr_min=round(float(np.min(cd[:, 5])), 4),
            radon_sharp_med=round(float(np.median(cd[:, 7])), 3),
        )
        print(f"[alt] Simulation done: train {t_tr:.1f}s, calib {t_ca:.1f}s | nominal calib canon summary: {canon_summary}")

        solver = AlternativeSBISolver(rows)
        calib_reports = solver.fit_and_calibrate(train_data, calib_data, verbose=True)

        ckpt_path = out_dir / f"sbi_solver{args.tag}.pkl"
        solver.save(ckpt_path)
        size_mb = ckpt_path.stat().st_size / (1024 * 1024)
        print(f"[alt] Saved solver checkpoint to {ckpt_path} ({size_mb:.2f} MB)")

        summary = dict(
            n_train_per_class=args.n_train,
            n_calib_per_class=args.n_calib,
            n_calib_stress_per_class=args.n_calib_stress,
            train_seed_base=ALT_TRAIN_SEED_BASE,
            calib_seed_base=ALT_CALIB_SEED_BASE,
            calib_stress_seed_base=ALT_CALIB_STRESS_SEED_BASE,
            sim_train_sec=round(t_tr, 2),
            sim_calib_sec=round(t_ca, 2),
            ckpt_mb=round(size_mb, 2),
            canon_summary=canon_summary,
            calib_reports=calib_reports,
        )

    model_names = [
        "strict_inv_rff",
        "physics_inv_mlp",
        "subspace_sbi_span",
        "subspace_sbi_nom",
        "subspace_sbi_core",
        "neural_sbi_span",
        "neural_sbi_nom",
        "neural_sbi_core",
        "ensemble",
    ]
    eval_results = {}
    for split in ("dev", "val_indep", "val_ood"):
        r = evaluate_on_split(solver, split, out_dir, model_names, tag=args.tag)
        if r is not None:
            eval_results[split] = r

    summary["evaluations"] = eval_results
    rep_path = out_dir / f"report{args.tag}.json"
    rep_path.write_text(json.dumps(summary, indent=2))
    print(f"\n[alt] Wrote full report to {rep_path}")


if __name__ == "__main__":
    main()
