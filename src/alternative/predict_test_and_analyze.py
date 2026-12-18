"""Generate validated 240-row test predictions, degeneracy diagnostics, real-STM sanity check,
and cross-paradigm agreement / complementarity analysis for Direction B & C SBI solver.

Usage:
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
    CASCADE_HUNTERS_DATA=data/cascade-hunters \
    .venv/bin/python -m src.alternative.predict_test_and_analyze --ckpt work/alternative/sbi_solver_v2.pkl
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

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

import cascade_hunters as ch
from src.alternative.canonicalize import canonicalize_spectrum
from src.alternative.features import extract_all_views
from src.alternative.pipeline import AlternativeSBISolver
from src.eval.evaluate import load_benchmark_public, validate_submission_csv


def _write_csv(path: Path, ids: List[str], decs: List[Dict]) -> None:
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


def run_test_predictions(solver: AlternativeSBISolver, out_dir: Path, tag: str) -> Dict:
    samples = load_benchmark_public("test")
    ids = [s["id"] for s in samples]
    t0 = time.perf_counter()
    strict_l, ps_l, pn_l, pc_l, ts_l, tn_l, tc_l, q_l = [], [], [], [], [], [], [], []
    sym_corrs, sym_resids, edges_full = [], [], []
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
        sym_corrs.append(cr.sym_corr)
        sym_resids.append(cr.sym_resid)
        edges_full.append(cr.edges_look_full)
    feat_sec = time.perf_counter() - t0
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

    out_summary = dict(
        n_test=len(samples),
        feat_sec=round(feat_sec, 3),
        ms_per_spec=round(1e3 * feat_sec / len(samples), 2),
        sym_corr_min=round(float(np.min(sym_corrs)), 4),
        sym_corr_med=round(float(np.median(sym_corrs)), 4),
        sym_corr_p10=round(float(np.percentile(sym_corrs, 10)), 4),
        rules={},
    )

    probs_ens = None
    for rule in ("map", "bayes", "bayes126_hybrid"):
        t1 = time.perf_counter()
        probs, decs = solver.predict_batch_features(feats, model_name="ensemble", rule=rule)
        inf_sec = time.perf_counter() - t1
        if probs_ens is None:
            probs_ens = probs
        csv_path = out_dir / f"test_preds{tag}_{rule}.csv"
        _write_csv(csv_path, ids, decs)
        chk = validate_submission_csv(csv_path, split="test")

        p_ex = np.array([d["p_exact"] for d in decs])
        u_nr = np.array([d["u_near"] for d in decs])
        neff = np.array([d["n_eff"] for d in decs])
        n_deg = int(np.sum([d["degenerate"] for d in decs]))
        n_bridge = int(np.sum([not d.get("on_grid86", True) for d in decs]))

        # Flag most uncertain / degenerate test spectra for scientific transparency
        unc_idx = np.argsort(u_nr)[:8]
        unc_list = [
            dict(
                id=ids[i],
                level=samples[i]["meta"].get("level"),
                pred=decs[i]["cascade"],
                p_exact=round(float(p_ex[i]), 4),
                u_near=round(float(u_nr[i]), 4),
                n_eff=round(float(neff[i]), 2),
                sym_corr=round(float(sym_corrs[i]), 4),
                top3=[(n, round(p, 4)) for n, p in decs[i]["top3"]],
            )
            for i in unc_idx
        ]
        out_summary["rules"][rule] = dict(
            csv=str(csv_path),
            valid=chk["valid"],
            errors=chk["errors"],
            inf_sec=round(inf_sec, 3),
            mean_p_exact=round(float(np.mean(p_ex)), 4),
            mean_u_near=round(float(np.mean(u_nr)), 4),
            min_u_near=round(float(np.min(u_nr)), 4),
            mean_n_eff=round(float(np.mean(neff)), 3),
            n_degenerate=n_deg,
            n_off86_bridges=n_bridge,
            most_uncertain=unc_list,
        )
        print(
            f"[test] {rule:16s} | valid={chk['valid']} | mean_p_exact={np.mean(p_ex):.4f} "
            f"mean_u_near={np.mean(u_nr):.4f} min_u_near={np.min(u_nr):.4f} "
            f"mean_Neff={np.mean(neff):.3f} n_deg={n_deg} bridges={n_bridge}"
        )

    # Save compact test posterior matrix (240 x 86 float32 = 82 KB) for swarm ensembling / auditing
    np.savez_compressed(
        out_dir / f"test_posteriors{tag}.npz",
        ids=np.array(ids),
        cascades=np.array([r["name"] for r in solver.theory_rows]),
        probs=probs_ens.astype(np.float32),
    )

    # Test current=None robustness on dev AND val_indep (strictly verifying zero current_noise=0 reliance!)
    for split in ("dev", "val_indep"):
        sp_samples = load_benchmark_public(split)
        sp_ids = [s["id"] for s in sp_samples]
        decs_nc = []
        for s in sp_samples:
            decs_nc.append(
                solver.predict_one(s["bias"], s["gate"], s["didv"], current=None, model_name="ensemble", rule="bayes")
            )
        from src.eval.evaluate import evaluate_predictions
        pred_nc = {
            pid: dict(id=pid, theta=d["theta"], eps=d["eps"], w0w1=d["w0w1"],
                      theta_sigma=d["theta_sigma"], eps_sigma=d["eps_sigma"], w0w1_sigma=d["w0w1_sigma"])
            for pid, d in zip(sp_ids, decs_nc)
        }
        ev_nc = evaluate_predictions(pred_nc, split=split, solver_name=f"alt{tag}_no_current")
        out_summary[f"{split}_no_current"] = dict(
            weighted_near=ev_nc["overall_weighted_near"],
            unweighted_near=ev_nc["overall_unweighted_near"],
            exact=ev_nc["overall_unweighted_exact"],
        )
        print(
            f"[no-current check {split:9s}] wt_near={ev_nc['overall_weighted_near']:.4f} "
            f"exact={ev_nc['overall_unweighted_exact']:.4f}"
        )
    return out_summary


def run_real_stm_sanity(solver: AlternativeSBISolver) -> Dict:
    """Strictly blind SBI posterior sanity check on Wong 2020 & Oh 2021 real STM panels."""
    panels = [
        ("wong2020", "fig1c_low_res"),
        ("wong2020", "fig1c_high_res"),
        ("oh2021", "fig1c"),
        ("oh2021", "fig1d"),
    ]
    out = {}
    for ds, pan in panels:
        try:
            e = ch.load_experiment(ds, pan)
            cur = e.get("current")
            d = solver.predict_one(e["bias"], e["gate"], e["didv"], current=cur, model_name="ensemble", rule="bayes")
            out[f"{ds}/{pan}"] = dict(
                has_current=(cur is not None),
                shape=list(e["didv"].shape),
                sym_corr=round(float(d["sym_corr"]), 4),
                sym_resid=round(float(d["sym_resid"]), 4),
                pred_theta=d["theta"],
                pred_eps=d["eps"],
                pred_w0w1=d["w0w1"],
                theta_sigma=round(d["theta_sigma"], 4),
                eps_sigma=round(d["eps_sigma"], 3),
                p_exact=round(d["p_exact"], 4),
                u_near=round(d["u_near"], 4),
                n_eff=round(d["n_eff"], 2),
                top3=[(n, round(p, 3)) for n, p in d["top3"]],
            )
            print(
                f"[real-blind] {ds}/{pan:14s} | sym={d['sym_corr']:.3f} | "
                f"th={d['theta']:.2f}+-{d['theta_sigma']:.3f} eps={d['eps']:.0f}+-{d['eps_sigma']:.2f} "
                f"w={d['w0w1']:.1f} | Neff={d['n_eff']:.2f} top3={out[f'{ds}/{pan}']['top3']}"
            )
        except Exception as exc:
            out[f"{ds}/{pan}"] = dict(error=str(exc))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--tag", type=str, default="_v2")
    ap.add_argument("--out-dir", type=str, default="work/alternative")
    args = ap.parse_args()

    out_dir = REPO_ROOT / args.out_dir
    solver = AlternativeSBISolver.load(Path(args.ckpt))
    test_summary = run_test_predictions(solver, out_dir, args.tag)
    real_summary = run_real_stm_sanity(solver)
    full = dict(ckpt=args.ckpt, test=test_summary, real_stm_blind=real_summary)
    out_path = out_dir / f"test_and_diagnostics{args.tag}.json"
    out_path.write_text(json.dumps(full, indent=2))
    print(f"[alt] Wrote test & diagnostic summary to {out_path}")


if __name__ == "__main__":
    main()
