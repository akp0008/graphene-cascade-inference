"""Direction C & Physical Identifiability Boundary Stress Study.

Probes far beyond the nominal `hard = 2x` regime (into 3.5x-6.5x broadening/noise and
severe 40%-window truncation where adjacent TBG theories genuinely merge and become
physically near-degenerate) using strictly fresh documented seeds (`2026_900_000+`).

Quantifies:
  1. Exact physical identifiability threshold vs effective energy broadening sigma_eff;
  2. Transparent Exact-Hit vs Near-Hit Pareto frontier across Direction C decision rules:
       MAP vs EU-86 vs EU-126-hybrid (odd-eps bridge, lambda=0.08) vs EU-126-pure (lambda=1e-3);
  3. Calibration quality (NLL, ECE, Joint 2-sigma coverage, sharpness, Entropy Error-AUROC);
  4. Physical degeneracy atlas: high-eps (8-10) vs low-eps (4-6) entropy & top confused pairs.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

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
from src.alternative.decision import (
    build_near_hit_matrix,
    calibration_metrics,
    decide_bayes_126,
    decide_bayes_near_hit,
    decide_map,
    fit_temperature_scaling,
)
from src.alternative.features import extract_all_views
from src.alternative.pipeline import AlternativeSBISolver

STRESS_SEED_BASE = 2026_900_000

_WCAS = None
_WGRID = None


def _init_w(data_dir_str: str) -> None:
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    os.environ["CASCADE_HUNTERS_DATA"] = data_dir_str
    from cascade_hunters.forward import Grid
    from cascade_hunters.io import load_theory, theory_index
    global _WCAS, _WGRID
    rows = theory_index()
    _WCAS = [load_theory(r["name"], mirror=True) for r in rows]
    _WGRID = Grid.like("wong2020-low")


def _sim_stress_chunk(task: Tuple[str, int, List[Tuple[int, int]]]) -> Dict[str, np.ndarray]:
    from cascade_hunters.forward import PROFILES, make_pseudo, params_for

    regime, seed_base, specs = task
    n = len(specs)
    ys = np.empty(n, dtype=np.int64)
    strict_l, ps_l, pn_l, pc_l, ts_l, tn_l, tc_l, q_l = [], [], [], [], [], [], [], []
    sigma_effs = np.empty(n, dtype=np.float32)

    for k, (idx_g, cls_idx) in enumerate(specs):
        rng = np.random.default_rng(seed_base + idx_g)
        crop_lo, crop_hi, bias_lim = 0.0, 0.0, 75.0
        if regime == "S1_mixed_3.5x":
            p = params_for(PROFILES["mixed"], 3.5, rng, jitter=(0.8, 1.2))
            p["r_cf"] = float(rng.uniform(0.15, 0.55))
            p["current_noise"] = float(rng.uniform(0.005, 0.015))
        elif regime == "S2_broad_5x":
            p = params_for(PROFILES["mixed"], 2.5, rng, jitter=(0.8, 1.2))
            p["T_exp"] = float(rng.uniform(10.0, 16.0))
            p["V_mod"] = float(rng.uniform(4.5, 7.5))
            p["sigma_E"] = float(rng.uniform(3.5, 6.0))
            p["sigma_nu"] = float(rng.uniform(0.08, 0.16))
            p["r_cf"] = float(rng.uniform(0.20, 0.65))
            p["noise_white"] = float(rng.uniform(0.08, 0.15))
            p["noise_floor"] = float(rng.uniform(0.03, 0.06))
            p["current_noise"] = float(rng.uniform(0.008, 0.020))
        elif regime == "S3_extreme_degen":
            p = params_for(PROFILES["mixed"], 2.5, rng, jitter=(0.8, 1.2))
            p["T_exp"] = float(rng.uniform(14.0, 24.0))
            p["V_mod"] = float(rng.uniform(6.5, 11.0))
            p["sigma_E"] = float(rng.uniform(5.5, 9.0))
            p["sigma_nu"] = float(rng.uniform(0.12, 0.22))
            p["r_cf"] = float(rng.uniform(0.25, 0.75))
            p["noise_white"] = float(rng.uniform(0.14, 0.25))
            p["noise_floor"] = float(rng.uniform(0.05, 0.10))
            p["noise_pink"] = float(rng.uniform(0.03, 0.07))
            p["current_noise"] = float(rng.uniform(0.015, 0.030))
        elif regime == "S4_severe_trunc":
            p = params_for(PROFILES["mixed"], 2.5, rng, jitter=(0.8, 1.2))
            p["r_cf"] = float(rng.uniform(0.15, 0.50))
            p["current_noise"] = float(rng.uniform(0.005, 0.015))
            crop_lo = float(rng.uniform(0.25, 0.34))
            crop_hi = float(rng.uniform(0.25, 0.34))
            bias_lim = float(rng.uniform(38.0, 44.0))
        else:
            raise ValueError(regime)

        kb = 0.08617333
        sig_eff = float(np.sqrt((np.pi**2 / 3.0) * (kb * p["T_exp"])**2 + 0.25 * p["V_mod"]**2 + p["sigma_E"]**2))
        sigma_effs[k] = sig_eff

        pe = make_pseudo(_WCAS[cls_idx], p, _WGRID, rng, max_nu_gap=0.151)
        bias, gate, didv, current = pe["bias"], pe["gate"], pe["didv"], pe["current"]
        if crop_lo > 0.0 or crop_hi > 0.0:
            ng = len(gate)
            cl, ch_ = int(round(crop_lo * ng)), int(round(crop_hi * ng))
            if ng - cl - ch_ >= 20:
                gate = gate[cl : ng - ch_]
                didv = didv[:, cl : ng - ch_]
                current = current[:, cl : ng - ch_]
        if bias_lim < 74.0:
            bsel = np.abs(bias) <= bias_lim
            bias, didv, current = bias[bsel], didv[bsel, :], current[bsel, :]

        cr = canonicalize_spectrum(bias, gate, didv, current)
        v = extract_all_views(cr)
        ys[k] = cls_idx
        strict_l.append(v["strict_inv"])
        ps_l.append(v["physics_span"])
        pn_l.append(v["physics_nom"])
        pc_l.append(v["physics_core"])
        ts_l.append(v["tensor_span"])
        tn_l.append(v["tensor_nom"])
        tc_l.append(v["tensor_core"])
        q_l.append(v["quality"])

    return dict(
        y=ys,
        sigma_eff=sigma_effs,
        strict_inv=np.stack(strict_l, axis=0),
        physics_span=np.stack(ps_l, axis=0),
        physics_nom=np.stack(pn_l, axis=0),
        physics_core=np.stack(pc_l, axis=0),
        tensor_span=np.stack(ts_l, axis=0),
        tensor_nom=np.stack(tn_l, axis=0),
        tensor_core=np.stack(tc_l, axis=0),
        quality=np.stack(q_l, axis=0),
    )


def main() -> None:
    out_dir = REPO_ROOT / "work" / "alternative"
    solver = AlternativeSBISolver.load(out_dir / "sbi_solver_v2.pkl")
    rows = solver.theory_rows
    C = len(rows)
    H = build_near_hit_matrix(rows)
    data_dir_str = os.environ["CASCADE_HUNTERS_DATA"]

    regimes = [
        ("S1_mixed_3.5x", STRESS_SEED_BASE + 10_000, 4),
        ("S2_broad_5x", STRESS_SEED_BASE + 20_000, 4),
        ("S3_extreme_degen", STRESS_SEED_BASE + 30_000, 5),
        ("S4_severe_trunc", STRESS_SEED_BASE + 40_000, 4),
    ]

    report = {}
    with ProcessPoolExecutor(max_workers=4, initializer=_init_w, initargs=(data_dir_str,)) as ex:
        for reg_name, sbase, n_rep in regimes:
            specs = [(c * n_rep + r, c) for c in range(C) for r in range(n_rep)]
            chunks = [specs[i::16] for i in range(16) if specs[i::16]]
            parts = list(ex.map(_sim_stress_chunk, [(reg_name, sbase, ch) for ch in chunks]))
            data = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}
            y = data["y"]

            probs_raw, _ = solver.predict_batch_features(data, model_name="ensemble", rule="map")
            # Evaluate Direction C rules directly on solver's calibrated posteriors (ZERO retuning!)
            rules = {
                "MAP": decide_map(probs_raw, rows, H=H, sigma_scale=solver.ensemble_sigma_scale),
                "EU_86": decide_bayes_near_hit(probs_raw, rows, H=H, exact_tiebreak=1e-3, sigma_scale=solver.ensemble_sigma_scale),
                "EU_126_hyb08": decide_bayes_126(probs_raw, rows, exact_tiebreak=0.08, sigma_scale=solver.ensemble_sigma_scale),
                "EU_126_pure": decide_bayes_126(probs_raw, rows, exact_tiebreak=1e-3, sigma_scale=solver.ensemble_sigma_scale),
            }
            print(f"\n=== Extreme Stress Regime: {reg_name} (n={len(y)}, mean sigma_eff={data['sigma_eff'].mean():.2f} meV) ===")
            reg_out = dict(n=len(y), mean_sigma_eff=round(float(data["sigma_eff"].mean()), 2), rules={})
            for rname, decs in rules.items():
                cm = calibration_metrics(probs_raw, y, rows, decisions=decs)
                n_br = int(sum(1 for d in decs if not d.get("on_grid86", True)))
                reg_out["rules"][rname] = dict(
                    exact=round(cm["exact"], 4),
                    near=round(cm["near"], 4),
                    mean_dtheta=round(cm["mean_dtheta"], 4),
                    mean_deps=round(cm["mean_deps"], 3),
                    nll=round(cm["nll"], 3),
                    ece=round(cm["ece_top1"], 4),
                    cover2s=round(cm["cover2s"], 4),
                    mean_sig_th=round(cm["mean_theta_sigma"], 4),
                    mean_sig_ep=round(cm["mean_eps_sigma"], 3),
                    mean_entropy=round(cm["mean_entropy"], 3),
                    entropy_auroc_near_err=round(cm["entropy_auroc_near_err"], 4) if np.isfinite(cm["entropy_auroc_near_err"]) else None,
                    n_bridges=n_br,
                )
                print(
                    f"  {rname:14s} | exact={cm['exact']:.4f} near={cm['near']:.4f} "
                    f"| dth={cm['mean_dtheta']:.4f} dep={cm['mean_deps']:.3f} "
                    f"| NLL={cm['nll']:.3f} cov2s={cm['cover2s']:.3f} H_auroc={cm['entropy_auroc_near_err']:.3f} bridges={n_br}"
                )

            # Physical degeneracy breakdown by eps regime & w0/w1 on this stress set
            eps_arr = np.array([float(rows[yi]["eps"]) for yi in y])
            ent_arr = np.array([d["entropy"] for d in rules["MAP"]])
            map_near = np.array([
                int(abs(d["theta"] - rows[yi]["theta"]) <= 0.021 and abs(d["eps"] - rows[yi]["eps"]) <= 1.0001 and abs(d["w0w1"] - rows[yi]["w0w1"]) < 1e-6)
                for d, yi in zip(rules["MAP"], y)
            ])
            eu_near = np.array([
                int(abs(d["theta"] - rows[yi]["theta"]) <= 0.021 and abs(d["eps"] - rows[yi]["eps"]) <= 1.0001 and abs(d["w0w1"] - rows[yi]["w0w1"]) < 1e-6)
                for d, yi in zip(rules["EU_126_pure"], y)
            ])
            low_e = eps_arr <= 6
            hi_e = eps_arr >= 8
            reg_out["degeneracy_by_eps"] = dict(
                low_eps_4_6=dict(n=int(low_e.sum()), map_near=round(float(map_near[low_e].mean()), 4), eu126_near=round(float(eu_near[low_e].mean()), 4), mean_H=round(float(ent_arr[low_e].mean()), 3)),
                high_eps_8_10=dict(n=int(hi_e.sum()), map_near=round(float(map_near[hi_e].mean()), 4), eu126_near=round(float(eu_near[hi_e].mean()), 4), mean_H=round(float(ent_arr[hi_e].mean()), 3)),
            )
            print(f"  Degeneracy eps<=6 vs eps>=8: {reg_out['degeneracy_by_eps']}")

            # Top confused theory pairs on extreme regime
            if reg_name == "S3_extreme_degen":
                pair_mass: Dict[Tuple[str, str], float] = {}
                for n_i, yi in enumerate(y):
                    p = probs_raw[n_i]
                    p_copy = p.copy()
                    p_copy[yi] = 0.0
                    j = int(np.argmax(p_copy))
                    if p_copy[j] > 0.15:
                        k_pair = tuple(sorted([rows[yi]["name"], rows[j]["name"]]))
                        pair_mass[k_pair] = pair_mass.get(k_pair, 0.0) + float(p_copy[j])
                top_pairs = sorted(pair_mass.items(), key=lambda kv: kv[1], reverse=True)[:10]
                reg_out["top_degenerate_pairs"] = [dict(pair=list(k), mass=round(v, 3)) for k, v in top_pairs]
                print("  Top physically degenerate pairs:", [(k, round(v, 2)) for k, v in top_pairs[:6]])
            report[reg_name] = reg_out

    out_path = out_dir / "stress_identifiability_v2.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[alt] Saved extreme identifiability & Direction C Pareto report to {out_path}")


if __name__ == "__main__":
    main()
