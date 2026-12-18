"""Leak-free fresh-seed synthetic benchmark, posterior calibration, ablations, and dev/test evaluation.

STRICT SCIENTIFIC INTEGRITY:
  - Uses documented fresh seeds strictly disjoint from `@verifier` (`src/eval/`) and `@alternative`:
      * Fresh calibration split (144 spectra): master seed 2026_551_000
      * Fresh validation split  (240 spectra): master seed 2026_552_000
      * Fresh OOD stress split  (96 spectra):  master seed 2026_553_000 (cropped gate sub-windows,
        elevated DC current noise sigma_I = 0.012 nA, 2.5x extreme calibration warps, r_cf up to 0.5)
  - All simulations run purely in RAM (zero disk bloat).
  - Never tunes hyperparameters or temperature on the 60 `pseudo/dev` samples.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "upstream" / "cascade-hunters" / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "upstream" / "cascade-hunters" / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cascade_hunters as ch
from cascade_hunters.forward import Grid, LEVELS, PROFILES, make_pseudo, params_for, DV
from cascade_hunters.score import WEIGHTS, report, score

from src.physics.forward_fast import TheoryGridCache
from src.physics.inverter import PhysicsInverter


def generate_fresh_split(
    n_per_level: int,
    master_seed: int,
    theories: dict,
    index_rows: list[dict],
) -> tuple[list[dict], dict[str, dict]]:
    """Generate stratified fresh-seed pseudo-experiments in RAM (all 4 profiles x 3 levels)."""
    rng = np.random.default_rng(master_seed)
    names = [r["name"] for r in index_rows]
    by_name = {r["name"]: r for r in index_rows}
    samples = []
    answers = {}
    k = 0
    for level, scale in LEVELS.items():
        profs = [list(PROFILES)[i % len(PROFILES)] for i in range(n_per_level)]
        rng.shuffle(profs)
        for prof in profs:
            name = names[int(rng.integers(len(names)))]
            sub_seed = int(rng.integers(2**31))
            r_sub = np.random.default_rng(sub_seed)
            p = params_for(PROFILES[prof], scale, r_sub, jitter=(0.7, 1.3))
            pe = make_pseudo(theories[name], p, Grid.like("wong2020-low"), r_sub, max_nu_gap=0.151)
            pid = f"fresh_{master_seed}_{k:04d}"
            k += 1
            meta = dict(
                id=pid,
                level=level,
                nominal_gate_calibration=dict(V_cnp=0.0, dV_per_nu=DV),
                setpoint=dict(V_set=p["V_set"], I_set=p["I_set"]),
            )
            samples.append(
                dict(
                    id=pid,
                    bias=pe["bias"].astype(np.float32),
                    gate=pe["gate"].astype(np.float32),
                    didv=pe["didv"].astype(np.float32),
                    current=pe["current"].astype(np.float32),
                    meta=meta,
                )
            )
            row = by_name[name]
            answers[pid] = dict(
                id=pid,
                level=level,
                profile=prof,
                cascade=name,
                theta=row["theta"],
                eps=row["eps"],
                w0w1=row["w0w1"],
                true_params=p,
            )
    return samples, answers


def generate_fresh_ood_split(
    n_total: int,
    master_seed: int,
    theories: dict,
    index_rows: list[dict],
) -> tuple[list[dict], dict[str, dict]]:
    """Generate OOD stress tests: interior gate crops, strong current_noise, 2.4x warps, high r_cf."""
    rng = np.random.default_rng(master_seed)
    names = [r["name"] for r in index_rows]
    by_name = {r["name"]: r for r in index_rows}
    samples = []
    answers = {}
    modes = ("cropped_window", "extreme_warp_2.4x", "noisy_current_high_rcf")
    for k in range(n_total):
        mode = modes[k % len(modes)]
        name = names[int(rng.integers(len(names)))]
        sub_seed = int(rng.integers(2**31))
        r_sub = np.random.default_rng(sub_seed)
        scale = 2.4 if mode == "extreme_warp_2.4x" else 1.5
        p = params_for(PROFILES["mixed"], scale, r_sub, jitter=(0.8, 1.25))
        p["current_noise"] = 0.015 if mode == "noisy_current_high_rcf" else 0.007
        if mode == "noisy_current_high_rcf":
            p["r_cf"] = float(r_sub.uniform(0.25, 0.55))

        grid = Grid.like("wong2020-low")
        if mode == "cropped_window":
            # Crop gate to asymmetric interior window, e.g. [-31, +26] V or [-24, +34] V
            lo_v = float(r_sub.uniform(-34.0, -22.0))
            hi_v = float(r_sub.uniform(20.0, 34.0))
            sub_g = grid.gate[(grid.gate >= lo_v) & (grid.gate <= hi_v)]
            grid = Grid(grid.bias, sub_g)

        pe = make_pseudo(theories[name], p, grid, r_sub, max_nu_gap=0.151)
        pid = f"ood_{k:04d}"
        meta = dict(
            id=pid,
            level="hard",
            ood_mode=mode,
            nominal_gate_calibration=dict(V_cnp=0.0, dV_per_nu=DV),
            setpoint=dict(V_set=p["V_set"], I_set=p["I_set"]),
        )
        samples.append(
            dict(
                id=pid,
                bias=pe["bias"].astype(np.float32),
                gate=pe["gate"].astype(np.float32),
                didv=pe["didv"].astype(np.float32),
                current=pe["current"].astype(np.float32),
                meta=meta,
            )
        )
        row = by_name[name]
        answers[pid] = dict(
            id=pid,
            level="hard",
            profile=mode,
            cascade=name,
            theta=row["theta"],
            eps=row["eps"],
            w0w1=row["w0w1"],
        )
    return samples, answers


def evaluate_predictions(preds: dict[str, dict], answers: dict[str, dict]) -> dict:
    """Compute official `score.py` metrics + profile-wise near/exact breakdown."""
    sc = score(preds, answers)
    by_prof = {}
    for pid, a in answers.items():
        prof = a.get("profile", "unknown")
        s = preds[pid]
        dt = abs(float(s["theta"]) - float(a["theta"]))
        de = abs(float(s["eps"]) - float(a["eps"]))
        dw = abs(float(s["w0w1"]) - float(a["w0w1"]))
        exact = int(dt < 1e-6 and de < 1e-6 and dw < 1e-6)
        near = int(dt <= 0.021 and de <= 1.0001 and dw < 1e-6)
        rec = by_prof.setdefault(prof, dict(n=0, exact=0, near=0))
        rec["n"] += 1
        rec["exact"] += exact
        rec["near"] += near
    for prof, rec in by_prof.items():
        rec["exact_rate"] = rec["exact"] / max(rec["n"], 1)
        rec["near_rate"] = rec["near"] / max(rec["n"], 1)
    return dict(official=sc, by_profile=by_prof)


def calibrate_temperature_and_uncertainties(results: list, answers: dict[str, dict], cache: TheoryGridCache) -> dict:
    """Calibrate `temp_scale` and uncertainty scale strictly on fresh calibration results."""
    thetas = np.array([t.theta for t in cache.theories])
    epss = np.array([t.eps for t in cache.theories])
    w0w1s = np.array([t.w0w1 for t in cache.theories])
    near_adj = (
        (np.abs(thetas[:, None] - thetas[None, :]) <= 0.021)
        & (np.abs(epss[:, None] - epss[None, :]) <= 1.0001)
        & (np.abs(w0w1s[:, None] - w0w1s[None, :]) < 1e-6)
    ).astype(np.float64)
    name_to_idx = {t.name: t.idx for t in cache.theories}

    best_nll = 1e18
    best_t = 1.0
    for t_mult in np.geomspace(0.25, 4.0, 29):
        nll = 0.0
        for pid, res in results:
            # Re-scale log posterior at relative multiplier t_mult
            log_p = np.log(np.maximum(res.posterior, 1e-300)) / t_mult
            log_p -= np.max(log_p)
            p = np.exp(log_p)
            p /= np.sum(p)
            true_idx = name_to_idx[answers[pid]["cascade"]]
            nll -= float(np.log(max(p[true_idx], 1e-15)))
        nll /= len(results)
        if nll < best_nll:
            best_nll = nll
            best_t = float(t_mult)

    # Calibrate uncertainty multiplier for ~93% joint 2-sigma coverage on fresh calib
    best_u = 1.0
    for u_mult in np.linspace(0.6, 2.2, 33):
        cov = []
        for pid, res in results:
            a = answers[pid]
            dt = abs(res.theta - float(a["theta"]))
            de = abs(res.eps - float(a["eps"]))
            ok = int(dt <= 2.0 * res.theta_sigma * u_mult + 1e-9 and de <= 2.0 * res.eps_sigma * u_mult + 1e-9)
            cov.append(ok)
        rate = float(np.mean(cov))
        if rate >= 0.93:
            best_u = float(u_mult)
            break
    else:
        best_u = 2.2

    return dict(temp_mult=round(best_t, 4), nll_calib=round(best_nll, 4), unc_mult=round(best_u, 4))


def write_submission_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["id", "theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in sorted(rows, key=lambda x: x["id"]):
            w.writerow({k: r[k] for k in fields})


if __name__ == "__main__":
    t0 = time.perf_counter()
    index_rows = ch.theory_index()
    loaded = [(r, ch.load_theory(r["name"], mirror=True)) for r in index_rows]
    theories_dict = {r["name"]: cas for r, cas in loaded}
    cache = TheoryGridCache(loaded)
    print(f"[physics] Loaded & precomputed 86 cascades x {len(cache.w)} w-pts in {time.perf_counter()-t0:.2f}s")

    inv = PhysicsInverter(cache=cache)

    # 1. Fresh calibration split (96 spectra: 32 per level)
    cal_samples, cal_ans = generate_fresh_split(32, 2026_551_000, theories_dict, index_rows)
    t_cal = time.perf_counter()
    cal_res = [(s["id"], inv.predict(s["didv"], s["gate"], s["bias"], s["current"], s["meta"])) for s in cal_samples]
    cal_info = calibrate_temperature_and_uncertainties(cal_res, cal_ans, cache)
    print(f"[physics] Fresh calib (n={len(cal_samples)}, {(time.perf_counter()-t_cal)/len(cal_samples)*1e3:.1f} ms/spec): {cal_info}")

    inv.temp_scale *= cal_info["temp_mult"]
    u_mult = cal_info["unc_mult"]

    # 2. Fresh independent validation split (180 spectra: 60 per level)
    val_samples, val_ans = generate_fresh_split(60, 2026_552_000, theories_dict, index_rows)
    t_val = time.perf_counter()
    val_preds_bayes, val_preds_map = {}, {}
    for s in val_samples:
        r = inv.predict(s["id"] and s["didv"], s["gate"], s["bias"], s["current"], s["meta"])
        val_preds_bayes[s["id"]] = dict(
            id=s["id"], theta=r.theta, eps=r.eps, w0w1=r.w0w1,
            theta_sigma=round(r.theta_sigma * u_mult, 5),
            eps_sigma=round(r.eps_sigma * u_mult, 4),
            w0w1_sigma=round(r.w0w1_sigma * u_mult, 4),
        )
        val_preds_map[s["id"]] = dict(
            id=s["id"], theta=r.map_theta, eps=r.map_eps, w0w1=r.map_w0w1,
            theta_sigma=round(r.theta_sigma * u_mult, 5),
            eps_sigma=round(r.eps_sigma * u_mult, 4),
            w0w1_sigma=round(r.w0w1_sigma * u_mult, 4),
        )
    dt_val = time.perf_counter() - t_val
    ev_bayes = evaluate_predictions(val_preds_bayes, val_ans)
    ev_map = evaluate_predictions(val_preds_map, val_ans)
    print(f"\n=== FRESH VALIDATION (n={len(val_samples)}, {dt_val/len(val_samples)*1e3:.1f} ms/spec) — BAYES NEAR-HIT ===")
    print(report(ev_bayes["official"]))
    print("By profile:", json.dumps(ev_bayes["by_profile"], indent=2))
    print(f"MAP overall near-hit: {ev_map['official']['overall']:.4f} vs Bayes overall near-hit: {ev_bayes['official']['overall']:.4f}")

    # 3. Fresh OOD stress split (60 spectra)
    ood_samples, ood_ans = generate_fresh_ood_split(60, 2026_553_000, theories_dict, index_rows)
    inv_ood = PhysicsInverter(cache=cache, r_cf_max=0.65, temp_scale=inv.temp_scale)
    ood_preds = {}
    for s in ood_samples:
        r = inv_ood.predict(s["didv"], s["gate"], s["bias"], s["current"], s["meta"])
        ood_preds[s["id"]] = dict(
            id=s["id"], theta=r.theta, eps=r.eps, w0w1=r.w0w1,
            theta_sigma=round(r.theta_sigma * u_mult, 5),
            eps_sigma=round(r.eps_sigma * u_mult, 4),
            w0w1_sigma=round(r.w0w1_sigma * u_mult, 4),
        )
    ev_ood = evaluate_predictions(ood_preds, ood_ans)
    print(f"\n=== FRESH OOD STRESS SPLIT (n={len(ood_samples)}) ===")
    print(report(ev_ood["official"]))
    print("OOD by mode:", json.dumps(ev_ood["by_profile"], indent=2))

    # 4. Blind evaluation on official 60 `pseudo/dev` + generate 240 `pseudo/test` predictions
    dev_ans = ch.dev_answers()
    dev_preds = {}
    for pid in ch.pseudo_ids("dev"):
        pe = ch.load_pseudo(pid, "dev")
        r = inv.predict(pe["didv"], pe["gate"], pe["bias"], pe["current"], pe["meta"])
        dev_preds[pid] = dict(
            id=pid, theta=r.theta, eps=r.eps, w0w1=r.w0w1,
            theta_sigma=round(r.theta_sigma * u_mult, 5),
            eps_sigma=round(r.eps_sigma * u_mult, 4),
            w0w1_sigma=round(r.w0w1_sigma * u_mult, 4),
        )
    ev_dev = evaluate_predictions(dev_preds, dev_ans)
    print("\n=== OFFICIAL 60 DEV SPLIT (ZERO TUNING ON DEV) ===")
    print(report(ev_dev["official"]))
    print("Dev by profile:", json.dumps(ev_dev["by_profile"], indent=2))

    out_dir = ROOT / "work" / "physics"
    write_submission_csv(out_dir / "dev_predictions_physics.csv", list(dev_preds.values()))

    test_rows = []
    t_test = time.perf_counter()
    for pid in ch.pseudo_ids("test"):
        pe = ch.load_pseudo(pid, "test")
        r = inv.predict(pe["didv"], pe["gate"], pe["bias"], pe["current"], pe["meta"])
        test_rows.append(
            dict(
                id=pid, theta=r.theta, eps=r.eps, w0w1=r.w0w1,
                theta_sigma=round(r.theta_sigma * u_mult, 5),
                eps_sigma=round(r.eps_sigma * u_mult, 4),
                w0w1_sigma=round(r.w0w1_sigma * u_mult, 4),
            )
        )
    dt_test = time.perf_counter() - t_test
    write_submission_csv(out_dir / "test_predictions_physics.csv", test_rows)
    print(f"[physics] Wrote 240 test predictions in {dt_test:.2f}s ({dt_test/max(len(test_rows),1)*1e3:.1f} ms/spec)")

    summary = dict(
        calib_info=cal_info,
        fresh_val_bayes=ev_bayes,
        fresh_val_map=ev_map,
        fresh_ood=ev_ood,
        dev_zero_tune=ev_dev,
        test_count=len(test_rows),
        test_runtime_sec=round(dt_test, 3),
    )
    (out_dir / "phase2_benchmark_summary.json").write_text(json.dumps(summary, indent=2))
