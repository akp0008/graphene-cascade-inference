"""Official Phase 2 evaluation of `PhysicsInverter` on `@verifier`'s leak-free benchmark suite + dev/test.

Protocol:
  1. Fit `temp_scale` (log-likelihood temperature) and `unc_scale` (joint 2-sigma coverage calibration)
     ONLY on `calib_indep` (192 spectra). Freeze hyperparameters permanently.
  2. Evaluate frozen `PhysicsInverter` once on:
       - `val_indep` (288 spectra, stratified across 3 levels x 4 profiles)
       - `val_ood`   (144 spectra, severe warp, partial window, heavy tip/broadening + DC current noise)
       - `dev`       (60 official dev spectra — zero tuning on dev!)
  3. Compare MAP vs 86-grid Expected Near-Hit Utility vs 126-lattice Expected Near-Hit Utility
     via `src.eval.evaluate_posteriors`.
  4. Generate and validate the 240-row official test submission `work/physics/test_submission_physics.csv`.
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

os.environ.setdefault("CASCADE_HUNTERS_DATA", str(ROOT / "data" / "cascade-hunters"))

from src.eval import (
    evaluate_posteriors,
    evaluate_predictions,
    format_evaluation_report,
    load_benchmark_answers,
    load_benchmark_public,
    validate_submission_csv,
)
from src.physics import PhysicsInverter, TheoryGridCache


def write_preds_csv(path: Path, samples: list[dict], results: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["id", "theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for s, r in zip(samples, results):
            w.writerow(
                dict(
                    id=s["id"],
                    theta=r.theta,
                    eps=r.eps,
                    w0w1=r.w0w1,
                    theta_sigma=r.theta_sigma,
                    eps_sigma=r.eps_sigma,
                    w0w1_sigma=r.w0w1_sigma,
                )
            )


def calibrate_on_calib_indep(results: list, samples: list[dict], ans: dict, cache: TheoryGridCache) -> dict:
    """Calibrate `temp_mult` (minimizing NLL) and `unc_mult` (~93.5% joint 2-sigma coverage) on `calib_indep`."""
    name_to_idx = {t.name: t.idx for t in cache.theories}

    best_nll = 1e18
    best_t = 1.0
    for t_mult in np.geomspace(0.25, 4.0, 33):
        nll = 0.0
        for s, r in zip(samples, results):
            log_p = np.log(np.maximum(r.posterior, 1e-300)) / t_mult
            log_p -= np.max(log_p)
            p = np.exp(log_p)
            p /= np.sum(p)
            true_idx = name_to_idx[ans[s["id"]]["cascade"]]
            nll -= float(np.log(max(p[true_idx], 1e-15)))
        nll /= len(results)
        if nll < best_nll:
            best_nll = nll
            best_t = float(t_mult)

    # Recompute decisions and raw uncertainties under calibrated temperature `best_t`
    inv_tmp = PhysicsInverter(cache=cache, temp_scale=best_t, unc_scale=1.0)
    re_thetas, re_epss, raw_th_sig, raw_ep_sig = [], [], [], []
    for s, r in zip(samples, results):
        log_p = np.log(np.maximum(r.posterior, 1e-300)) / best_t
        log_p -= np.max(log_p)
        p = np.exp(log_p)
        p /= np.sum(p)
        u126 = (inv_tmp.near126 @ p) + 0.025 * (inv_tmp.exact126 @ p)
        a_best = int(np.argmax(u126))
        pth, pep, pw = float(inv_tmp.act126[a_best, 0]), float(inv_tmp.act126[a_best, 1]), float(inv_tmp.act126[a_best, 2])
        var_th = float(np.sum(p * ((inv_tmp.thetas - pth) ** 2)))
        var_ep = float(np.sum(p * ((inv_tmp.epss - pep) ** 2)))
        ent = float(-np.sum(p * np.log(np.maximum(p, 1e-15))))
        inf_f = 1.15 + 0.10 * min(ent, 2.5)
        re_thetas.append(pth)
        re_epss.append(pep)
        raw_th_sig.append(np.sqrt(var_th * (inf_f**2) + 0.0065**2))
        raw_ep_sig.append(np.sqrt(var_ep * (inf_f**2) + 0.32**2))

    best_u = 1.0
    achieved_cov = 0.0
    for u_mult in np.linspace(0.65, 2.40, 36):
        cov = []
        for s, pth, pep, ts, es in zip(samples, re_thetas, re_epss, raw_th_sig, raw_ep_sig):
            a = ans[s["id"]]
            ok = int(
                abs(pth - float(a["theta"])) <= 2.0 * ts * u_mult + 1e-9
                and abs(pep - float(a["eps"])) <= 2.0 * es * u_mult + 1e-9
            )
            cov.append(ok)
        rate = float(np.mean(cov))
        if rate >= 0.935:
            best_u = float(u_mult)
            achieved_cov = rate
            break
    else:
        best_u = 2.40
        achieved_cov = rate

    return dict(
        temp_scale=round(best_t, 4),
        calib_nll=round(best_nll, 4),
        unc_scale=round(best_u, 4),
        calib_2sigma_cov=round(achieved_cov, 4),
    )


def apply_calibrated_postprocessing(inv: PhysicsInverter, raw_results: list, base_temp: float = 1.0) -> list:
    """Update posterior, 126-lattice Bayes decision, and calibrated sigmas on already-computed profile losses."""
    ratio = inv.temp_scale / max(base_temp, 1e-12)
    out = []
    for r in raw_results:
        log_p = np.log(np.maximum(r.posterior, 1e-300)) / ratio
        log_p -= np.max(log_p)
        p = np.exp(log_p)
        p /= np.sum(p)

        near_126 = inv.near126 @ p
        exact_126 = inv.exact126 @ p
        u126 = near_126 + 0.025 * exact_126
        a_best = int(np.argmax(u126))
        pth, pep, pw = float(inv.act126[a_best, 0]), float(inv.act126[a_best, 1]), float(inv.act126[a_best, 2])

        var_th = float(np.sum(p * ((inv.thetas - pth) ** 2)))
        var_ep = float(np.sum(p * ((inv.epss - pep) ** 2)))
        var_w = float(np.sum(p * ((inv.w0w1s - pw) ** 2)))
        ent = float(-np.sum(p * np.log(np.maximum(p, 1e-15))))
        inf_f = (1.15 + 0.10 * min(ent, 2.5)) * inv.unc_scale
        r.theta = pth
        r.eps = pep
        r.w0w1 = pw
        r.posterior = p
        r.posterior_entropy = ent
        r.near_hit_prob = float(near_126[a_best])
        r.exact_hit_prob = float(exact_126[a_best])
        r.theta_sigma = round(float(np.sqrt(var_th * (inf_f**2) + (0.0065 * inv.unc_scale) ** 2)), 5)
        r.eps_sigma = round(float(np.sqrt(var_ep * (inf_f**2) + (0.32 * inv.unc_scale) ** 2)), 4)
        r.w0w1_sigma = round(float(np.sqrt(var_w * (inf_f**2) + (0.015 * inv.unc_scale) ** 2)), 4)
        out.append(r)
    return out


def main():
    out_dir = ROOT / "work" / "physics"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    cache = TheoryGridCache()
    cascade_names = [t.name for t in cache.theories]
    print(f"[physics] Cache ready ({len(cascade_names)} cascades, {len(cache.nu_groups)} nu-groups) in {time.perf_counter()-t0:.2f}s", flush=True)

    inv = PhysicsInverter(cache=cache, temp_scale=1.0, unc_scale=1.0, decision_rule="bayes_126")

    # 1. Calibrate temperature and uncertainty scale strictly on `calib_indep` (192 spectra)
    calib_samples = load_benchmark_public("calib_indep")
    calib_ans = load_benchmark_answers("calib_indep")
    t_cal = time.perf_counter()
    calib_res = inv.predict_batch(calib_samples, n_workers=4)
    dt_cal = time.perf_counter() - t_cal
    cal_params = calibrate_on_calib_indep(calib_res, calib_samples, calib_ans, cache)
    print(f"[physics] calib_indep (n={len(calib_samples)}) finished in {dt_cal:.2f}s ({dt_cal/len(calib_samples)*1e3:.1f} ms/spec): {cal_params}", flush=True)

    # Freeze calibrated scales
    inv.temp_scale = cal_params["temp_scale"]
    inv.unc_scale = cal_params["unc_scale"]
    calib_res = apply_calibrated_postprocessing(inv, calib_res, base_temp=1.0)
    calib_csv = out_dir / "preds_calib_indep.csv"
    write_preds_csv(calib_csv, calib_samples, calib_res)
    ev_calib = evaluate_predictions(calib_csv, split="calib_indep", runtime_sec=dt_cal, solver_name="physics_profile_lik")
    print(format_evaluation_report(ev_calib), flush=True)

    # 2. Evaluate frozen solver on `val_indep` (288), `val_ood` (144), `dev` (60)
    summary_all = dict(calibration=cal_params, splits={})
    summary_all["splits"]["calib_indep"] = ev_calib

    for split in ("val_indep", "val_ood", "dev"):
        samples = load_benchmark_public(split)
        t_s = time.perf_counter()
        res_list = inv.predict_batch(samples, n_workers=4)
        dt_s = time.perf_counter() - t_s
        csv_path = out_dir / f"preds_{split}.csv"
        write_preds_csv(csv_path, samples, res_list)
        ev = evaluate_predictions(csv_path, split=split, runtime_sec=dt_s, solver_name="physics_profile_lik")
        print(f"\n================ {split.upper()} (n={len(samples)}, {dt_s:.2f}s, {dt_s/len(samples)*1e3:.1f} ms/spec) ================", flush=True)
        print(format_evaluation_report(ev), flush=True)

        P_mat = np.stack([r.posterior for r in res_list], axis=0)
        ids_list = [s["id"] for s in samples]
        post_ev = evaluate_posteriors(P_mat, cascade_names, ids_list, split=split)
        print(f"[{split}] Posterior MAP vs 86-EU vs 126-EU:", json.dumps(post_ev, indent=2), flush=True)
        summary_all["splits"][split] = dict(eval=ev, posterior_decision_comparison=post_ev)
        # Save compact posterior npz (< 250 KB) for ensemble/verifier audit
        np.savez_compressed(
            out_dir / f"posteriors_{split}.npz",
            ids=np.array(ids_list),
            cascade_names=np.array(cascade_names),
            P=P_mat.astype(np.float32),
        )

    # 3. Generate & validate 240-row `test` submission CSV + posteriors
    test_samples = load_benchmark_public("test")
    t_test = time.perf_counter()
    test_res = inv.predict_batch(test_samples, n_workers=4)
    dt_test = time.perf_counter() - t_test
    test_csv = out_dir / "test_submission_physics.csv"
    write_preds_csv(test_csv, test_samples, test_res)
    val_check = validate_submission_csv(test_csv, split="test")
    print(f"\n[physics] 240 test spectra finished in {dt_test:.2f}s ({dt_test/len(test_samples)*1e3:.1f} ms/spec). Validation: {val_check}", flush=True)

    P_test = np.stack([r.posterior for r in test_res], axis=0)
    np.savez_compressed(
        out_dir / "posteriors_test.npz",
        ids=np.array([s["id"] for s in test_samples]),
        cascade_names=np.array(cascade_names),
        P=P_test.astype(np.float32),
    )
    summary_all["test"] = dict(runtime_sec=round(dt_test, 3), ms_per_spectrum=round(dt_test / len(test_samples) * 1e3, 2), validation=val_check)

    (out_dir / "phase2_eval_report.json").write_text(json.dumps(summary_all, indent=2))
    print(f"[physics] Saved full Phase 2 report to {out_dir / 'phase2_eval_report.json'}", flush=True)


if __name__ == "__main__":
    main()
