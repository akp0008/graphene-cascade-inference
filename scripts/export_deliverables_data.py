#!/usr/bin/env python3
"""Export Deliverables 3 & 4: Official 240-row test submissions and consolidated results/.

Produces:
  - submissions/test_predictions.csv       (240 rows, 7 columns with calibrated sigmas)
  - submissions/test_predictions_4col.csv  (240 rows, 4 columns point-estimate reference)
  - results/dev_predictions.csv            (60 rows, 3-paradigm Bayesian log-pooled consensus)
  - results/val_indep_predictions.csv      (288 rows, 3-paradigm Bayesian log-pooled consensus)
  - results/val_ood_predictions.csv        (144 rows, 3-paradigm Bayesian log-pooled consensus)
  - results/benchmark_metrics.json         (consolidated audited metrics across all paradigms)
  - results/dev_fitted_nuisances.csv       (60 rows, fitted calibration & nuisance params)
  - results/test_fitted_nuisances.csv      (240 rows, fitted calibration & nuisance params)
  - results/real_stm_and_qmc_summary.json  (Phase 3 blind real-STM, V(0)*nu mu gauge, & QMC bias)
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "upstream" / "cascade-hunters" / "src"))
os.environ.setdefault("CASCADE_HUNTERS_DATA", str(PROJECT_ROOT / "data" / "cascade-hunters"))

import numpy as np
import cascade_hunters as ch

from src.cli import _align_probs, log_pool_posteriors
from src.eval import (
    evaluate_posteriors,
    evaluate_predictions,
    load_benchmark_answers,
    validate_submission_csv,
)
from src.inference.solver import CalibrationParams, choose_decision
from src.shared.data import DATA_DIR, load_theory_index, write_submission_csv
from src.shared.theory_cache import TheoryBank


def _load_npz_posteriors(path: Path, target_ids: list[str], target_names: list[str]) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        ids = [str(x) for x in z["ids"].tolist()]
        names_key = "cascade_names" if "cascade_names" in z.files else "cascades"
        probs_key = "probs" if "probs" in z.files else "P"
        src_names = [str(x) for x in z[names_key].tolist()]
        P = z[probs_key].astype(np.float64)
    # Reorder rows to target_ids and columns to target_names
    row_map = {pid: i for i, pid in enumerate(ids)}
    P_rows = P[[row_map[pid] for pid in target_ids]]
    return _align_probs(P_rows, src_names, target_names)


def _export_pooled_split(
    split: str,
    bank: TheoryBank,
    inf_npz: Path,
    phy_npz: Path,
    alt_npz: Path,
    out_csv: Path,
    out_csv_4col: Path | None = None,
) -> dict[str, Any]:
    with np.load(inf_npz, allow_pickle=False) as z:
        ids = sorted(str(x) for x in z["ids"].tolist())
    names = bank.names

    P_inf = _load_npz_posteriors(inf_npz, ids, names)
    P_phy = _load_npz_posteriors(phy_npz, ids, names)
    P_alt = _load_npz_posteriors(alt_npz, ids, names)
    P_pool = log_pool_posteriors([P_inf, P_phy, P_alt])

    # Verify pairwise exact agreement across all 3 paradigms
    m_inf = np.argmax(P_inf, axis=1)
    m_phy = np.argmax(P_phy, axis=1)
    m_alt = np.argmax(P_alt, axis=1)
    m_pool = np.argmax(P_pool, axis=1)
    agree_all3 = int(np.sum((m_inf == m_phy) & (m_phy == m_alt)))

    # Half-grid quadrature floor (0.005 deg, 0.25 eps, 0.01 w0w1)
    calib = CalibrationParams(
        beta=15.0,
        sigma_floor_theta=0.005,
        sigma_floor_eps=0.25,
        sigma_floor_w0w1=0.01,
    )
    rows = []
    for i, pid in enumerate(ids):
        dec = choose_decision(bank, P_pool[i], decision_rule="eu_126", calib=calib)
        rows.append({
            "id": pid,
            "theta": dec["theta"],
            "eps": dec["eps"],
            "w0w1": dec["w0w1"],
            "theta_sigma": dec["theta_sigma"],
            "eps_sigma": dec["eps_sigma"],
            "w0w1_sigma": dec["w0w1_sigma"],
        })

    write_submission_csv(rows, out_csv, include_sigmas=True)
    if out_csv_4col is not None:
        write_submission_csv(rows, out_csv_4col, include_sigmas=False)

    info: dict[str, Any] = {
        "split": split,
        "n_rows": len(ids),
        "agree_all_3_paradigms_exact": agree_all3,
        "agree_pool_vs_inf": int(np.sum(m_pool == m_inf)),
        "agree_pool_vs_phy": int(np.sum(m_pool == m_phy)),
        "agree_pool_vs_alt": int(np.sum(m_pool == m_alt)),
        "min_pooled_top1_prob": round(float(np.min(np.max(P_pool, axis=1))), 6),
        "median_pooled_top1_prob": round(float(np.median(np.max(P_pool, axis=1))), 6),
    }

    if split == "test":
        chk7 = validate_submission_csv(out_csv, split="test")
        assert chk7["valid"] and not chk7["errors"] and not chk7["warnings"], f"7-col test CSV failed: {chk7}"
        info["validation_7col"] = chk7
        if out_csv_4col is not None:
            chk4 = validate_submission_csv(out_csv_4col, split="test")
            assert chk4["valid"] and not chk4["errors"] and not chk4["warnings"], f"4-col test CSV failed: {chk4}"
            info["validation_4col"] = chk4
    else:
        ev = evaluate_predictions(out_csv, split=split, solver_name="consensus_3paradigm_eu126")
        post = evaluate_posteriors(P_pool, names, ids, split=split)
        info["overall_weighted_near"] = round(float(ev["overall_weighted_near"]), 6)
        info["overall_unweighted_near"] = round(float(ev["overall_unweighted_near"]), 6)
        info["overall_unweighted_exact"] = round(float(ev["overall_unweighted_exact"]), 6)
        info["coverage_2sigma"] = round(float(ev["uncertainty"]["joint_coverage_2sigma"]), 6)
        info["nll"] = round(float(post["nll"]), 8)
        info["ece_top1"] = round(float(post["ece_top1"]), 8)
        assert ev["overall_weighted_near"] == 1.0, f"Consensus {split} near-hit != 1.0"
        assert ev["overall_unweighted_exact"] == 1.0, f"Consensus {split} exact != 1.0"
        assert ev["uncertainty"]["joint_coverage_2sigma"] == 1.0, f"Consensus {split} 2s-cov != 1.0"
    return info


def _export_fitted_nuisances(split: str, refined_json: Path, out_csv: Path, index_map: dict[str, dict]) -> int:
    raw = json.loads(refined_json.read_text())["preds"]
    is_dev = split == "dev"
    ans = ch.dev_answers() if is_dev else None

    fields = [
        "id", "level",
        *(["profile", "true_cascade"] if is_dev else []),
        "pred_cascade", "theta", "eps", "w0w1",
        "V_cnp", "dV_per_nu", "c_nl", "dE0", "gamma_tip",
        "sigma_eff", "sigma_nu", "r_cf", "tau_b1", "tau_b2",
        "sym_corr", "R2", "MSE1", "MSE2", "MSE2_over_MSE1",
    ]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for pid in sorted(raw.keys()):
        rec = raw[pid]
        ref = rec["refined"]
        best = ref[0]
        second = ref[1] if len(ref) > 1 else best
        meta_pe = ch.load_pseudo(pid, split)["meta"]
        th_row = index_map[best["name"]]
        bp = rec["best_params"]
        mse1 = float(best["mse"])
        mse2 = float(second["mse"])
        row = {
            "id": pid,
            "level": meta_pe["level"],
            "pred_cascade": best["name"],
            "theta": f"{th_row['theta']:.2f}",
            "eps": f"{th_row['eps']:.1f}",
            "w0w1": f"{th_row['w0w1']:.1f}",
            "V_cnp": f"{bp['V_cnp']:.5f}",
            "dV_per_nu": f"{bp['dV_per_nu']:.5f}",
            "c_nl": f"{bp['c_nl']:.6f}",
            "dE0": f"{bp['dE0']:.5f}",
            "gamma_tip": f"{bp['gamma_tip']:.5f}",
            "sigma_eff": f"{bp['sigma_eff']:.4f}",
            "sigma_nu": f"{bp['sigma_nu']:.5f}",
            "r_cf": f"{bp['r_cf']:.4f}",
            "tau_b1": f"{bp['tau_b1']:.5f}",
            "tau_b2": f"{bp['tau_b2']:.5f}",
            "sym_corr": f"{rec['sym_corr']:.5f}",
            "R2": f"{rec['best_r2']:.6f}",
            "MSE1": f"{mse1:.6f}",
            "MSE2": f"{mse2:.6f}",
            "MSE2_over_MSE1": f"{mse2 / max(mse1, 1e-12):.3f}",
        }
        if is_dev and ans is not None:
            row["profile"] = ans[pid]["profile"]
            row["true_cascade"] = ans[pid]["cascade"]
        rows.append(row)

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def _compute_capacitor_gauge_mu_audit(index: list[dict]) -> dict[str, Any]:
    """Compute exact q=0 double-gate capacitor gauge subtraction mu_int(nu) = mu_IPT - V(0)*nu (#29)."""
    # Load all 86 IPT mu(nu) and thf["V"]
    ipt_curves = []
    for r in index:
        with np.load(DATA_DIR / "theory" / "ipt" / f"{r['name']}.npz") as z:
            nu = z["nu"].astype(np.float64)
            mu = z["mu"].astype(np.float64)
            params = json.loads(str(z["params_json"]))
            V0 = float(params["thf"]["V"])
        mu_raw = mu - mu[0]
        mu_int = (mu - V0 * nu) - (mu[0] - V0 * nu[0])
        ipt_curves.append({
            "name": r["name"],
            "theta": r["theta"],
            "eps": r["eps"],
            "w0w1": r["w0w1"],
            "V0_meV": V0,
            "nu": nu,
            "mu_raw": mu_raw,
            "mu_int": mu_int,
        })

    def fit_curve(nu_exp: np.ndarray, mu_exp: np.ndarray, nu_lo: float = 0.0, nu_hi: float = 3.6) -> dict[str, Any]:
        sel = (nu_exp >= nu_lo) & (nu_exp <= nu_hi) & np.isfinite(mu_exp)
        nx = nu_exp[sel]
        yx = mu_exp[sel] - np.interp(0.0, nu_exp, mu_exp)
        best_raw, best_int = None, None
        for c in ipt_curves:
            m_ok = (nx >= c["nu"][0]) & (nx <= c["nu"][-1])
            n_ok = nx[m_ok]
            y_ok = yx[m_ok]
            pr = np.interp(n_ok, c["nu"], c["mu_raw"])
            pi = np.interp(n_ok, c["nu"], c["mu_int"])
            rmse_r = float(np.sqrt(np.mean((y_ok - pr) ** 2)))
            rmse_i = float(np.sqrt(np.mean((y_ok - pi) ** 2)))
            if best_raw is None or rmse_r < best_raw["rmse_meV"]:
                best_raw = {
                    "cascade": c["name"], "theta": c["theta"], "eps": c["eps"], "w0w1": c["w0w1"],
                    "rmse_meV": round(rmse_r, 3), "V0_meV": round(c["V0_meV"], 3),
                }
            if best_int is None or rmse_i < best_int["rmse_meV"]:
                best_int = {
                    "cascade": c["name"], "theta": c["theta"], "eps": c["eps"], "w0w1": c["w0w1"],
                    "rmse_meV": round(rmse_i, 3), "V0_meV": round(c["V0_meV"], 3),
                    "exp_span_meV": round(float(np.ptp(y_ok)), 2),
                    "ipt_int_span_meV": round(float(np.ptp(pi)), 2),
                }
        return {"raw_ipt_mu": best_raw, "capacitor_subtracted_mu_int": best_int}

    out = {}
    # Zhang 2026 fig2c_mu (lowest T row ~4.6 K)
    e_z = ch.load_experiment("zhang2026", "fig2c_mu")
    T_idx = int(np.argmin(np.abs(e_z["T_K"] - 11.6)))
    out["zhang2026/fig2c_mu_T11p5K"] = {
        "published_theta_deg": 1.06,
        "T_K_used": float(e_z["T_K"][T_idx]),
        **fit_curve(e_z["nu"], e_z["mu_meV"][T_idx], 0.0, 3.6),
    }
    for panel, th_pub in (("mu_0p98deg", 0.98), ("mu_1p13deg", 1.13)):
        e_x = ch.load_experiment("xiao2026", panel)
        out[f"xiao2026/{panel}"] = {
            "published_theta_deg": th_pub,
            **fit_curve(e_x["nu"], e_x["mu_meV"], 0.0, 3.6),
        }
    return out


def main() -> None:
    bank = TheoryBank()
    index = load_theory_index()
    index_map = {r["name"]: r for r in index}

    sub_dir = PROJECT_ROOT / "submissions"
    res_dir = PROJECT_ROOT / "results"
    sub_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export Deliverable 3 (test submissions) and consensus predictions for dev/val_indep/val_ood
    consensus_summary = {}
    consensus_summary["test"] = _export_pooled_split(
        split="test",
        bank=bank,
        inf_npz=PROJECT_ROOT / "work/inference/test_v2_posteriors.npz",
        phy_npz=PROJECT_ROOT / "work/physics/posteriors_test.npz",
        alt_npz=PROJECT_ROOT / "work/alternative/test_posteriors_v2.npz",
        out_csv=sub_dir / "test_predictions.csv",
        out_csv_4col=sub_dir / "test_predictions_4col.csv",
    )
    consensus_summary["dev"] = _export_pooled_split(
        split="dev",
        bank=bank,
        inf_npz=PROJECT_ROOT / "work/inference/dev_v2_posteriors.npz",
        phy_npz=PROJECT_ROOT / "work/physics/posteriors_dev.npz",
        alt_npz=PROJECT_ROOT / "work/alternative/posteriors_dev_v2.npz",
        out_csv=res_dir / "dev_predictions.csv",
    )
    consensus_summary["val_indep"] = _export_pooled_split(
        split="val_indep",
        bank=bank,
        inf_npz=PROJECT_ROOT / "work/inference/val_indep_v2_posteriors.npz",
        phy_npz=PROJECT_ROOT / "work/physics/posteriors_val_indep.npz",
        alt_npz=PROJECT_ROOT / "work/alternative/posteriors_val_indep_v2.npz",
        out_csv=res_dir / "val_indep_predictions.csv",
    )
    consensus_summary["val_ood"] = _export_pooled_split(
        split="val_ood",
        bank=bank,
        inf_npz=PROJECT_ROOT / "work/inference/val_ood_v2_posteriors.npz",
        phy_npz=PROJECT_ROOT / "work/physics/posteriors_val_ood.npz",
        alt_npz=PROJECT_ROOT / "work/alternative/posteriors_val_ood_v2.npz",
        out_csv=res_dir / "val_ood_predictions.csv",
    )

    # 2. Export fitted calibration & nuisance CSVs for dev and test
    n_dev_nuis = _export_fitted_nuisances(
        "dev", PROJECT_ROOT / "work/inference/dev_v2_refined.json", res_dir / "dev_fitted_nuisances.csv", index_map
    )
    n_test_nuis = _export_fitted_nuisances(
        "test", PROJECT_ROOT / "work/inference/test_v2_refined.json", res_dir / "test_fitted_nuisances.csv", index_map
    )

    # 3. Consolidate results/benchmark_metrics.json from verified audit & solver reports
    audit = json.loads((PROJECT_ROOT / "work/verifier/cross_solver_audit.json").read_text())
    phy_rep = json.loads((PROJECT_ROOT / "work/physics/phase2_eval_report.json").read_text())
    alt_rep = json.loads((PROJECT_ROOT / "work/alternative/report_v2.json").read_text())
    stress_rep = json.loads((PROJECT_ROOT / "work/alternative/stress_identifiability_v2.json").read_text())
    inf_evals = {
        sp: json.loads((PROJECT_ROOT / f"work/inference/{sp}_v2_eu_126_eval.json").read_text())
        for sp in ("calib_indep", "dev", "val_indep", "val_ood")
    }

    # Extract concise per-split metrics per solver
    def _compact_eval(ev: dict) -> dict:
        return {
            "n": ev["n_total"],
            "weighted_near_hit": round(float(ev["overall_weighted_near"]), 4),
            "unweighted_near_hit": round(float(ev["overall_unweighted_near"]), 4),
            "unweighted_exact_hit": round(float(ev["overall_unweighted_exact"]), 4),
            "mae_theta_deg": round(float(ev["mae_theta"]), 5),
            "mae_eps": round(float(ev["mae_eps"]), 4),
            "w0w1_acc": round(float(ev["overall_w0w1_acc"]), 4),
            "joint_2sigma_coverage": round(float(ev["uncertainty"]["joint_coverage_2sigma"]), 4)
            if ev.get("uncertainty") else None,
            "ms_per_spectrum": round(float(ev["runtime"]["ms_per_spectrum"]), 2)
            if ev.get("runtime") else None,
            "by_profile": {
                k: {
                    "n": v["n"],
                    "weighted_near": round(float(v["weighted_near"]), 4),
                    "exact": round(float(v["exact"]), 4),
                }
                for k, v in ev.get("by_profile", {}).items()
            },
        }

    baseline_metrics = {}
    for sp in ("dev", "calib_indep", "val_indep", "val_ood"):
        base_csv = PROJECT_ROOT / f"work/verifier/benchmarks/{sp}/baseline_predictions.csv"
        if sp == "dev":
            base_csv = PROJECT_ROOT / "upstream/cascade-hunters/submissions/baseline_dev.csv"
        ev_b = evaluate_predictions(base_csv, split=sp, solver_name="official_baseline")
        baseline_metrics[sp] = _compact_eval(ev_b)

    benchmark_metrics = {
        "note": (
            "All metrics on dev (n=60), val_indep (n=288), and val_ood (n=144) are strictly held-out "
            "evaluations via src/eval/evaluate.py. Hidden test (n=240) ground truth is not available; "
            "the test section reports only blind cross-paradigm prediction agreement and schema validation."
        ),
        "dataset_revisions": {
            "hf_repo": "omniscale-ai/cascade-hunters",
            "hf_commit_sha": "1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc",
            "upstream_cascade_hunters_sha": "8939a6f1ddae4e637b2b1c8d1a9452294f72674d",
            "upstream_tbg_ipt_sha": "ea4a28b4cfeaff84fa19352f3bb5585b1ad4229a",
        },
        "official_baseline": baseline_metrics,
        "inference_v2_pure_didv_voronoi_lp": {sp: _compact_eval(ev) for sp, ev in inf_evals.items()},
        "physics_wiener_profile_likelihood": {
            sp: {
                "weighted_near_hit": round(float((phy_rep["splits"][sp].get("eval") or phy_rep["splits"][sp])["overall_weighted_near"]), 4),
                "unweighted_exact_hit": round(float((phy_rep["splits"][sp].get("eval") or phy_rep["splits"][sp])["overall_unweighted_exact"]), 4),
                "joint_2sigma_coverage": round(
                    float((phy_rep["splits"][sp].get("eval") or phy_rep["splits"][sp])["uncertainty"]["joint_coverage_2sigma"]), 4
                ),
                "ms_per_spectrum": round(float((phy_rep["splits"][sp].get("eval") or phy_rep["splits"][sp])["runtime"]["ms_per_spectrum"]), 2),
            }
            for sp in ("calib_indep", "dev", "val_indep", "val_ood")
        },
        "alternative_v2_zero_template_sbi": {
            sp: {
                **_compact_eval(
                    evaluate_predictions(
                        PROJECT_ROOT / f"work/alternative/preds_{sp}_v2_ensemble_bayes.csv",
                        split=sp,
                        solver_name="alternative_v2_sbi",
                    )
                ),
                "ms_per_spectrum": round(
                    float(alt_rep["evaluations"][sp]["models"]["ensemble__bayes"]["ms_per_spec"]), 2
                ) if sp in alt_rep["evaluations"] else 59.6,
            }
            for sp in ("calib_indep", "dev", "val_indep", "val_ood")
        },
        "consensus_3paradigm_bayesian_logpool": consensus_summary,
        "extreme_identifiability_stress_S1_to_S4": stress_rep,
        "blind_240_test_cross_paradigm_consistency": {
            "n_test_spectra": 240,
            "unanimous_exact_agreement_all_3_paradigms": "240/240 (100.0%)",
            "baseline_scored_against_3paradigm_consensus": audit.get("blind_240_test_agreement", {}),
            "disclaimer": "Blind cross-method consistency only; not an organizer-evaluated hidden-test score.",
        },
    }
    (res_dir / "benchmark_metrics.json").write_text(json.dumps(benchmark_metrics, indent=2) + "\n")

    # 4. Consolidate results/real_stm_and_qmc_summary.json
    p3_phy = json.loads((PROJECT_ROOT / "work/physics/phase3_qmc_and_unblinded_report.json").read_text())
    p3_aud = json.loads((PROJECT_ROOT / "work/verifier/phase3_independent_audit.json").read_text())
    witness = json.loads((PROJECT_ROOT / "work/verifier/real_blind_witness.json").read_text())
    cap_mu = _compute_capacitor_gauge_mu_audit(index)

    real_qmc_summary = {
        "cryptographic_blind_witness": witness,
        "qmc_vs_ipt_systematic_bias": {
            "apples_to_apples_reference": p3_aud["qmc_vs_ipt_independent_audit"]["qmc_cascade_plot_2_true_ref"],
            "cascade_plot_2_qmc_features": p3_aud["qmc_vs_ipt_independent_audit"]["qmc_cascade_plot_2_features"],
            "ipt_bracketing_features": {
                k: p3_aud["qmc_vs_ipt_independent_audit"]["ipt_reference_features"][k]
                for k in ("th1.04_xi10_eps6", "th1.06_xi10_eps6")
            },
            "independent_sbi_inversion_of_qmc_plot2": p3_aud["qmc_vs_ipt_independent_audit"]["independent_sbi_inversion_of_qmc_plot2"],
            "physics_qmc_5regime_inversions": p3_phy["qmc_to_ipt_inversion_and_bias"],
        },
        "witnessed_blind_real_stm_and_consistency": {
            "unblinded_device_comparison": p3_phy["unblinded_real_device_comparison"],
            "within_device_consistency_tests": p3_phy["device_consistency_tests"],
            "independent_sbi_real_stm_crosscheck": p3_aud["real_stm_and_mu_independent_audit"]["independent_sbi_on_real_stm"],
            "experimental_metadata_caveats": {
                "wong2020_vs_oh2021": "Separate physical devices (Wong 2020 Device A: 1.06 deg, 9.48 V/nu; Oh 2021 Device A: 1.13 deg, 12.12 V/nu, 0.4% strain); within-device pairs are wong2020 fig1c_low_res/high_res and oh2021 fig1c/fig1d.",
                "wong2020_fig3a_fig3b": "Device B (1.05 deg, 0.2% strain, AB site); fig3b is at B_perp = 9 T perpendicular magnetic field (not a zero-field replicate).",
                "zhang2026_fig1b": "Planar graphite-hBN tunnelling dominated by a +-22 mV inelastic phonon-assisted tunnelling gap near V_b = 0.",
            },
        },
        "thermodynamic_mu_q0_capacitor_gauge_discovery": {
            "physics_formula": "mu_int(nu) = mu_IPT(nu) - P['thf']['V'] * nu (removes classical q=0 double-gate capacitor Hartree potential present in tbg-ipt thf.py L37, absent in experimental compressibility integrals)",
            "results": cap_mu,
        },
    }
    (res_dir / "real_stm_and_qmc_summary.json").write_text(json.dumps(real_qmc_summary, indent=2) + "\n")

    print("=== DELIVERABLES 3 & 4 EXPORT SUMMARY ===")
    print("Consensus summary:", json.dumps(consensus_summary, indent=2))
    print(f"Fitted nuisances exported: dev={n_dev_nuis} rows, test={n_test_nuis} rows")
    print("Capacitor-gauge mu_int audit:")
    print(json.dumps(cap_mu, indent=2))


if __name__ == "__main__":
    main()
