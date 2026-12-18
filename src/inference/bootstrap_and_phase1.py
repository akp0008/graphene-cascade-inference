"""Phase 1 manifest generation, dataset audit, and official baseline reproduction + profiling."""
from __future__ import annotations

import collections
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.shared.data import DATA_DIR, UPSTREAM_CH_SRC, configure_environment, load_dev_answers, load_theory_index

configure_environment(max_threads=4)
import numpy as np
import cascade_hunters as ch
from cascade_hunters.baseline import Baseline
from cascade_hunters.score import report, score


def git_rev(repo: Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def collect_manifest(hf_commit_sha: str | None = None) -> dict:
    """Inspect all files, shapes, counts, and SHAs in data/cascade-hunters and upstream/."""
    data_root = DATA_DIR
    all_files = sorted(p for p in data_root.rglob("*") if p.is_file())
    total_bytes = sum(p.stat().st_size for p in all_files)

    # Top-level directory summaries
    dir_summary = {}
    for child in sorted(data_root.iterdir()):
        if child.is_dir():
            sub_files = [p for p in child.rglob("*") if p.is_file()]
            dir_summary[child.name] = {
                "n_files": len(sub_files),
                "total_bytes": sum(p.stat().st_size for p in sub_files),
            }
        else:
            dir_summary[child.name] = {"n_files": 1, "total_bytes": child.stat().st_size}

    idx = load_theory_index()
    thetas = sorted({r["theta"] for r in idx})
    eps_vals = sorted({r["eps"] for r in idx})
    w_vals = sorted({r["w0w1"] for r in idx})
    nu_max_vals = sorted({r["nu_max"] for r in idx})
    n_pts_vals = sorted({r["n_points"] for r in idx})

    # Inspect one IPT theory shape
    th0 = ch.load_theory(idx[0]["name"], mirror=True)
    ipt_sample_shape = {
        "name": idx[0]["name"],
        "w_shape": list(th0.w.shape),
        "w_range": [float(th0.w[0]), float(th0.w[-1])],
        "dw": float(th0.w[1] - th0.w[0]),
        "nu_mirrored_shape": list(th0.nu.shape),
        "Af_shape": list(th0.Af.shape),
        "Ac_shape": list(th0.Ac.shape),
    }

    # QMC files
    qmc_dir = data_root / "theory" / "qmc"
    qmc_files = []
    if qmc_dir.exists():
        for p in sorted(qmc_dir.rglob("*")):
            if p.is_file():
                entry = {"path": str(p.relative_to(data_root)), "bytes": p.stat().st_size}
                if p.suffix == ".npz":
                    z = np.load(p)
                    entry["keys"] = {k: list(z[k].shape) for k in z.files}
                qmc_files.append(entry)

    # Dev and test splits
    dev_ids = ch.pseudo_ids("dev")
    test_ids = ch.pseudo_ids("test")
    dev_ans = load_dev_answers()
    dev_levels = collections.Counter(a["level"] for a in dev_ans.values())
    dev_profiles = collections.Counter(a["profile"] for a in dev_ans.values())
    test_levels = collections.Counter(ch.load_pseudo(pid, "test")["meta"]["level"] for pid in test_ids)

    pe0 = ch.load_pseudo(dev_ids[0], "dev")
    dev_gate_lens = sorted({ch.load_pseudo(pid, "dev")["gate"].size for pid in dev_ids})
    test_gate_lens = sorted({ch.load_pseudo(pid, "test")["gate"].size for pid in test_ids})
    dev_bias_lens = sorted({ch.load_pseudo(pid, "dev")["bias"].size for pid in dev_ids})
    test_bias_lens = sorted({ch.load_pseudo(pid, "test")["bias"].size for pid in test_ids})

    # Real experiments
    exps = ch.list_experiments()
    exp_summary = {}
    for ds, panels in exps.items():
        exp_summary[ds] = {}
        for panel in panels:
            e = ch.load_experiment(ds, panel)
            arrays = {
                k: list(np.shape(v))
                for k, v in e.items()
                if k not in ("meta", "panel_meta")
            }
            exp_summary[ds][panel] = {
                "arrays": arrays,
                "twist_angle_deg": e["panel_meta"].get("twist_angle_deg"),
            }

    manifest = {
        "upstream_git_commits": {
            "cascade-hunters": git_rev(PROJECT_ROOT / "upstream" / "cascade-hunters"),
            "tbg-ipt": git_rev(PROJECT_ROOT / "upstream" / "tbg-ipt"),
        },
        "huggingface_dataset": {
            "repo_id": "omniscale-ai/cascade-hunters",
            "revision": "main",
            "commit_sha": hf_commit_sha,
            "local_path": str(data_root),
            "total_files": len(all_files),
            "total_bytes": total_bytes,
            "top_level": dir_summary,
        },
        "theory_ipt": {
            "count": len(idx),
            "thetas": thetas,
            "eps": eps_vals,
            "w0w1": w_vals,
            "nu_max_unique": nu_max_vals,
            "n_points_unique": n_pts_vals,
            "sample": ipt_sample_shape,
            "missing_points_cascades": [
                {"name": r["name"], "n_points": r["n_points"], "nu_max": r["nu_max"]}
                for r in idx
                if r["n_points"] < 41 or r["nu_max"] < 3.99
            ],
        },
        "theory_qmc": {
            "n_files": len(qmc_files),
            "files": qmc_files,
        },
        "pseudo": {
            "dev_count": len(dev_ids),
            "dev_levels": dict(dev_levels),
            "dev_profiles": dict(dev_profiles),
            "dev_bias_lens": dev_bias_lens,
            "dev_gate_lens": dev_gate_lens,
            "test_count": len(test_ids),
            "test_levels": dict(test_levels),
            "test_bias_lens": test_bias_lens,
            "test_gate_lens": test_gate_lens,
            "test_id_sample": test_ids[:10],
            "sample_dev_meta": pe0["meta"],
        },
        "experiments": exp_summary,
    }
    return manifest


def run_baseline_phase1() -> dict:
    """Reproduce official Baseline on 60 dev spectra with exact timing & diagnostic breakdown."""
    t0 = time.perf_counter()
    B = Baseline()
    t_init = time.perf_counter() - t0

    dev_ids = ch.pseudo_ids("dev")
    answers = load_dev_answers()
    sub = {}
    per_sample = []

    t_load_tot = 0.0
    t_pred_tot = 0.0
    for pid in dev_ids:
        tl0 = time.perf_counter()
        pe = ch.load_pseudo(pid, "dev")
        t_load_tot += time.perf_counter() - tl0

        tp0 = time.perf_counter()
        sc = B.scores(pe["didv"], pe["gate"])
        best = max(sc, key=sc.get)
        r = next(row for row in B.index if row["name"] == best)
        t_pred = time.perf_counter() - tp0
        t_pred_tot += t_pred

        ans = answers[pid]
        ranked = sorted(sc.keys(), key=sc.get, reverse=True)
        true_rank = ranked.index(ans["cascade"]) + 1

        dt = abs(r["theta"] - ans["theta"])
        de = abs(r["eps"] - ans["eps"])
        same_w = abs(r["w0w1"] - ans["w0w1"]) < 1e-6
        exact = int(dt < 1e-6 and de < 1e-6 and same_w)
        near = int(dt <= 0.021 and de <= 1.0001 and same_w)

        sub[pid] = dict(id=pid, theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"])
        per_sample.append({
            "id": pid,
            "level": ans["level"],
            "profile": ans["profile"],
            "true_cascade": ans["cascade"],
            "pred_cascade": best,
            "true_rank": true_rank,
            "best_corr": float(sc[best]),
            "true_corr": float(sc[ans["cascade"]]),
            "exact": exact,
            "near": near,
            "dtheta": round(dt, 4),
            "deps": round(de, 4),
            "same_w": bool(same_w),
            "gate_lo": float(pe["gate"][0]),
            "gate_hi": float(pe["gate"][-1]),
            "n_gate": int(pe["gate"].size),
            "pred_s": t_pred,
        })

    official_scores = score(sub, answers)

    # Compare with published submissions/baseline_dev.csv
    pub_path = PROJECT_ROOT / "upstream" / "cascade-hunters" / "submissions" / "baseline_dev.csv"
    with open(pub_path) as f:
        pub_sub = {r["id"]: r for r in csv.DictReader(f)}
    n_match_pub = sum(
        1 for pid in dev_ids
        if abs(float(pub_sub[pid]["theta"]) - sub[pid]["theta"]) < 1e-6
        and abs(float(pub_sub[pid]["eps"]) - sub[pid]["eps"]) < 1e-6
        and abs(float(pub_sub[pid]["w0w1"]) - sub[pid]["w0w1"]) < 1e-6
    )

    # Breakdown by profile and level
    by_profile = {}
    for prof in sorted({s["profile"] for s in per_sample}):
        xs = [s for s in per_sample if s["profile"] == prof]
        by_profile[prof] = {
            "n": len(xs),
            "exact": sum(s["exact"] for s in xs),
            "near": sum(s["near"] for s in xs),
            "max_true_rank": max(s["true_rank"] for s in xs),
            "ranks_gt_10": sum(1 for s in xs if s["true_rank"] > 10),
        }

    failures = [s for s in per_sample if not s["near"]]

    return {
        "timing_s": {
            "init_86_theories": round(t_init, 4),
            "load_60_dev": round(t_load_tot, 4),
            "predict_60_dev": round(t_pred_tot, 4),
            "ms_per_spectrum": round(1e3 * t_pred_tot / len(dev_ids), 3),
        },
        "matches_published_baseline_dev_csv": f"{n_match_pub}/{len(dev_ids)}",
        "official_scores": official_scores,
        "official_report": report(official_scores),
        "by_profile": by_profile,
        "n_failures_near": len(failures),
        "failures": failures,
        "all_samples": per_sample,
    }


def main():
    hf_sha = sys.argv[1] if len(sys.argv) > 1 else None
    manifest = collect_manifest(hf_commit_sha=hf_sha)
    m_path = PROJECT_ROOT / "work" / "manifest.json"
    m_path.parent.mkdir(parents=True, exist_ok=True)
    m_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {m_path}")

    b_res = run_baseline_phase1()
    b_path = PROJECT_ROOT / "work" / "inference" / "phase1_baseline.json"
    b_path.parent.mkdir(parents=True, exist_ok=True)
    b_path.write_text(json.dumps(b_res, indent=2) + "\n")
    print(b_res["official_report"])
    print("Matches published baseline_dev.csv:", b_res["matches_published_baseline_dev_csv"])
    print("Timing:", b_res["timing_s"])
    print("By profile:", json.dumps(b_res["by_profile"], indent=2))
    print("Failures (near-hit=0):")
    for f in b_res["failures"]:
        print(
            f"  {f['id']} [{f['level']}/{f['profile']}] true={f['true_cascade']} (rank={f['true_rank']}) "
            f"pred={f['pred_cascade']} gate=[{f['gate_lo']:.0f},{f['gate_hi']:.0f}] n={f['n_gate']}"
        )


if __name__ == "__main__":
    main()
