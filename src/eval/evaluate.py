"""Standardized leak-free evaluation interface for Cascade Hunters (Challenge 2.3).

Owned exclusively by @verifier.

Usage from Python:
    from src.eval import (
        iter_benchmark_public,
        evaluate_predictions,
        run_benchmark,
        format_evaluation_report,
        validate_submission_csv,
        evaluate_posteriors,
    )

    # Option A: run a callable predict_fn(sample_dict) -> dict(theta, eps, w0w1, ...)
    res = run_benchmark(my_predict_fn, split="val_indep", solver_name="my_solver")
    print(format_evaluation_report(res))

    # Option B: score a CSV or dict/list of predictions
    res = evaluate_predictions("my_preds.csv", split="val_indep", runtime_sec=12.4, solver_name="my_solver")
    print(format_evaluation_report(res))

    # Validate a 240-row test submission CSV before final upload
    check = validate_submission_csv("submission_test.csv", split="test")

Usage from CLI:
    python -m src.eval.evaluate my_preds.csv --split val_indep --runtime 12.4 --name my_solver --json out.json
    python -m src.eval.evaluate submission_test.csv --split test --validate-only
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Union

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_CH_SRC = REPO_ROOT / "upstream" / "cascade-hunters" / "src"
if str(UPSTREAM_CH_SRC) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_CH_SRC))

DEFAULT_DATA_DIR = REPO_ROOT / "data" / "cascade-hunters"
if "CASCADE_HUNTERS_DATA" not in os.environ and DEFAULT_DATA_DIR.exists():
    os.environ["CASCADE_HUNTERS_DATA"] = str(DEFAULT_DATA_DIR)

from cascade_hunters.io import dev_answers, load_pseudo, pseudo_ids, theory_index
from cascade_hunters.score import WEIGHTS as OFFICIAL_WEIGHTS
from cascade_hunters.score import score as official_score_fn

BENCHMARK_ROOT = REPO_ROOT / "work" / "verifier" / "benchmarks"
VERIFIER_RESERVED_SEEDS = (910_001, 910_002, 910_003)

REQUIRED_COLS = ("id", "theta", "eps", "w0w1")
OPTIONAL_SIGMA_COLS = ("theta_sigma", "eps_sigma", "w0w1_sigma")
ALLOWED_HEADERS = (
    list(REQUIRED_COLS),
    list(REQUIRED_COLS) + ["theta_sigma", "eps_sigma"],
    list(REQUIRED_COLS) + list(OPTIONAL_SIGMA_COLS),
)
VALID_W0W1_GRID = (0.7, 0.8, 0.9)


def _ensure_data_env() -> None:
    if "CASCADE_HUNTERS_DATA" not in os.environ and DEFAULT_DATA_DIR.exists():
        os.environ["CASCADE_HUNTERS_DATA"] = str(DEFAULT_DATA_DIR)


def _read_csv_dict(path: Union[str, Path]) -> Dict[str, Dict[str, Any]]:
    with open(path, newline="") as f:
        return {row["id"]: row for row in csv.DictReader(f)}


def iter_benchmark_public(split: str = "val_indep") -> Iterator[Dict[str, Any]]:
    """Yield ONLY public inputs {id, bias, gate, didv, current, meta} for each spectrum in `split`.

    Supported splits: 'dev', 'test', 'val_indep', 'calib_indep', 'val_ood'.
    Never exposes answers.csv or truth.json.
    """
    _ensure_data_env()
    if split in ("dev", "test"):
        for pid in pseudo_ids(split):
            pe = load_pseudo(pid, split)
            yield {
                "id": pid,
                "bias": pe["bias"],
                "gate": pe["gate"],
                "didv": pe["didv"],
                "current": pe["current"],
                "meta": pe["meta"],
            }
        return

    npz_path = BENCHMARK_ROOT / split / "public_spectra.npz"
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Benchmark split '{split}' not found at {npz_path}. Run `python -m src.eval.generate_benchmarks` first."
        )
    with np.load(npz_path, allow_pickle=False) as z:
        ids = [str(x) for x in z["__ids__"].tolist()]
        for pid in ids:
            yield {
                "id": pid,
                "bias": z[f"{pid}__bias"].astype(float),
                "gate": z[f"{pid}__gate"].astype(float),
                "didv": z[f"{pid}__didv"].astype(float),
                "current": z[f"{pid}__current"].astype(float),
                "meta": json.loads(str(z[f"{pid}__meta"])),
            }


def load_benchmark_public(split: str = "val_indep") -> List[Dict[str, Any]]:
    """Return list of public sample dicts for `split`."""
    return list(iter_benchmark_public(split))


def expected_split_ids(split: str) -> List[str]:
    _ensure_data_env()
    if split in ("dev", "test"):
        return list(pseudo_ids(split))
    npz_path = BENCHMARK_ROOT / split / "public_spectra.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Benchmark split '{split}' not found at {npz_path}.")
    with np.load(npz_path, allow_pickle=False) as z:
        return [str(x) for x in z["__ids__"].tolist()]


def load_benchmark_answers(split: str = "val_indep") -> Dict[str, Dict[str, Any]]:
    """Load ground-truth answers dict for labelled splits ('dev', 'val_indep', 'calib_indep', 'val_ood')."""
    _ensure_data_env()
    if split == "test":
        raise ValueError("Split 'test' has no ground-truth answers.")
    if split == "dev":
        return dev_answers()
    ans_path = BENCHMARK_ROOT / split / "answers.csv"
    if not ans_path.exists():
        raise FileNotFoundError(f"Answers for split '{split}' not found at {ans_path}.")
    out: Dict[str, Dict[str, Any]] = {}
    with open(ans_path, newline="") as f:
        for r in csv.DictReader(f):
            for k in ("theta", "eps", "w0w1"):
                r[k] = float(r[k])
            out[r["id"]] = r
    return out


def _load_cached_baseline(split: str) -> Optional[Dict[str, Dict[str, Any]]]:
    base_csv = BENCHMARK_ROOT / split / "baseline_predictions.csv"
    if base_csv.exists():
        return _read_csv_dict(base_csv)
    if split == "dev":
        upstream_dev_csv = REPO_ROOT / "upstream" / "cascade-hunters" / "submissions" / "baseline_dev.csv"
        if upstream_dev_csv.exists():
            return _read_csv_dict(upstream_dev_csv)
    return None


def _normalize_predictions(
    predictions: Union[str, Path, Mapping[str, Mapping[str, Any]], Sequence[Mapping[str, Any]]],
) -> Dict[str, Dict[str, Any]]:
    if isinstance(predictions, (str, Path)):
        return _read_csv_dict(predictions)
    if isinstance(predictions, Mapping):
        return {str(k): dict(v) for k, v in predictions.items()}
    if isinstance(predictions, Sequence):
        return {str(row["id"]): dict(row) for row in predictions}
    raise TypeError(f"Unsupported predictions type: {type(predictions)}")


def validate_submission_csv(
    csv_path: Union[str, Path],
    split: str = "test",
    expected_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Strict schema, ID, finiteness, range, and discrete-w0w1 audit of a submission CSV."""
    path = Path(csv_path)
    errors: List[str] = []
    warnings: List[str] = []

    if not path.exists():
        return {"valid": False, "errors": [f"File does not exist: {path}"], "warnings": []}

    with open(path, newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            return {"valid": False, "errors": ["CSV file is empty"], "warnings": []}
        rows = list(reader)

    if header not in ALLOWED_HEADERS:
        errors.append(
            f"Invalid CSV header {header}. Official allowed headers: "
            f"{ALLOWED_HEADERS[0]} or {ALLOWED_HEADERS[2]} (or 6-col without w0w1_sigma)."
        )

    exp_ids = list(expected_ids) if expected_ids is not None else expected_split_ids(split)
    exp_set = set(exp_ids)

    seen_ids: List[str] = []
    has_sigmas = "theta_sigma" in header and "eps_sigma" in header
    has_w_sigma = "w0w1_sigma" in header
    col_idx = {name: i for i, name in enumerate(header)}

    off_grid_w0w1 = 0
    non_positive_sigmas = 0

    for line_no, raw in enumerate(rows, start=2):
        if len(raw) != len(header):
            errors.append(f"Line {line_no}: expected {len(header)} columns, got {len(raw)}")
            continue
        pid = raw[col_idx["id"]].strip()
        seen_ids.append(pid)

        for req in ("theta", "eps", "w0w1"):
            val_str = raw[col_idx[req]].strip()
            if val_str == "":
                errors.append(f"Line {line_no} ({pid}): empty required column '{req}'")
                continue
            try:
                val = float(val_str)
            except ValueError:
                errors.append(f"Line {line_no} ({pid}): non-numeric '{req}'='{val_str}'")
                continue
            if not math.isfinite(val):
                errors.append(f"Line {line_no} ({pid}): non-finite '{req}'={val}")
                continue
            if req == "theta" and not (0.90 <= val <= 1.25):
                warnings.append(f"Line {line_no} ({pid}): theta={val} outside expected [0.90, 1.25] deg")
            if req == "eps" and not (1.0 <= val <= 20.0):
                warnings.append(f"Line {line_no} ({pid}): eps={val} outside expected [1.0, 20.0]")
            if req == "w0w1" and min(abs(val - g) for g in VALID_W0W1_GRID) >= 1e-6:
                off_grid_w0w1 += 1

        if has_sigmas:
            ts_str = raw[col_idx["theta_sigma"]].strip()
            es_str = raw[col_idx["eps_sigma"]].strip()
            if (ts_str == "") != (es_str == ""):
                errors.append(f"Line {line_no} ({pid}): only one of theta_sigma/eps_sigma provided")
            elif ts_str != "":
                try:
                    ts, es = float(ts_str), float(es_str)
                    if not (math.isfinite(ts) and math.isfinite(es)):
                        errors.append(f"Line {line_no} ({pid}): non-finite sigma ({ts}, {es})")
                    elif ts < 0 or es < 0:
                        errors.append(f"Line {line_no} ({pid}): negative sigma ({ts}, {es})")
                    elif ts == 0 or es == 0:
                        non_positive_sigmas += 1
                except ValueError:
                    errors.append(f"Line {line_no} ({pid}): non-numeric sigma ({ts_str}, {es_str})")

        if has_w_sigma:
            ws_str = raw[col_idx["w0w1_sigma"]].strip()
            if ws_str != "":
                try:
                    ws = float(ws_str)
                    if not math.isfinite(ws) or ws < 0:
                        errors.append(f"Line {line_no} ({pid}): invalid w0w1_sigma={ws_str}")
                except ValueError:
                    errors.append(f"Line {line_no} ({pid}): non-numeric w0w1_sigma={ws_str}")

    if len(seen_ids) != len(set(seen_ids)):
        dups = sorted({x for x in seen_ids if seen_ids.count(x) > 1})
        errors.append(f"Duplicate IDs found ({len(dups)}): {dups[:5]}")

    seen_set = set(seen_ids)
    missing = sorted(exp_set - seen_set)
    extra = sorted(seen_set - exp_set)
    if missing:
        errors.append(f"Missing {len(missing)} expected IDs (first 5: {missing[:5]})")
    if extra:
        errors.append(f"Unexpected {len(extra)} extra IDs (first 5: {extra[:5]})")
    if len(rows) != len(exp_ids):
        errors.append(f"Row count mismatch: got {len(rows)}, expected {len(exp_ids)}")

    if off_grid_w0w1 > 0:
        warnings.append(
            f"CRITICAL SCORING WARNING: {off_grid_w0w1} rows have w0w1 not within 1e-6 of {VALID_W0W1_GRID}; "
            f"`score.py` checks `abs(w - wa) < 1e-6`, so off-grid w0w1 ALWAYS scores 0 near-hit and 0 exact-hit!"
        )
    if non_positive_sigmas > 0:
        warnings.append(
            f"{non_positive_sigmas} rows have zero theta_sigma or eps_sigma (any non-zero error will fail 2-sigma coverage)."
        )

    return {
        "valid": len(errors) == 0,
        "split": split,
        "n_rows": len(rows),
        "n_expected": len(exp_ids),
        "header": header,
        "has_uncertainties": has_sigmas,
        "errors": errors,
        "warnings": warnings,
    }


def _agg_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        return {}
    present = [r for r in records if not r["missing"]]
    m = len(present)
    exact_rate = sum(r["exact"] for r in present) / n
    near_rate = sum(r["near"] for r in present) / n
    if m == 0:
        return {"n": n, "missing": n, "exact": 0.0, "near": 0.0}

    dts = np.array([r["dtheta"] for r in present], dtype=float)
    des = np.array([r["deps"] for r in present], dtype=float)
    dws = np.array([r["dw0w1"] for r in present], dtype=float)
    same_ws = np.array([r["same_w"] for r in present], dtype=float)

    cov_list = [r["cover_2sigma"] for r in present if r["cover_2sigma"] is not None]
    out = {
        "n": n,
        "missing": n - m,
        "exact": float(exact_rate),
        "near": float(near_rate),
        "w0w1_acc": float(np.mean(same_ws)),
        "mae_theta": float(np.mean(dts)),
        "rmse_theta": float(np.sqrt(np.mean(dts ** 2))),
        "mae_eps": float(np.mean(des)),
        "rmse_eps": float(np.sqrt(np.mean(des ** 2))),
        "mae_w0w1": float(np.mean(dws)),
        "rmse_w0w1": float(np.sqrt(np.mean(dws ** 2))),
        "coverage_2sigma": float(np.mean(cov_list)) if cov_list else None,
    }
    return out


def _auroc_binary(y_true: np.ndarray, scores: np.ndarray) -> Optional[float]:
    """Exact rank-based AUROC (no sklearn dependency required) for binary failure detection."""
    pos = y_true == 1
    neg = y_true == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return None
    # Mann-Whitney U with tie handling
    order = np.argsort(scores)
    sorted_s = scores[order]
    ranks = np.empty(len(scores), dtype=float)
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    u = ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def evaluate_predictions(
    predictions: Union[str, Path, Mapping[str, Mapping[str, Any]], Sequence[Mapping[str, Any]]],
    split: str = "val_indep",
    runtime_sec: Optional[float] = None,
    solver_name: str = "solver",
    baseline_predictions: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Comprehensive evaluation of solver predictions on `split` ('dev', 'val_indep', 'calib_indep', 'val_ood')."""
    sub = _normalize_predictions(predictions)
    ans = load_benchmark_answers(split)
    base_sub = dict(baseline_predictions) if baseline_predictions is not None else _load_cached_baseline(split)

    # Parity check with official cascade_hunters.score.score
    official_res = official_score_fn(sub, ans)

    records: List[Dict[str, Any]] = []
    for pid in sorted(ans.keys()):
        a = ans[pid]
        s = sub.get(pid)
        lev = a["level"]
        prof = a.get("profile", "unknown")
        wt = OFFICIAL_WEIGHTS.get(lev, 1)

        ta, ea, wa = float(a["theta"]), float(a["eps"]), float(a["w0w1"])
        rec: Dict[str, Any] = {
            "id": pid,
            "level": lev,
            "profile": prof,
            "weight": wt,
            "true_theta": ta,
            "true_eps": ea,
            "true_w0w1": wa,
            "true_cascade": a.get("cascade"),
        }

        if s is None:
            rec.update(
                missing=True,
                exact=0,
                near=0,
                same_w=0,
                dtheta=None,
                deps=None,
                dw0w1=None,
                cover_2sigma=None,
                theta_sigma=None,
                eps_sigma=None,
                w0w1_sigma=None,
            )
        else:
            t, e, w = float(s["theta"]), float(s["eps"]), float(s["w0w1"])
            dt, de, dw = abs(t - ta), abs(e - ea), abs(w - wa)
            same_w = int(dw < 1e-6)
            exact = int(dt < 1e-6 and de < 1e-6 and bool(same_w))
            near = int(dt <= 0.021 and de <= 1.0001 and bool(same_w))

            ts_raw, es_raw, ws_raw = s.get("theta_sigma"), s.get("eps_sigma"), s.get("w0w1_sigma")
            ts = float(ts_raw) if ts_raw not in (None, "") else None
            es = float(es_raw) if es_raw not in (None, "") else None
            ws = float(ws_raw) if ws_raw not in (None, "") else None
            cov2 = (
                int(dt <= 2.0 * ts + 1e-9 and de <= 2.0 * es + 1e-9)
                if (ts is not None and es is not None)
                else None
            )
            rec.update(
                missing=False,
                pred_theta=t,
                pred_eps=e,
                pred_w0w1=w,
                exact=exact,
                near=near,
                same_w=same_w,
                dtheta=dt,
                deps=de,
                dw0w1=dw,
                cover_2sigma=cov2,
                theta_sigma=ts,
                eps_sigma=es,
                w0w1_sigma=ws,
            )

        if base_sub is not None and pid in base_sub:
            bs = base_sub[pid]
            bt, be, bw = float(bs["theta"]), float(bs["eps"]), float(bs["w0w1"])
            b_same_w = abs(bw - wa) < 1e-6
            rec["base_exact"] = int(abs(bt - ta) < 1e-6 and abs(be - ea) < 1e-6 and b_same_w)
            rec["base_near"] = int(abs(bt - ta) <= 0.021 and abs(be - ea) <= 1.0001 and b_same_w)
        records.append(rec)

    by_level: Dict[str, Dict[str, Any]] = {}
    for lev in ("easy", "medium", "hard"):
        lev_recs = [r for r in records if r["level"] == lev]
        if lev_recs:
            by_level[lev] = _agg_records(lev_recs)

    profiles_present = sorted({r["profile"] for r in records})
    by_profile: Dict[str, Dict[str, Any]] = {}
    for prof in profiles_present:
        p_recs = [r for r in records if r["profile"] == prof]
        agg = _agg_records(p_recs)
        w_sum = sum(r["weight"] for r in p_recs)
        agg["weighted_near"] = float(sum(r["weight"] * r["near"] for r in p_recs) / w_sum) if w_sum else 0.0
        agg["weighted_exact"] = float(sum(r["weight"] * r["exact"] for r in p_recs) / w_sum) if w_sum else 0.0
        by_profile[prof] = agg

    by_level_profile: Dict[str, Dict[str, Any]] = {}
    for lev in ("easy", "medium", "hard"):
        for prof in profiles_present:
            cell = [r for r in records if r["level"] == lev and r["profile"] == prof]
            if cell:
                by_level_profile[f"{lev}/{prof}"] = _agg_records(cell)

    overall_agg = _agg_records(records)
    w_levels = sum(OFFICIAL_WEIGHTS.get(l, 1) for l in by_level)
    weighted_near = (
        sum(OFFICIAL_WEIGHTS.get(l, 1) * by_level[l]["near"] for l in by_level) / w_levels if w_levels else 0.0
    )
    weighted_exact = (
        sum(OFFICIAL_WEIGHTS.get(l, 1) * by_level[l]["exact"] for l in by_level) / w_levels if w_levels else 0.0
    )
    assert abs(weighted_near - official_res["overall"]) < 1e-12, "Mismatch with official score.py!"

    # Uncertainty calibration diagnostics
    unc_recs = [r for r in records if not r["missing"] and r["theta_sigma"] is not None and r["eps_sigma"] is not None]
    uncertainty_metrics: Optional[Dict[str, Any]] = None
    if unc_recs:
        dts = np.array([r["dtheta"] for r in unc_recs])
        des = np.array([r["deps"] for r in unc_recs])
        tss = np.maximum(np.array([r["theta_sigma"] for r in unc_recs]), 1e-9)
        ess = np.maximum(np.array([r["eps_sigma"] for r in unc_recs]), 1e-9)
        misses = np.array([1 - r["near"] for r in unc_recs], dtype=int)
        norm_unc = np.hypot(tss / 0.02, ess / 1.0)

        uncertainty_metrics = {
            "n_with_sigma": len(unc_recs),
            "joint_coverage_2sigma": float(np.mean([r["cover_2sigma"] for r in unc_recs])),
            "theta_coverage_1sigma": float(np.mean(dts <= 1.0 * tss + 1e-9)),
            "theta_coverage_2sigma": float(np.mean(dts <= 2.0 * tss + 1e-9)),
            "eps_coverage_1sigma": float(np.mean(des <= 1.0 * ess + 1e-9)),
            "eps_coverage_2sigma": float(np.mean(des <= 2.0 * ess + 1e-9)),
            "mean_theta_sigma": float(np.mean(tss)),
            "mean_eps_sigma": float(np.mean(ess)),
            "z_rms_theta": float(np.sqrt(np.mean((dts / tss) ** 2))),
            "z_rms_eps": float(np.sqrt(np.mean((des / ess) ** 2))),
            "miss_detection_auroc": _auroc_binary(misses, norm_unc),
        }

    # Paired comparison against official Baseline
    paired_vs_baseline: Optional[Dict[str, Any]] = None
    if base_sub is not None and all("base_near" in r for r in records):
        base_official = official_score_fn(base_sub, ans)
        wins = [r["id"] for r in records if r["near"] == 1 and r["base_near"] == 0]
        losses = [r["id"] for r in records if r["near"] == 0 and r["base_near"] == 1]
        both_hit = sum(1 for r in records if r["near"] == 1 and r["base_near"] == 1)
        both_miss = sum(1 for r in records if r["near"] == 0 and r["base_near"] == 0)

        exact_wins = sum(1 for r in records if r["exact"] == 1 and r["base_exact"] == 0)
        exact_losses = sum(1 for r in records if r["exact"] == 0 and r["base_exact"] == 1)

        noisy_tip_losses = [
            r["id"] for r in records if r["profile"] == "noisy-tip" and r["near"] == 0 and r["base_near"] == 1
        ]
        warm_broad_losses = [
            r["id"] for r in records if r["profile"] == "warm-broad" and r["near"] == 0 and r["base_near"] == 1
        ]

        # Stratified paired bootstrap 95% CI on delta_weighted_near
        rng_boot = np.random.default_rng(20261218)
        n_boot = 2000
        lev_arrays = {}
        for lev in by_level:
            lr = [r for r in records if r["level"] == lev]
            lev_arrays[lev] = np.array([r["near"] - r["base_near"] for r in lr], dtype=float)
        boot_deltas = np.zeros(n_boot, dtype=float)
        for lev, diffs in lev_arrays.items():
            wt = OFFICIAL_WEIGHTS.get(lev, 1) / w_levels
            idx_b = rng_boot.integers(0, len(diffs), size=(n_boot, len(diffs)))
            boot_deltas += wt * diffs[idx_b].mean(axis=1)
        ci_low, ci_high = np.percentile(boot_deltas, [2.5, 97.5])

        per_profile_paired = {}
        for prof in profiles_present:
            pr = [r for r in records if r["profile"] == prof]
            per_profile_paired[prof] = {
                "solver_near_hits": sum(r["near"] for r in pr),
                "baseline_near_hits": sum(r["base_near"] for r in pr),
                "n": len(pr),
                "near_wins": sum(1 for r in pr if r["near"] == 1 and r["base_near"] == 0),
                "near_losses": sum(1 for r in pr if r["near"] == 0 and r["base_near"] == 1),
            }

        paired_vs_baseline = {
            "baseline_weighted_near": float(base_official["overall"]),
            "delta_weighted_near": float(weighted_near - base_official["overall"]),
            "ci95_delta_weighted_near": [float(ci_low), float(ci_high)],
            "near_wins_count": len(wins),
            "near_losses_count": len(losses),
            "near_both_hit": both_hit,
            "near_both_miss": both_miss,
            "near_win_ids": wins,
            "near_loss_ids": losses,
            "exact_wins_count": exact_wins,
            "exact_losses_count": exact_losses,
            "regression_noisy_tip": len(noisy_tip_losses) > 0,
            "noisy_tip_loss_ids": noisy_tip_losses,
            "regression_warm_broad": len(warm_broad_losses) > 0,
            "warm_broad_loss_ids": warm_broad_losses,
            "by_profile": per_profile_paired,
        }

    n_total = len(records)
    runtime_metrics = None
    if runtime_sec is not None:
        ms_per = 1000.0 * runtime_sec / max(n_total, 1)
        runtime_metrics = {
            "total_runtime_sec": float(runtime_sec),
            "ms_per_spectrum": float(ms_per),
            "projected_240_test_sec": float(240.0 * runtime_sec / max(n_total, 1)),
        }

    failing_ids = [r["id"] for r in records if r["near"] == 0]

    return {
        "solver_name": solver_name,
        "split": split,
        "n_total": n_total,
        "missing": overall_agg.get("missing", 0),
        "overall_weighted_near": float(weighted_near),
        "overall_unweighted_near": float(overall_agg["near"]),
        "overall_weighted_exact": float(weighted_exact),
        "overall_unweighted_exact": float(overall_agg["exact"]),
        "overall_w0w1_acc": float(overall_agg.get("w0w1_acc", 0.0)),
        "mae_theta": overall_agg.get("mae_theta"),
        "rmse_theta": overall_agg.get("rmse_theta"),
        "mae_eps": overall_agg.get("mae_eps"),
        "rmse_eps": overall_agg.get("rmse_eps"),
        "mae_w0w1": overall_agg.get("mae_w0w1"),
        "rmse_w0w1": overall_agg.get("rmse_w0w1"),
        "coverage_2sigma": overall_agg.get("coverage_2sigma"),
        "by_level": by_level,
        "by_profile": by_profile,
        "by_level_profile": by_level_profile,
        "uncertainty": uncertainty_metrics,
        "paired_vs_baseline": paired_vs_baseline,
        "runtime": runtime_metrics,
        "failing_ids": failing_ids,
    }


def run_benchmark(
    predict_fn: Callable[[Dict[str, Any]], Mapping[str, Any]],
    split: str = "val_indep",
    solver_name: str = "solver",
    save_csv: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Run `predict_fn(public_sample_dict)` across `split`, measure wall-clock time, and evaluate."""
    samples = load_benchmark_public(split)
    preds: Dict[str, Dict[str, Any]] = {}
    t0 = time.perf_counter()
    for sample in samples:
        out = dict(predict_fn(sample))
        out["id"] = sample["id"]
        preds[sample["id"]] = out
    elapsed = time.perf_counter() - t0

    if save_csv is not None:
        has_sig = any(p.get("theta_sigma") not in (None, "") for p in preds.values())
        has_wsig = any(p.get("w0w1_sigma") not in (None, "") for p in preds.values())
        cols = list(REQUIRED_COLS)
        if has_sig:
            cols += ["theta_sigma", "eps_sigma"]
        if has_wsig:
            cols += ["w0w1_sigma"]
        save_p = Path(save_csv)
        save_p.parent.mkdir(parents=True, exist_ok=True)
        with open(save_p, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            writer.writeheader()
            for pid in sorted(preds):
                writer.writerow(preds[pid])

    if split == "test":
        return {"solver_name": solver_name, "split": "test", "n_total": len(preds), "runtime_sec": elapsed}
    return evaluate_predictions(preds, split=split, runtime_sec=elapsed, solver_name=solver_name)


def evaluate_posteriors(
    prob_matrix: np.ndarray,
    cascade_names: Sequence[str],
    ids: Sequence[str],
    split: str = "val_indep",
    exact_tiebreak: float = 0.02,
) -> Dict[str, Any]:
    """Evaluate an (N, 86) posterior probability matrix over the 86 theory cascades.

    Computes NLL, Brier score, Top-{1,3,5,10} cascade recall, ECE, and compares MAP vs
    Bayes-optimal Expected Near-Hit Utility decision rule U(q) over the 86 grid candidates
    AND over the full 6x7x3 = 126 discrete coordinate lattice.
    """
    _ensure_data_env()
    P = np.asarray(prob_matrix, dtype=float)
    assert P.shape == (len(ids), len(cascade_names)), f"Shape mismatch: {P.shape}"
    P = np.clip(P, 1e-15, None)
    P = P / P.sum(axis=1, keepdims=True)

    idx_map = {r["name"]: r for r in theory_index()}
    thetas = np.array([float(idx_map[n]["theta"]) for n in cascade_names])
    epss = np.array([float(idx_map[n]["eps"]) for n in cascade_names])
    ws = np.array([float(idx_map[n]["w0w1"]) for n in cascade_names])
    name_to_col = {n: j for j, n in enumerate(cascade_names)}

    # Near-hit compatibility kernel K_86 (86 x 86): K[q, i] = 1 iff q near-hits true i
    K86 = (
        (np.abs(thetas[:, None] - thetas[None, :]) <= 0.021)
        & (np.abs(epss[:, None] - epss[None, :]) <= 1.0001)
        & (np.abs(ws[:, None] - ws[None, :]) < 1e-6)
    ).astype(float)

    ans = load_benchmark_answers(split)
    true_cols = np.array([name_to_col[ans[pid]["cascade"]] for pid in ids], dtype=int)
    p_true = P[np.arange(len(ids)), true_cols]
    nll = float(-np.mean(np.log(p_true)))

    onehot = np.zeros_like(P)
    onehot[np.arange(len(ids)), true_cols] = 1.0
    brier = float(np.mean(np.sum((P - onehot) ** 2, axis=1)))

    order = np.argsort(-P, axis=1)
    ranks = np.where(order == true_cols[:, None])[1] + 1
    topk = {f"top{k}_recall": float(np.mean(ranks <= k)) for k in (1, 3, 5, 10)}

    # ECE (10 bins on top-1 confidence)
    conf = P.max(axis=1)
    acc1 = (order[:, 0] == true_cols).astype(float)
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (conf > b0) & (conf <= b1) if b0 > 0 else (conf >= b0) & (conf <= b1)
        if np.any(mask):
            ece += (mask.sum() / len(conf)) * abs(float(acc1[mask].mean() - conf[mask].mean()))

    # MAP vs Bayes Expected Near-Hit Utility over 86 grid points AND full 6x7x3=126 discrete lattice
    # (Critical: for w0w1 in {0.7, 0.9}, only even eps {4,6,8,10} exist in the 86 cascades, so odd eps {5,7,9}
    #  on the 126-lattice act as legal near-hit bridge actions spanning both eps-1 and eps+1!)
    map_idx = order[:, 0]
    util86 = P @ K86.T + exact_tiebreak * P  # Pareto tie-break preserves exact hits on >=98% confident boundary points
    eu_idx = np.argmax(util86, axis=1)

    lat_pts = [
        (round(t, 2), float(e), round(w, 1))
        for t in (1.00, 1.02, 1.04, 1.06, 1.08, 1.10)
        for e in (4, 5, 6, 7, 8, 9, 10)
        for w in (0.7, 0.8, 0.9)
    ]
    lat_t = np.array([x[0] for x in lat_pts])
    lat_e = np.array([x[1] for x in lat_pts])
    lat_w = np.array([x[2] for x in lat_pts])
    K126 = (
        (np.abs(lat_t[:, None] - thetas[None, :]) <= 0.021)
        & (np.abs(lat_e[:, None] - epss[None, :]) <= 1.0001)
        & (np.abs(lat_w[:, None] - ws[None, :]) < 1e-6)
    ).astype(float)
    exact126 = (
        (np.abs(lat_t[:, None] - thetas[None, :]) < 1e-6)
        & (np.abs(lat_e[:, None] - epss[None, :]) < 1e-6)
        & (np.abs(lat_w[:, None] - ws[None, :]) < 1e-6)
    ).astype(float)
    util126 = P @ K126.T + exact_tiebreak * (P @ exact126.T)
    eu126_idx = np.argmax(util126, axis=1)

    # Posterior standard deviations (with discrete half-step floor 0.005 deg, 0.25 eps)
    mean_t = P @ thetas
    mean_e = P @ epss
    std_t = np.sqrt(np.maximum(0.0, np.sum(P * (thetas[None, :] - mean_t[:, None]) ** 2, axis=1)) + 0.005 ** 2)
    std_e = np.sqrt(np.maximum(0.0, np.sum(P * (epss[None, :] - mean_e[:, None]) ** 2, axis=1)) + 0.25 ** 2)

    map_preds, eu_preds, eu126_preds = {}, {}, {}
    for row_i, pid in enumerate(ids):
        mi, ei, li = int(map_idx[row_i]), int(eu_idx[row_i]), int(eu126_idx[row_i])
        map_preds[pid] = dict(
            id=pid,
            theta=thetas[mi],
            eps=epss[mi],
            w0w1=ws[mi],
            theta_sigma=float(std_t[row_i]),
            eps_sigma=float(std_e[row_i]),
        )
        eu_preds[pid] = dict(
            id=pid,
            theta=thetas[ei],
            eps=epss[ei],
            w0w1=ws[ei],
            theta_sigma=float(std_t[row_i]),
            eps_sigma=float(std_e[row_i]),
        )
        eu126_preds[pid] = dict(
            id=pid,
            theta=lat_t[li],
            eps=lat_e[li],
            w0w1=lat_w[li],
            theta_sigma=float(std_t[row_i]),
            eps_sigma=float(std_e[row_i]),
        )

    map_eval = evaluate_predictions(map_preds, split=split, solver_name="MAP")
    eu_eval = evaluate_predictions(eu_preds, split=split, solver_name="Bayes_Expected_NearHit_86")
    eu126_eval = evaluate_predictions(eu126_preds, split=split, solver_name="Bayes_Expected_NearHit_126Lattice")

    return {
        "split": split,
        "nll": nll,
        "brier": brier,
        "ece_top1": float(ece),
        **topk,
        "map_weighted_near": map_eval["overall_weighted_near"],
        "map_unweighted_exact": map_eval["overall_unweighted_exact"],
        "bayes_eu_weighted_near": eu_eval["overall_weighted_near"],
        "bayes_eu_unweighted_exact": eu_eval["overall_unweighted_exact"],
        "bayes_eu126_weighted_near": eu126_eval["overall_weighted_near"],
        "bayes_eu126_unweighted_exact": eu126_eval["overall_unweighted_exact"],
        "delta_eu86_minus_map_weighted_near": float(
            eu_eval["overall_weighted_near"] - map_eval["overall_weighted_near"]
        ),
        "delta_eu126_minus_map_weighted_near": float(
            eu126_eval["overall_weighted_near"] - map_eval["overall_weighted_near"]
        ),
        "n_changed_decisions_86": int(np.sum(map_idx != eu_idx)),
        "n_off86_bridge_decisions_126": int(np.sum(exact126[eu126_idx].sum(axis=1) == 0)),
    }


def format_evaluation_report(res: Dict[str, Any]) -> str:
    """Human-readable summary table for terminal and swarm board posts."""
    lines = [
        f"=== Evaluation Report: {res['solver_name']} on [{res['split']}] (n={res['n_total']}, missing={res['missing']}) ===",
        f"Overall Weighted Near-Hit (1:2:3): {res['overall_weighted_near']:.4f}  "
        f"(Unweighted Near: {res['overall_unweighted_near']:.4f} | "
        f"Weighted Exact: {res['overall_weighted_exact']:.4f} | Unweighted Exact: {res['overall_unweighted_exact']:.4f})",
        f"Param Errors: theta MAE={res['mae_theta']:.4f} deg (RMSE={res['rmse_theta']:.4f}) | "
        f"eps MAE={res['mae_eps']:.3f} (RMSE={res['rmse_eps']:.3f}) | w0/w1 Acc={res['overall_w0w1_acc']:.4f}",
    ]
    if res.get("runtime"):
        rt = res["runtime"]
        lines.append(
            f"Runtime: {rt['total_runtime_sec']:.2f}s total ({rt['ms_per_spectrum']:.1f} ms/spectrum; "
            f"projected 240-test: {rt['projected_240_test_sec']:.1f}s)"
        )
    if res.get("uncertainty"):
        u = res["uncertainty"]
        auroc_str = "-" if u["miss_detection_auroc"] is None else f"{u['miss_detection_auroc']:.3f}"
        lines.append(
            f"Uncertainty (n={u['n_with_sigma']}): Joint 2s-cov={u['joint_coverage_2sigma']:.3f} "
            f"(theta 2s={u['theta_coverage_2sigma']:.3f}, eps 2s={u['eps_coverage_2sigma']:.3f}) | "
            f"mean_sig=({u['mean_theta_sigma']:.4f}, {u['mean_eps_sigma']:.2f}) | miss-AUROC={auroc_str}"
        )

    lines.append("\nBy Difficulty Level:")
    lines.append("  level     n   exact    near   |dtheta|   |deps|  w0w1_acc  cover2s")
    for lev in ("easy", "medium", "hard"):
        if lev in res["by_level"]:
            r = res["by_level"][lev]
            cov = "-" if r["coverage_2sigma"] is None else f"{r['coverage_2sigma']:.3f}"
            lines.append(
                f"  {lev:7s} {r['n']:3d}  {r['exact']:.4f}  {r['near']:.4f}    "
                f"{r['mae_theta']:.4f}    {r['mae_eps']:.3f}    {r['w0w1_acc']:.4f}  {cov:>7s}"
            )

    lines.append("\nBy Distortion Profile:")
    lines.append("  profile               n   w_near    near   exact   |dtheta|   |deps|")
    for prof, r in res["by_profile"].items():
        lines.append(
            f"  {prof:19s} {r['n']:3d}   {r['weighted_near']:.4f}  {r['near']:.4f}  {r['exact']:.4f}    "
            f"{r['mae_theta']:.4f}    {r['mae_eps']:.3f}"
        )

    if res.get("paired_vs_baseline"):
        p = res["paired_vs_baseline"]
        ci = p["ci95_delta_weighted_near"]
        lines.append(
            f"\nPaired vs Official Baseline (base={p['baseline_weighted_near']:.4f}): "
            f"delta={p['delta_weighted_near']:+.4f} (95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}]) | "
            f"Near Wins/Losses: +{p['near_wins_count']} / -{p['near_losses_count']} "
            f"(Exact +{p['exact_wins_count']} / -{p['exact_losses_count']})"
        )
        if p["regression_noisy_tip"] or p["regression_warm_broad"]:
            lines.append(
                f"  [REGRESSION ALERT] noisy-tip losses={p['noisy_tip_loss_ids']} | "
                f"warm-broad losses={p['warm_broad_loss_ids']}"
            )
        else:
            lines.append("  [REGRESSION CHECK PASSED] Zero near-hit losses vs baseline on noisy-tip and warm-broad.")

    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate or validate Cascade Hunters predictions.")
    ap.add_argument("csv_path", help="Path to submission/prediction CSV")
    ap.add_argument("--split", default="val_indep", choices=["dev", "test", "val_indep", "calib_indep", "val_ood"])
    ap.add_argument("--runtime", type=float, default=None, help="Wall-clock runtime in seconds")
    ap.add_argument("--name", default="solver", help="Solver display name")
    ap.add_argument("--validate-only", action="store_true", help="Only run CSV schema/range validation")
    ap.add_argument("--json", default=None, help="Optional path to write full JSON metrics")
    args = ap.parse_args()

    v = validate_submission_csv(args.csv_path, split=args.split)
    if not v["valid"]:
        print("CSV VALIDATION FAILED:", file=sys.stderr)
        for e in v["errors"]:
            print(f"  ERROR: {e}", file=sys.stderr)
        sys.exit(1)
    for w in v["warnings"]:
        print(f"  WARNING: {w}", file=sys.stderr)

    if args.validate_only or args.split == "test":
        print(json.dumps(v, indent=2))
        return

    res = evaluate_predictions(args.csv_path, split=args.split, runtime_sec=args.runtime, solver_name=args.name)
    print(format_evaluation_report(res))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
