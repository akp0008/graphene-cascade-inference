"""Clean local loader for the Cascade Hunters dataset and upstream package.

Always points `CASCADE_HUNTERS_DATA` at `<repo>/data/cascade-hunters` and adds
`<repo>/upstream/cascade-hunters/src` to `sys.path` without modifying `upstream/`.
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "cascade-hunters"
UPSTREAM_CH_SRC = PROJECT_ROOT / "upstream" / "cascade-hunters" / "src"


def configure_environment(max_threads: int = 4) -> None:
    """Configure thread caps, local dataset path, and upstream import path."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, str(max_threads))
    os.environ.setdefault("CASCADE_HUNTERS_DATA", str(DATA_DIR))
    src_str = str(UPSTREAM_CH_SRC)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)


configure_environment()


def get_ch():
    """Return the imported upstream `cascade_hunters` module."""
    configure_environment()
    import cascade_hunters as ch

    return ch


def load_theory_index() -> list[dict[str, Any]]:
    """Return sorted list of the 86 IPT theory metadata rows."""
    ch = get_ch()
    rows = ch.theory_index()
    return sorted(rows, key=lambda r: r["name"])


def load_all_theories(mirror: bool = True) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load all IPT cascades once into memory."""
    ch = get_ch()
    index = load_theory_index()
    theories = {r["name"]: ch.load_theory(r["name"], mirror=mirror) for r in index}
    return index, theories


def load_dev_split() -> dict[str, dict[str, Any]]:
    """Load all 60 dev pseudo-experiments keyed by id."""
    ch = get_ch()
    return {pid: ch.load_pseudo(pid, "dev") for pid in ch.pseudo_ids("dev")}


def load_test_split() -> dict[str, dict[str, Any]]:
    """Load all 240 test pseudo-experiments keyed by id."""
    ch = get_ch()
    return {pid: ch.load_pseudo(pid, "test") for pid in ch.pseudo_ids("test")}


def load_dev_answers() -> dict[str, dict[str, Any]]:
    """Load dev split ground-truth answers keyed by id."""
    ch = get_ch()
    return ch.dev_answers()


def build_near_hit_matrix(index: list[dict[str, Any]]) -> np.ndarray:
    """Build (N_th, N_th) boolean matrix M[i, j] = True iff prediction j is a near-hit for truth i.

    Matches `cascade_hunters.score.score` exact tolerances:
      |theta_j - theta_i| <= 0.021, |eps_j - eps_i| <= 1.0001, |w0w1_j - w0w1_i| < 1e-6.
    """
    thetas = np.array([r["theta"] for r in index], dtype=np.float64)
    eps = np.array([r["eps"] for r in index], dtype=np.float64)
    ws = np.array([r["w0w1"] for r in index], dtype=np.float64)
    dt = np.abs(thetas[:, None] - thetas[None, :]) <= 0.021
    de = np.abs(eps[:, None] - eps[None, :]) <= 1.0001
    dw = np.abs(ws[:, None] - ws[None, :]) < 1e-6
    return dt & de & dw


def write_submission_csv(
    rows: list[dict[str, Any]],
    path: str | Path,
    include_sigmas: bool = True,
) -> Path:
    """Write a schema-compliant Cascade Hunters submission CSV sorted by id."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["id", "theta", "eps", "w0w1"]
    if include_sigmas:
        fields += ["theta_sigma", "eps_sigma", "w0w1_sigma"]
    sorted_rows = sorted(rows, key=lambda r: r["id"])
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for r in sorted_rows:
            row = {
                "id": str(r["id"]),
                "theta": f"{float(r['theta']):.4f}",
                "eps": f"{float(r['eps']):.4f}",
                "w0w1": f"{float(r['w0w1']):.4f}",
            }
            if include_sigmas:
                row["theta_sigma"] = f"{float(r['theta_sigma']):.5f}"
                row["eps_sigma"] = f"{float(r['eps_sigma']):.5f}"
                row["w0w1_sigma"] = f"{float(r['w0w1_sigma']):.5f}"
            writer.writerow(row)
    return out_path
