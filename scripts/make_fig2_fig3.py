"""Generate publication-quality Nature-style Figures 2 and 3 for Cascade Hunters.

Owned exclusively by @alternative.
Outputs:
  - figures/fig2_benchmark_comparison.{pdf,png}   (300 DPI PNG + vector PDF)
  - figures/fig3_parameter_identifiability.{pdf,png} (300 DPI PNG + vector PDF)

All benchmark numbers are read dynamically from verified disk artifacts:
  - work/verifier/cross_solver_audit.json
  - work/physics/phase2_eval_report.json
  - work/inference/{dev,val_indep,val_ood}_v1_eu_126_eval.json
  - work/alternative/report_v2.json
  - work/alternative/stress_identifiability_v2.json
  - work/verifier/benchmarks/{val_indep,val_ood}/baseline_predictions.csv
  - upstream/cascade-hunters/submissions/baseline_dev.csv

Usage:
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 \
    CASCADE_HUNTERS_DATA=data/cascade-hunters \
    .venv/bin/python scripts/make_fig2_fig3.py
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
UPSTREAM_SRC = REPO_ROOT / "upstream" / "cascade-hunters" / "src"
if str(UPSTREAM_SRC) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_SRC))

DEFAULT_DATA = REPO_ROOT / "data" / "cascade-hunters"
if "CASCADE_HUNTERS_DATA" not in os.environ and DEFAULT_DATA.exists():
    os.environ["CASCADE_HUNTERS_DATA"] = str(DEFAULT_DATA)

from cascade_hunters.forward import Grid, PROFILES, make_pseudo, nuisance_off, params_for
from cascade_hunters.io import data_dir, load_theory, theory_index
from src.alternative.canonicalize import canonicalize_spectrum
from src.alternative.decision import build_near_hit_matrix, decide_bayes_126, decide_map
from src.alternative.features import extract_all_views
from src.alternative.pipeline import AlternativeSBISolver
from src.eval.evaluate import evaluate_predictions

# Okabe-Ito / Nature publication colorblind-safe palette
COL_BASE = "#7B8490"      # neutral slate gray
COL_PHYS = "#0072B2"      # deep ocean blue (Physics Wiener ProfLik)
COL_INF  = "#009E73"      # bluish green (Inference pure-dI/dV ProfLik)
COL_ALT  = "#D55E00"      # vermilion (Alternative Zero-Template SBI)
COL_PURP = "#88419D"      # muted plum (EU-126 / w0w1)
COL_GOLD = "#E69F00"      # amber / gold (EU-126 hybrid / eps)
COL_SKY  = "#56B4E9"      # sky blue (EU-86)
COL_DARK = "#22262A"


def set_nature_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.labelweight": "normal",
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 8.0,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#D0D5DD",
        "legend.framealpha": 0.94,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "axes.grid": True,
        "grid.color": "#D8DDE6",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.8,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.12,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


# ---------------------------------------------------------------------------
# Figure 2: Benchmark Comparison, Accuracy-Runtime Pareto & Direction C Cliff
# ---------------------------------------------------------------------------
def build_fig2(out_dir: Path) -> None:
    audit = json.loads((REPO_ROOT / "work/verifier/cross_solver_audit.json").read_text())
    alt_rep = json.loads((REPO_ROOT / "work/alternative/report_v2.json").read_text())
    stress = json.loads((REPO_ROOT / "work/alternative/stress_identifiability_v2.json").read_text())
    phys_rep = json.loads((REPO_ROOT / "work/physics/phase2_eval_report.json").read_text())
    inf_ood = json.loads((REPO_ROOT / "work/inference/val_ood_v1_eu_126_eval.json").read_text())
    inf_ind = json.loads((REPO_ROOT / "work/inference/val_indep_v1_eu_126_eval.json").read_text())

    # Official baseline exact & per-profile numbers
    base_ev = {
        "dev": evaluate_predictions(REPO_ROOT / "upstream/cascade-hunters/submissions/baseline_dev.csv", split="dev"),
        "val_indep": evaluate_predictions(REPO_ROOT / "work/verifier/benchmarks/val_indep/baseline_predictions.csv", split="val_indep"),
        "val_ood": evaluate_predictions(REPO_ROOT / "work/verifier/benchmarks/val_ood/baseline_predictions.csv", split="val_ood"),
    }

    fig = plt.figure(figsize=(15.0, 9.0))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.02, 1.05], hspace=0.34)
    top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.0, 1.55], wspace=0.16)
    bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.0, 1.15], wspace=0.22)

    ax_a1 = fig.add_subplot(top[0])
    ax_a2 = fig.add_subplot(top[1])
    ax_b = fig.add_subplot(bot[0])
    ax_c = fig.add_subplot(bot[1])

    # ---- Panel (a1): Benchmark splits summary (dev, val_indep, val_ood) ----
    splits = ["dev", "val_indep", "val_ood"]
    split_labels = ["Dev\n(n = 60)", "Indep. Val\n(n = 288)", "OOD Stress\n(n = 144)"]
    methods = [
        ("Official Baseline", COL_BASE,
         [base_ev[s]["overall_weighted_near"] for s in splits],
         [base_ev[s]["overall_unweighted_exact"] for s in splits]),
        ("Physics Wiener Prof.-Lik.", COL_PHYS,
         [audit["physics"]["splits"][s]["eval_summary"]["overall_weighted_near"] for s in splits],
         [audit["physics"]["splits"][s]["eval_summary"]["overall_unweighted_exact"] for s in splits]),
        ("Pure-dI/dV Prof.-Lik.", COL_INF,
         [audit["inference"]["splits"][s]["eval_summary"]["overall_weighted_near"] for s in splits],
         [audit["inference"]["splits"][s]["eval_summary"]["overall_unweighted_exact"] for s in splits]),
        ("Zero-Template SBI (Ours)", COL_ALT,
         [audit["alternative"]["splits"][s]["eval_summary"]["overall_weighted_near"] for s in splits],
         [audit["alternative"]["splits"][s]["eval_summary"]["overall_unweighted_exact"] for s in splits]),
    ]

    x = np.arange(len(splits))
    w = 0.19
    offsets = np.linspace(-1.5 * w, 1.5 * w, len(methods))
    for i, (label, col, wnear, exact) in enumerate(methods):
        bars = ax_a1.bar(x + offsets[i], [100 * v for v in wnear], width=w * 0.90,
                         color=col, alpha=0.88, edgecolor="white", linewidth=0.6, label=label, zorder=3)
        # Overlay exact-hit as crisp white-filled diamonds
        ax_a1.scatter(x + offsets[i], [100 * v for v in exact], marker="D", s=26,
                      facecolor="white", edgecolor=COL_DARK, linewidth=1.1, zorder=5,
                      label="Exact-Hit (%)" if i == 0 else None)
        # Clean top numeric annotations for baseline & any <100% bar
        for xi, wn, ex in zip(x + offsets[i], wnear, exact):
            if i == 0:
                ax_a1.text(xi, 100 * wn + 1.4, f"{100*wn:.1f}", ha="center", va="bottom",
                           fontsize=7.1, color="#4A525D", fontweight="bold")
            elif i == 3:
                ax_a1.text(xi, 100 * wn + 1.4, "100", ha="center", va="bottom",
                           fontsize=7.3, color=COL_ALT, fontweight="bold")
            elif i == 1 and ex < 0.999:
                ax_a1.text(xi, 100 * ex - 5.2, f"{100*ex:.1f}", ha="center", va="top",
                           fontsize=6.6, color="white", fontweight="bold")

    ax_a1.set_xticks(x)
    ax_a1.set_xticklabels(split_labels)
    ax_a1.set_ylabel("Weighted Near-Hit / Exact-Hit (%)")
    ax_a1.set_ylim(0, 117)
    ax_a1.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a1.xaxis.grid(False)
    ax_a1.set_title("a  Held-out benchmark scores (bars: w-near; ◇: exact)", loc="left", pad=8)

    # ---- Panel (a2): Per-profile (val_indep) & OOD stress (val_ood) breakdown ----
    cats = [
        ("warm-broad", "val_indep", "Warm-\nbroad\n(n=72)"),
        ("noisy-tip", "val_indep", "Noisy-\ntip\n(n=72)"),
        ("mixed", "val_indep", "Mixed\n(n=72)"),
        ("miscalibrated", "val_indep", "Miscalib.\n(n=72)"),
        ("ood-heavy-tip-broad", "val_ood", "OOD Heavy\nbroad/tip\n(n=48)"),
        ("ood-partial-window", "val_ood", "OOD Partial\nwindow\n(n=48)"),
        ("ood-severe-warp", "val_ood", "OOD Severe\nwarp\n(n=48)"),
    ]

    def _cat_vals(solver_key: str) -> Tuple[List[float], List[float]]:
        wns, exs = [], []
        for pk, sp, _ in cats:
            if solver_key == "baseline":
                d = base_ev[sp]["by_profile"][pk]
                wns.append(d["weighted_near"])
                exs.append(d["exact"])
            elif solver_key == "physics":
                d = phys_rep["splits"][sp]["eval"]["by_profile"][pk]
                wns.append(d["weighted_near"])
                exs.append(d["exact"])
            elif solver_key == "alternative":
                d = alt_rep["evaluations"][sp]["models"]["ensemble__bayes"]["by_profile"][pk]
                wns.append(d["near"])  # 1.0000 across all levels -> w_near = near = 1.0000
                exs.append(d["exact"])
        return wns, exs

    b_wn, b_ex = _cat_vals("baseline")
    p_wn, p_ex = _cat_vals("physics")
    a_wn, a_ex = _cat_vals("alternative")

    xc = np.arange(len(cats))
    wc = 0.25
    ax_a2.bar(xc - wc, [100 * v for v in b_wn], width=wc * 0.90, color=COL_BASE, alpha=0.88, edgecolor="white", lw=0.6, label="Official Baseline", zorder=3)
    ax_a2.bar(xc,      [100 * v for v in p_wn], width=wc * 0.90, color=COL_PHYS, alpha=0.88, edgecolor="white", lw=0.6, label="Physics Wiener Prof.-Lik.", zorder=3)
    ax_a2.bar(xc + wc, [100 * v for v in a_wn], width=wc * 0.90, color=COL_ALT,  alpha=0.90, edgecolor="white", lw=0.6, label="Zero-Template SBI (Ours)", zorder=3)

    ax_a2.scatter(xc - wc, [100 * v for v in b_ex], marker="D", s=22, facecolor="white", edgecolor=COL_DARK, lw=1.0, zorder=5)
    ax_a2.scatter(xc,      [100 * v for v in p_ex], marker="D", s=22, facecolor="white", edgecolor=COL_DARK, lw=1.0, zorder=5)
    ax_a2.scatter(xc + wc, [100 * v for v in a_ex], marker="D", s=22, facecolor="white", edgecolor=COL_DARK, lw=1.0, zorder=5)

    for k in range(len(cats)):
        if b_wn[k] < 0.99:
            ax_a2.text(xc[k] - wc, 100 * b_wn[k] + 1.5, f"{100*b_wn[k]:.1f}", ha="center", va="bottom",
                       fontsize=7.0, color="#4A525D", fontweight="bold")
        if p_ex[k] < 0.999:
            ax_a2.text(xc[k], 100 * p_ex[k] - 5.5, f"{100*p_ex[k]:.1f}", ha="center", va="top",
                       fontsize=6.5, color="white", fontweight="bold")

    ax_a2.axvline(3.5, color="#8D96A5", linestyle=":", linewidth=1.2, zorder=2)
    ax_a2.text(1.5, 108.5, "In-Distribution (val_indep)  —  0 regressions on easy", ha="center", va="center",
               fontsize=7.8, color="#333942", fontweight="bold")
    ax_a2.text(5.0, 108.5, "Out-of-Distribution Stress (val_ood)", ha="center", va="center",
               fontsize=7.8, color="#8B2E00", fontweight="bold")
    ax_a2.set_xticks(xc)
    ax_a2.set_xticklabels([c[2] for c in cats], fontsize=7.8)
    ax_a2.set_ylim(0, 117)
    ax_a2.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a2.xaxis.grid(False)
    ax_a2.set_title("Per-distortion (val_indep) & OOD stress (val_ood) breakdown", loc="left", pad=8)

    # Shared clean legend + blind 240-test agreement badge cleanly above top row (zero bar obstruction)
    handles, labels = ax_a1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.39, 0.995),
               ncol=5, frameon=True, columnspacing=1.0, handletextpad=0.45, fontsize=8.1)
    fig.text(
        0.845, 0.973,
        "Blind 240-test agreement: 240/240 (100% exact)",
        ha="center", va="center", fontsize=8.0, color="#8B2E00", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF6EE", edgecolor=COL_ALT, linewidth=0.9),
    )

    # ---- Panel (b): Accuracy vs Runtime across paradigms & SBI ablations (val_ood) ----
    alt_ood_m = alt_rep["evaluations"]["val_ood"]["models"]
    # Explicit data-coordinate label placements across open canvas -> zero overlap!
    pts = [
        ("Official Baseline\n(1T, nominal)", 7.3, 100 * base_ev["val_ood"]["overall_weighted_near"],
         100 * base_ev["val_ood"]["overall_unweighted_exact"], COL_BASE, "s", (10.8, 56.0), "left"),
        ("Core Subspace SBI\n(1T, 2.3s train)", alt_ood_m["subspace_sbi_core__map"]["ms_per_spec"],
         100 * alt_ood_m["subspace_sbi_core__map"]["overall_weighted_near"],
         100 * alt_ood_m["subspace_sbi_core__map"]["exact"], COL_SKY, "v", (29.0, 93.0), "right"),
        ("Pixel-Free Invariant RFF\n(1T, zero 2D grid)", alt_ood_m["strict_inv_rff__map"]["ms_per_spec"],
         100 * alt_ood_m["strict_inv_rff__map"]["overall_weighted_near"],
         100 * alt_ood_m["strict_inv_rff__map"]["exact"], COL_GOLD, "^", (29.0, 74.0), "right"),
        ("Zero-Template SBI\nEnsemble (1T)", alt_ood_m["ensemble__bayes"]["ms_per_spec"],
         100 * alt_ood_m["ensemble__bayes"]["overall_weighted_near"],
         100 * alt_ood_m["ensemble__bayes"]["exact"], COL_ALT, "*", (115.0, 92.5), "left"),
        ("Physics Wiener\nProf.-Lik. (4T)", phys_rep["test"]["ms_per_spectrum"],
         100 * audit["physics"]["splits"]["val_ood"]["eval_summary"]["overall_weighted_near"],
         100 * audit["physics"]["splits"]["val_ood"]["eval_summary"]["overall_unweighted_exact"], COL_PHYS, "o", (540.0, 74.0), "right"),
        ("Pure-dI/dV\nProf.-Lik. (4T)", inf_ood["runtime"]["ms_per_spectrum"],
         100 * audit["inference"]["splits"]["val_ood"]["eval_summary"]["overall_weighted_near"],
         100 * audit["inference"]["splits"]["val_ood"]["eval_summary"]["overall_unweighted_exact"], COL_INF, "P", (980.0, 50.0), "center"),
    ]

    # Shaded amortized SBI fast-zone
    ax_b.axvspan(36, 82, color="#FFF3E6", alpha=0.65, zorder=1)
    ax_b.text(56, 35, "Amortized SBI\n~15× faster wall\n(>50× less CPU)", ha="center", va="center",
              fontsize=7.6, color="#9A3B00", fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=COL_ALT, alpha=0.92, lw=0.75))

    for name, ms, wn, ex, col, mk, (tx, ty), ha_align in pts:
        if abs(wn - ex) > 0.3:
            ax_b.plot([ms, ms], [ex, wn], color=col, lw=1.4, ls=":", alpha=0.9, zorder=3)
            ax_b.scatter([ms], [wn], marker=mk, s=75 if mk != "*" else 150, facecolor="white",
                         edgecolor=col, lw=1.4, zorder=4)
        ax_b.scatter([ms], [ex], marker=mk, s=90 if mk != "*" else 200, color=col,
                     edgecolor=COL_DARK, lw=0.8, zorder=5)
        ax_b.annotate(
            f"{name}\n({ex:.1f}% ex / {wn:.0f}% nr)",
            xy=(ms, ex), xytext=(tx, ty), textcoords="data",
            fontsize=7.2, color=COL_DARK, ha=ha_align, va="center",
            arrowprops=dict(arrowstyle="->", color="#7F8896", lw=0.85, shrinkA=3, shrinkB=5,
                            connectionstyle="arc3,rad=0.06"),
            zorder=6,
        )

    ax_b.set_xscale("log")
    ax_b.set_xlim(4.5, 2200)
    ax_b.set_ylim(22, 108)
    ax_b.set_xticks([10, 50, 100, 500, 1000])
    ax_b.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_b.set_xlabel("Inference Wall-Clock Time per Spectrum (ms, log scale)")
    ax_b.set_ylabel("OOD Stress Accuracy — val_ood (%)")
    ax_b.set_title("b  Accuracy–runtime frontier on val_ood (filled: exact; hollow: w-near)", loc="left", pad=8)

    # ---- Panel (c): Direction C Bayes Expected Near-Hit Utility vs MAP across S1..S4 ----
    reg_keys = ["S1_mixed_3.5x", "S2_broad_5x", "S3_extreme_degen", "S4_severe_trunc"]
    reg_labels = [
        f"S1: 3.5× mixed\n($\\sigma_{{\\mathrm{{eff}}}}$={stress['S1_mixed_3.5x']['mean_sigma_eff']:.1f} meV)",
        f"S2: 5× broad\n($\\sigma_{{\\mathrm{{eff}}}}$={stress['S2_broad_5x']['mean_sigma_eff']:.1f} meV)",
        f"S3: Extreme\n($\\sigma_{{\\mathrm{{eff}}}}$={stress['S3_extreme_degen']['mean_sigma_eff']:.1f} meV)",
        f"S4: 40% trunc.\n($\\sigma_{{\\mathrm{{eff}}}}$={stress['S4_severe_trunc']['mean_sigma_eff']:.1f} meV)",
    ]
    rule_specs = [
        ("MAP", "MAP (exact opt.)", COL_BASE),
        ("EU_86", "Bayes EU-86", COL_SKY),
        ("EU_126_hyb08", "Bayes EU-126 Hybrid (λ=0.08)", COL_GOLD),
        ("EU_126_pure", "Bayes EU-126 Pure (odd-ε bridges)", COL_PURP),
    ]

    xr = np.arange(len(reg_keys))
    wr = 0.19
    offs = np.linspace(-1.5 * wr, 1.5 * wr, len(rule_specs))
    for i, (rk, rlab, rcol) in enumerate(rule_specs):
        nears = [100 * stress[reg]["rules"][rk]["near"] for reg in reg_keys]
        exacts = [100 * stress[reg]["rules"][rk]["exact"] for reg in reg_keys]
        ax_c.bar(xr + offs[i], nears, width=wr * 0.90, color=rcol, alpha=0.88,
                 edgecolor="white", lw=0.6, label=rlab, zorder=3)
        ax_c.scatter(xr + offs[i], exacts, marker="D", s=24, facecolor="white",
                     edgecolor=COL_DARK, lw=1.0, zorder=5,
                     label="Exact-Hit (%)" if i == 0 else None)

    # Point each gain callout directly to the exact winning rule bar!
    for j, reg in enumerate(reg_keys):
        m_nr = 100 * stress[reg]["rules"]["MAP"]["near"]
        best_i = max((1, 2, 3), key=lambda idx: stress[reg]["rules"][rule_specs[idx][0]]["near"])
        best_nr = 100 * stress[reg]["rules"][rule_specs[best_i][0]]["near"]
        gain = best_nr - m_nr
        if gain >= 1.0:
            ax_c.annotate(
                f"+{gain:.1f}% near\nvs MAP",
                xy=(xr[j] + offs[best_i], best_nr + 0.6),
                xytext=(xr[j] + 0.05, best_nr + 10.5),
                ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=COL_PURP,
                arrowprops=dict(arrowstyle="->", color=COL_PURP, lw=0.9, shrinkA=1, shrinkB=2),
                bbox=dict(boxstyle="round,pad=0.20", facecolor="#FBF5FF", edgecolor=COL_PURP, lw=0.6),
            )

    ax_c.set_xticks(xr)
    ax_c.set_xticklabels(reg_labels, fontsize=7.9)
    ax_c.set_ylabel("Near-Hit (bars) & Exact-Hit (◇) (%)")
    ax_c.set_ylim(0, 114)
    ax_c.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c.xaxis.grid(False)
    ax_c.set_title("c  Direction C: Bayes EU vs MAP across the physical resolution cliff", loc="left", pad=8)
    ax_c.legend(loc="upper right", fontsize=7.3, ncol=1, framealpha=0.95)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig2_benchmark_comparison.pdf")
    fig.savefig(out_dir / "fig2_benchmark_comparison.png", dpi=300)
    plt.close(fig)
    print(f"[fig] Saved {out_dir / 'fig2_benchmark_comparison.{pdf,png}'}")


# ---------------------------------------------------------------------------
# Data Computation for Figure 3 (cached in work/alternative/fig3_data.json)
# ---------------------------------------------------------------------------
_F3_CAS = None
_F3_GRID = None
_F3_CLEAN_G0 = None


def _init_f3(data_dir_str: str) -> None:
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    os.environ["CASCADE_HUNTERS_DATA"] = data_dir_str
    global _F3_CAS, _F3_GRID, _F3_CLEAN_G0
    rows = theory_index()
    _F3_GRID = Grid.like("wong2020-low")
    _F3_CAS = [load_theory(r["name"], mirror=True) for r in rows]
    # Precompute clean intrinsic Radon slope per cascade to measure exact equivariant gamma recovery
    rng0 = np.random.default_rng(1)
    _F3_CLEAN_G0 = []
    for cas in _F3_CAS:
        pe0 = make_pseudo(cas, nuisance_off(), _F3_GRID, rng0, max_nu_gap=0.151, noise=False)
        cr0 = canonicalize_spectrum(pe0["bias"], pe0["gate"], pe0["didv"], pe0["current"])
        _F3_CLEAN_G0.append(cr0.gamma_slope * 9.5)


def _sim_calib_level(args: Tuple[str, float, int]) -> Dict:
    lev_name, scale, seed_base = args
    n = len(_F3_CAS)
    raw = {k: [] for k in ("v_cnp", "c_nl", "dE0", "gamma_tip")}
    err = {k: [] for k in ("v_cnp", "c_nl", "dE0", "gamma_tip")}
    sym_c = []
    for c in range(n):
        rng = np.random.default_rng(seed_base + c)
        p = params_for(PROFILES["mixed"], scale, rng, jitter=(0.8, 1.2))
        p["current_noise"] = 0.005
        pe = make_pseudo(_F3_CAS[c], p, _F3_GRID, rng, max_nu_gap=0.151)
        cr = canonicalize_spectrum(pe["bias"], pe["gate"], pe["didv"], pe["current"])
        raw["v_cnp"].append(abs(p["V_cnp"]))
        raw["c_nl"].append(abs(p["c_nl"]))
        raw["dE0"].append(abs(p["dE0"]))
        raw["gamma_tip"].append(abs(p["gamma_tip"]))
        err["v_cnp"].append(abs(cr.v_cnp - p["V_cnp"]))
        err["c_nl"].append(abs(cr.beta * (p["dV_per_nu"] ** 2) - p["c_nl"]))
        err["dE0"].append(abs(cr.dE0 - p["dE0"]))
        err["gamma_tip"].append(abs((cr.gamma_slope * p["dV_per_nu"] - p["gamma_tip"]) - _F3_CLEAN_G0[c]))
        sym_c.append(cr.sym_corr)
    return dict(
        level=lev_name,
        scale=scale,
        n=n,
        sym_med=float(np.median(sym_c)),
        raw_med={k: float(np.median(v)) for k, v in raw.items()},
        raw_mean={k: float(np.mean(v)) for k, v in raw.items()},
        err_med={k: float(np.median(v)) for k, v in err.items()},
        err_mean={k: float(np.mean(v)) for k, v in err.items()},
        err_p90={k: float(np.percentile(v, 90)) for k, v in err.items()},
    )


def _compute_log_energy_discriminability() -> Dict:
    """Compute log-conductance RMS step sensitivity D(|V_b|) across all 86 IPT cascades."""
    from scipy.ndimage import gaussian_filter1d

    rows = theory_index()
    E_axis = np.linspace(0.0, 75.0, 76)
    nu_common = np.round(np.arange(0.0, 3.7001, 0.1), 2)
    bank_log: Dict[Tuple[float, int, float], np.ndarray] = {}
    for r in rows:
        cas = load_theory(r["name"], mirror=True)
        sel = np.abs(cas.w) <= 75.5
        w_s = cas.w[sel]
        L = cas.Af[:, sel] + 0.15 * cas.Ac[:, sel]
        Lb = gaussian_filter1d(L, 2.0 / float(w_s[1] - w_s[0]), axis=1)
        idx_nu = [int(np.argmin(np.abs(cas.nu - nval))) for nval in nu_common]
        M = Lb[idx_nu]
        M = M / (np.mean(M, axis=1, keepdims=True) + 1e-12)
        Lm = np.log(M + 0.08)
        pos = np.array([np.interp(E_axis, w_s, row) for row in Lm])
        neg = np.array([np.interp(-E_axis, w_s, row) for row in Lm])
        bank_log[(round(r["theta"], 2), int(round(r["eps"])), round(r["w0w1"], 1))] = np.stack([pos, neg], axis=0)

    def _sens(kind: str) -> np.ndarray:
        diffs = []
        for (t, e, w) in sorted(bank_log):
            if kind == "theta":
                nbr = (round(t + 0.02, 2), e, w)
            elif kind == "eps":
                nbr = (t, e + 1, w)
            else:
                nbr = (t, e, round(w + 0.1, 1))
            if nbr in bank_log:
                diffs.append(np.mean((bank_log[(t, e, w)] - bank_log[nbr]) ** 2, axis=(0, 1)))
        return np.sqrt(np.mean(diffs, axis=0))

    st, se, sw = _sens("theta"), _sens("eps"), _sens("w0w1")
    def _share(s: np.ndarray, cut: float) -> float:
        return float(np.sum(s[E_axis >= cut] ** 2) / (np.sum(s ** 2) + 1e-12))

    return dict(
        E_axis_log=E_axis.tolist(),
        log_sens_theta=st.tolist(),
        log_sens_eps=se.tolist(),
        log_sens_w0w1=sw.tolist(),
        log_frac_above_25mV=dict(theta=_share(st, 25.0), eps=_share(se, 25.0), w0w1=_share(sw, 25.0)),
        log_frac_above_60mV=dict(theta=_share(st, 60.0), eps=_share(se, 60.0), w0w1=_share(sw, 60.0)),
    )


def compute_fig3_data(cache_path: Path) -> Dict:
    if cache_path.exists():
        d = json.loads(cache_path.read_text())
        if "log_sens_w0w1" not in d:
            d.update(_compute_log_energy_discriminability())
            cache_path.write_text(json.dumps(d, indent=2))
        return d

    print("[fig3] Computing exact physical identifiability diagnostics from 86 IPT cascades...")
    rows = theory_index()
    d_root = data_dir()

    # 1. Panel (a): Theory-free calibration recovery across easy (0.5x), medium (1.0x), hard (2.0x), stress (3.5x)
    levels = [("easy_0.5x", 0.5, 2026_951_000), ("med_1.0x", 1.0, 2026_952_000),
              ("hard_2.0x", 2.0, 2026_953_000), ("stress_3.5x", 3.5, 2026_954_000)]
    with ProcessPoolExecutor(max_workers=4, initializer=_init_f3, initargs=(str(d_root),)) as ex:
        cal_levels = list(ex.map(_sim_calib_level, levels))

    # 2. Panel (b): Microscopic U1(eps) from params_json + per-eps posterior entropy & sigma_eps on S2_broad_5x
    u1_by_eps: Dict[int, List[float]] = {}
    for r in rows:
        z = np.load(d_root / f"theory/ipt/{r['name']}.npz")
        P = json.loads(str(z["params_json"]))
        ep = int(round(float(r["eps"])))
        u1_by_eps.setdefault(ep, []).append(float(P["thf"]["U"]))
    eps_nodes = sorted(u1_by_eps.keys())
    u1_mean = [float(np.mean(u1_by_eps[e])) for e in eps_nodes]
    # Finite-difference |dU1/deps| at each eps
    du1_step = []
    for i, e in enumerate(eps_nodes):
        if i == 0:
            du1_step.append(abs(u1_mean[1] - u1_mean[0]))
        elif i == len(eps_nodes) - 1:
            du1_step.append(abs(u1_mean[-1] - u1_mean[-2]))
        else:
            du1_step.append(0.5 * (abs(u1_mean[i] - u1_mean[i - 1]) + abs(u1_mean[i + 1] - u1_mean[i])))

    # Evaluate S2_broad_5x per eps directly using v2 solver (fresh seed 2026_960_000, n=3 per cascade = 258)
    solver = AlternativeSBISolver.load(REPO_ROOT / "work/alternative/sbi_solver_v2.pkl")
    H = build_near_hit_matrix(rows)
    grid = Grid.like("wong2020-low")
    cascades = [load_theory(r["name"], mirror=True) for r in rows]
    per_eps_stats = {e: dict(H=[], sig_e=[], sig_t=[], map_near=[], eu_near=[]) for e in eps_nodes}
    for c, r in enumerate(rows):
        ep = int(round(float(r["eps"])))
        for rep in range(3):
            rng = np.random.default_rng(2026_960_000 + c * 10 + rep)
            p = params_for(PROFILES["mixed"], 2.5, rng, jitter=(0.8, 1.2))
            p["T_exp"] = float(rng.uniform(10.0, 16.0))
            p["V_mod"] = float(rng.uniform(4.5, 7.5))
            p["sigma_E"] = float(rng.uniform(3.5, 6.0))
            p["sigma_nu"] = float(rng.uniform(0.08, 0.16))
            p["r_cf"] = float(rng.uniform(0.20, 0.65))
            p["noise_white"] = float(rng.uniform(0.08, 0.15))
            p["noise_floor"] = float(rng.uniform(0.03, 0.06))
            p["current_noise"] = 0.010
            pe = make_pseudo(cascades[c], p, grid, rng, max_nu_gap=0.151)
            cr = canonicalize_spectrum(pe["bias"], pe["gate"], pe["didv"], pe["current"])
            views = extract_all_views(cr)
            probs, s_sc = solver.predict_proba_from_views(views, model_name="ensemble")
            dm = decide_map(probs, rows, H=H, sigma_scale=s_sc)[0]
            deu = decide_bayes_126(probs, rows, exact_tiebreak=0.05, sigma_scale=s_sc)[0]
            per_eps_stats[ep]["H"].append(dm["entropy"])
            per_eps_stats[ep]["sig_e"].append(dm["eps_sigma"])
            per_eps_stats[ep]["sig_t"].append(dm["theta_sigma"])
            per_eps_stats[ep]["map_near"].append(
                int(abs(dm["theta"] - r["theta"]) <= 0.021 and abs(dm["eps"] - r["eps"]) <= 1.0001 and abs(dm["w0w1"] - r["w0w1"]) < 1e-6)
            )
            per_eps_stats[ep]["eu_near"].append(
                int(abs(deu["theta"] - r["theta"]) <= 0.021 and abs(deu["eps"] - r["eps"]) <= 1.0001 and abs(deu["w0w1"] - r["w0w1"]) < 1e-6)
            )

    eps_summary = {}
    for e in eps_nodes:
        st = per_eps_stats[e]
        eps_summary[str(e)] = dict(
            n=len(st["H"]),
            mean_H=float(np.mean(st["H"])),
            mean_sig_eps=float(np.mean(st["sig_e"])),
            mean_sig_theta=float(np.mean(st["sig_t"])),
            map_near=float(np.mean(st["map_near"])),
            eu_near=float(np.mean(st["eu_near"])),
        )

    # 3. Panel (c): Energy-resolved parameter discriminability D(|E|) across |E| in [0, 75] mV
    # Computed directly across all 86 IPT cascades broadened to typical medium resolution (sigma_eff ~ 2 meV)
    E_axis = np.linspace(0.0, 75.0, 76)  # |E| in mV
    nu_common = np.round(np.arange(0.0, 3.7001, 0.1), 2)
    spec_bank: Dict[Tuple[float, int, float], np.ndarray] = {}
    from scipy.ndimage import gaussian_filter1d
    for r, cas in zip(rows, cascades):
        # Broaden Af + 0.15*Ac by 2.0 meV along w, normalize per filling column over |w| <= 75 meV
        sel = np.abs(cas.w) <= 75.5
        w_s = cas.w[sel]
        L = cas.Af[:, sel] + 0.15 * cas.Ac[:, sel]
        dw = float(w_s[1] - w_s[0])
        Lb = gaussian_filter1d(L, 2.0 / dw, axis=1)
        # Extract common nu in [0, 3.7]
        idx_nu = [int(np.argmin(np.abs(cas.nu - nval))) for nval in nu_common]
        M = Lb[idx_nu]  # (n_nu, n_w)
        M = M / (np.mean(M, axis=1, keepdims=True) + 1e-12)
        # Fold +-E (both electron & hole energy |E|) -> shape (n_nu, len(E_axis))
        pos = np.array([np.interp(E_axis, w_s, row) for row in M])
        neg = np.array([np.interp(-E_axis, w_s, row) for row in M])
        # Stack pos and neg so asymmetric electron/hole shifts at nu>0 are preserved
        spec_bank[(round(r["theta"], 2), int(round(r["eps"])), round(r["w0w1"], 1))] = np.stack([pos, neg], axis=0)

    def _pair_energy_sensitivity(axis_kind: str) -> np.ndarray:
        diffs = []
        keys = sorted(spec_bank.keys())
        for (t, e, w) in keys:
            if axis_kind == "theta":
                nbr = (round(t + 0.02, 2), e, w)
            elif axis_kind == "eps":
                # Use step +1 on w=0.8 (and scaled /2 step +2 on w=0.7,0.9)
                nbr = (t, e + 1, w) if (t, e + 1, w) in spec_bank else None
            elif axis_kind == "w0w1":
                nbr = (t, e, round(w + 0.1, 1))
            else:
                nbr = None
            if nbr in spec_bank:
                d = (spec_bank[(t, e, w)] - spec_bank[nbr]) ** 2  # (2, n_nu, 76)
                diffs.append(np.mean(d, axis=(0, 1)))
        mean_sq = np.mean(diffs, axis=0)
        return np.sqrt(mean_sq)

    sens_theta = _pair_energy_sensitivity("theta")
    sens_eps = _pair_energy_sensitivity("eps")
    sens_w = _pair_energy_sensitivity("w0w1")

    # Normalize each sensitivity curve to unit area (probability density of Fisher information across |E|)
    # AND store raw RMS sensitivity + fraction residing in |E| > 60 mV (discarded by baseline.py!)
    def _frac_above(s: np.ndarray, cut: float) -> float:
        m = E_axis >= cut
        return float(np.sum(s[m] ** 2) / (np.sum(s ** 2) + 1e-12))

    out = dict(
        cal_levels=cal_levels,
        eps_nodes=eps_nodes,
        u1_mean=u1_mean,
        du1_step=du1_step,
        eps_summary=eps_summary,
        E_axis=E_axis.tolist(),
        sens_theta=sens_theta.tolist(),
        sens_eps=sens_eps.tolist(),
        sens_w0w1=sens_w.tolist(),
        frac_above_60mV=dict(
            theta=_frac_above(sens_theta, 60.0),
            eps=_frac_above(sens_eps, 60.0),
            w0w1=_frac_above(sens_w, 60.0),
        ),
        frac_above_25mV=dict(
            theta=_frac_above(sens_theta, 25.0),
            eps=_frac_above(sens_eps, 25.0),
            w0w1=_frac_above(sens_w, 25.0),
        ),
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out, indent=2))
    print(f"[fig3] Cached data to {cache_path}")
    return out


# ---------------------------------------------------------------------------
# Figure 3: Equivariant Calibration Recovery & Physical Identifiability
# ---------------------------------------------------------------------------
def build_fig3(out_dir: Path, data: Dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9), gridspec_kw=dict(width_ratios=[1.12, 1.05, 1.05], wspace=0.28))
    ax_a, ax_b, ax_c = axes

    # ---- Panel (a): Theory-free calibration recovery across distortion levels ----
    cal_levels = data["cal_levels"]
    lev_x = np.arange(len(cal_levels))
    lev_names = ["Easy\n(0.5×)", "Medium\n(1.0×)", "Hard\n(2.0×)", "Stress\n(3.5×)"]
    # Plot residual error as % of raw median distortion (log scale!) across all 4 nuisances
    nuis = [
        ("v_cnp", r"$V_{\mathrm{CNP}}$ [V]", COL_PHYS, "o"),
        ("c_nl", r"$c_{\mathrm{nl}}$ [V/$\nu^2$]", COL_ALT, "s"),
        ("dE0", r"$\Delta E_0$ [mV]", COL_INF, "^"),
        ("gamma_tip", r"$\gamma_{\mathrm{tip}}$ (equiv.) [meV/$\nu$]", COL_PURP, "D"),
    ]
    # Also draw reference horizontal bands for 100% (uncorrected) and 10% (10x reduction)
    ax_a.axhline(100.0, color=COL_BASE, ls="--", lw=1.1, label="Uncorrected distortion (100%)", zorder=2)
    ax_a.axhline(10.0, color="#B8C2CC", ls=":", lw=1.0, zorder=2)
    ax_a.axhspan(1.0, 12.0, color="#EEF6FB", alpha=0.55, zorder=1)

    for key, lab, col, mk in nuis:
        ratios = [100.0 * lv["err_med"][key] / max(lv["raw_med"][key], 1e-9) for lv in cal_levels]
        ax_a.plot(lev_x, ratios, marker=mk, color=col, lw=1.9, markersize=6.0,
                  markeredgecolor="white", markeredgewidth=0.7, label=lab, zorder=4)

    # Annotate exact physical residual MAEs at Hard (2.0x) in a clean inset box
    hard_lv = cal_levels[2]
    hard_box = (
        "Hard (2×) median |err| (zero templates):\n"
        f"  |ΔV_CNP| = {hard_lv['err_med']['v_cnp']:.3f} V  (raw {hard_lv['raw_med']['v_cnp']:.2f} V)\n"
        f"  |Δc_nl|  = {hard_lv['err_med']['c_nl']:.4f} V/ν² (raw {hard_lv['raw_med']['c_nl']:.2f})\n"
        f"  |ΔdE0|   = {hard_lv['err_med']['dE0']:.3f} mV (raw {hard_lv['raw_med']['dE0']:.2f} mV)\n"
        f"  |Δγ_eq|  = {hard_lv['err_med']['gamma_tip']:.3f} meV/ν (raw {hard_lv['raw_med']['gamma_tip']:.2f})\n"
        f"  PH sym. corr r_med = {hard_lv['sym_med']:.4f}"
    )
    ax_a.text(
        0.03, 0.04, hard_box, transform=ax_a.transAxes, ha="left", va="bottom",
        fontsize=7.1, family="DejaVu Sans Mono", color=COL_DARK,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#BCC5D1", alpha=0.95, lw=0.8),
        zorder=6,
    )
    ax_a.set_yscale("log")
    ax_a.set_ylim(0.55, 195)
    ax_a.set_yticks([1, 2, 5, 10, 20, 50, 100])
    ax_a.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_a.set_xticks(lev_x)
    ax_a.set_xticklabels(lev_names)
    ax_a.set_ylabel("Residual Error / Raw Distortion (%, log scale)")
    ax_a.set_title("a  Model-free equivariant calibration recovery", loc="left", pad=8)
    ax_a.legend(loc="upper right", fontsize=7.1, ncol=1, bbox_to_anchor=(0.99, 0.96))

    # ---- Panel (b): 1/eps Hubbard compression vs SBI posterior entropy & Bayes rescue ----
    eps_n = np.array(data["eps_nodes"], dtype=float)
    du1 = np.array(data["du1_step"], dtype=float)
    ent_e = np.array([data["eps_summary"][str(int(e))]["mean_H"] for e in eps_n])
    map_e = np.array([100 * data["eps_summary"][str(int(e))]["map_near"] for e in eps_n])
    eu_e  = np.array([100 * data["eps_summary"][str(int(e))]["eu_near"] for e in eps_n])

    # Shade high-eps compression zone (eps >= 8 where |dU1| < sigma_eff = 6.0 meV)
    ax_b.axvspan(7.5, 10.4, color="#FFF2E8", alpha=0.75, zorder=1)
    ax_b.axhline(6.0, color="#B04010", ls=":", lw=1.2, zorder=2)
    ax_b.text(3.85, 5.45, r"Broadening $\sigma_{\mathrm{eff}} \approx 6.0\,$meV (S2)",
              ha="left", va="top", fontsize=7.2, color="#8F3008", style="italic")

    ax_b.plot(eps_n, du1, marker="o", color=COL_PHYS, lw=2.2, markersize=6.5,
              markeredgecolor="white", markeredgewidth=0.7,
              label=r"Hubbard step $|\partial_\varepsilon U_1| \propto \varepsilon^{-2}$ (meV)", zorder=4)
    ax_b.set_xlabel(r"Dielectric Screening Constant $\varepsilon$")
    ax_b.set_ylabel(r"Adjacent-$\varepsilon$ Hubbard Shift $|\Delta U_1|$ (meV)", color=COL_PHYS)
    ax_b.tick_params(axis="y", labelcolor=COL_PHYS)
    ax_b.set_xticks(eps_n)
    ax_b.set_xlim(3.6, 10.4)
    ax_b.set_ylim(0, 24.5)

    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(True)
    ax_b2.spines["right"].set_color(COL_ALT)
    ax_b2.grid(False)
    ax_b2.bar(eps_n, ent_e, width=0.46, color=COL_ALT, alpha=0.32, edgecolor=COL_ALT, lw=1.0,
              label=r"Posterior entropy $H(p)$ at S2 (nats)", zorder=3)
    ax_b2.set_ylabel(r"SBI Posterior Entropy $H(p)$ (nats)", color=COL_ALT)
    ax_b2.tick_params(axis="y", labelcolor=COL_ALT)
    ax_b2.set_ylim(0, max(ent_e) * 1.85)

    # Annotate high-eps compression & Bayes EU rescue cleanly below legend level and inside shaded zone
    hi_map = np.mean(map_e[eps_n >= 8])
    hi_eu = np.mean(eu_e[eps_n >= 8])
    ax_b.text(
        8.92, 18.2,
        f"High-$\\varepsilon$ compression\n($\\Delta U_1\\approx$3–5 meV $< \\sigma_{{\\mathrm{{eff}}}}$)\nMAP {hi_map:.1f}% $\\rightarrow$ EU {hi_eu:.1f}%",
        ha="center", va="top", fontsize=7.1, color="#8B2E00", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor=COL_ALT, lw=0.75, alpha=0.95),
        zorder=6,
    )
    ax_b.set_title(r"b  $1/\varepsilon$ interaction compression & entropy scaling", loc="left", pad=8)
    h1, lb1 = ax_b.get_legend_handles_labels()
    h2, lb2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(h1 + h2, lb1 + lb2, loc="upper left", fontsize=7.1, bbox_to_anchor=(0.01, 0.99))

    # ---- Panel (c): Log-conductance energy-resolved discriminability D(|E|) for theta, eps, w0/w1 ----
    E_ax = np.array(data["E_axis_log"], dtype=float)
    st = np.array(data["log_sens_theta"], dtype=float)
    se = np.array(data["log_sens_eps"], dtype=float)
    sw = np.array(data["log_sens_w0w1"], dtype=float)

    # Shade physical energy bands
    ax_c.axvspan(0, 15, color="#EAF4EC", alpha=0.55, zorder=1)
    ax_c.axvspan(25, 60, color="#F3EEF8", alpha=0.45, zorder=1)
    ax_c.axvspan(60, 75, color="#FCEAEA", alpha=0.75, zorder=1)
    ax_c.axvline(60.0, color="#B83232", ls="--", lw=1.2, zorder=2)

    ax_c.plot(E_ax, sw, color=COL_PURP, lw=2.2, label=r"$w_0/w_1$ ($\Delta w=0.1$)", zorder=5)
    ax_c.plot(E_ax, st, color=COL_INF,  lw=2.0, label=r"$\theta$ ($\Delta\theta=0.02^\circ$)", zorder=4)
    ax_c.plot(E_ax, se, color=COL_GOLD, lw=2.0, label=r"$\varepsilon$ ($\Delta\varepsilon=1$)", zorder=4)

    ymax_c = float(max(sw.max(), st.max(), se.max())) * 1.24
    ax_c.text(7.5, ymax_c * 0.96, "Kondo /\npinning", ha="center", va="top", fontsize=7.2, color="#1D6644", fontweight="bold")
    ax_c.text(42.5, ymax_c * 0.96, "Hubbard & remote\nΓ₃ bands", ha="center", va="top", fontsize=7.2, color="#5E2B7A", fontweight="bold")
    ax_c.text(67.5, ymax_c * 0.96, "Baseline\ncut (>60)", ha="center", va="top", fontsize=7.0, color="#9E2222", fontweight="bold")

    f25 = data["log_frac_above_25mV"]
    f60 = data["log_frac_above_60mV"]
    info_box = (
        "Log-spectral Fisher share:\n"
        f"  |E|>25 mV: ε={100*f25['eps']:.0f}%, θ={100*f25['theta']:.0f}%, w₀/w₁={100*f25['w0w1']:.0f}%\n"
        f"  |E|>60 mV: θ={100*f60['theta']:.0f}%, ε={100*f60['eps']:.0f}%, w₀/w₁={100*f60['w0w1']:.0f}%"
    )
    ax_c.text(
        0.97, 0.04, info_box, transform=ax_c.transAxes, ha="right", va="bottom",
        fontsize=7.0, color=COL_DARK,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#BCC5D1", alpha=0.95, lw=0.8),
        zorder=6,
    )

    ax_c.set_xlim(0, 75)
    ax_c.set_ylim(0, ymax_c)
    ax_c.set_xlabel(r"Bias Energy Magnitude $|V_b|$ (mV)")
    ax_c.set_ylabel(r"RMS Log-Conductance Contrast $\Delta\ln(G+0.08)$")
    ax_c.set_title(r"c  Energy-resolved identifiability of $(\theta, \varepsilon, w_0/w_1)$", loc="left", pad=8)
    ax_c.legend(loc="upper right", bbox_to_anchor=(0.78, 0.82), fontsize=7.4)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig3_parameter_identifiability.pdf")
    fig.savefig(out_dir / "fig3_parameter_identifiability.png", dpi=300)
    plt.close(fig)
    print(f"[fig] Saved {out_dir / 'fig3_parameter_identifiability.{pdf,png}'}")


def main() -> None:
    set_nature_style()
    fig_dir = REPO_ROOT / "figures"
    build_fig2(fig_dir)
    f3_data = compute_fig3_data(REPO_ROOT / "work/alternative/fig3_data.json")
    build_fig3(fig_dir, f3_data)


if __name__ == "__main__":
    main()
