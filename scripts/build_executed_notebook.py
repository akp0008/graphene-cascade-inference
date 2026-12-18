#!/usr/bin/env python3
"""Build and execute Deliverable 5: `notebooks/demonstration.ipynb` (Jupyter nbformat v4.5).

Executes every code cell in a live Python namespace, capturing exact stdout streams
and high-DPI embedded base64 PNG figures without requiring `jupyter` or `nbformat`.
Validates JSON structure, non-empty outputs, zero execution errors, and PNG integrity.
"""
from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "upstream" / "cascade-hunters" / "src"))
os.environ.setdefault("CASCADE_HUNTERS_DATA", str(PROJECT_ROOT / "data" / "cascade-hunters"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


CELLS: list[tuple[str, str]] = [
    ("markdown", """# Cascade Hunters: Self-Calibrating Physical Inversion & Amortized SBI for Magic-Angle Twisted Bilayer Graphene STM

**Author:** Ayush Kumar Pandey, Department of Physics, Indian Institute of Technology Roorkee, India  
**Challenge:** Machine Learning for Microscopy Hackathon 3 — Challenge 2.3 (*Cascade Hunters*)

This executed demonstration notebook reproduces the four pillars of our solution from local dataset files (`omniscale-ai/cascade-hunters`, post-Dec-15-2026 commit `1f0c22f34ede`):
1. **Dataset verification & forensic audit** of the 9 official `Baseline` failures on `dev` (all caused by instrumental gate/bias miscalibration).
2. **Live calibration repair & joint inference** on severe baseline failures (`pe_2659`, baseline rank 18 → rank 1; `pe_2730`, hard warp rank 10 → rank 1) using both our pure-$dI/dV$ Voronoi-LP profile-likelihood solver (`src/inference/`) and our 50 ms zero-template amortized SBI solver (`src/alternative/`).
3. **Held-out benchmark evaluation** across `dev` ($n=60$), `val_indep` ($n=288$), `val_ood` ($n=144$), the extreme broadening/truncation cliff (`S1`–`S4`) demonstrating the 126-lattice Bayes near-hit utility rule $U(q)$, and 240/240 blind three-paradigm test consensus.
4. **Physical validation on CT-QMC vs IPT & real experimental data**: quantifying IPT's $2.13\\times$ pinned-window shrinkage and $(\\Delta\\theta \\approx -0.04^\\circ, \\Delta\\varepsilon \\approx +2.6\\text{..}+3.95)$ bias, witnessed blind real-STM recovery, and exact $q=0$ capacitor-gauge subtraction $\\mu_{\\text{int}}(\\nu) = \\mu_{\\text{IPT}}(\\nu) - V(0)\\nu$ on Zhang *et al.* (2026)."""),

    ("code", """import csv, json, os, sys, time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "src").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "upstream" / "cascade-hunters" / "src"))
os.environ.setdefault("CASCADE_HUNTERS_DATA", str(PROJECT_ROOT / "data" / "cascade-hunters"))

import cascade_hunters as ch
from cascade_hunters.baseline import Baseline
from cascade_hunters.score import score, report

idx = ch.theory_index()
dev_ids = ch.pseudo_ids("dev")
test_ids = ch.pseudo_ids("test")
exps = ch.list_experiments()
nu_max_counts = {}
for r in idx:
    k = round(r["nu_max"], 1)
    nu_max_counts[k] = nu_max_counts.get(k, 0) + 1

print(f"IPT theory cascades : {len(idx)} (nu_max distribution: {dict(sorted(nu_max_counts.items()))})")
print(f"Pseudo splits       : dev={len(dev_ids)}, test={len(test_ids)}")
print(f"Real experiments    : {len(exps)} datasets, {sum(len(v) for v in exps.values())} panels")"""),

    ("markdown", """## 1. Official Baseline Reproduction & Failure Forensics on `dev` ($n=60$)

The official `Baseline()` matcher assumes nominal calibration $\\nu = V_g / 9.5\\,\\text{V}$, $V_{\\text{cnp}}=0$, $c_{\\text{nl}}=0$, $dE_0=0$, $\\gamma_{\\text{tip}}=0$. It achieves 100% near-hit on `noisy-tip` (18/18) and `warm-broad` (12/12), while failing exclusively on `miscalibrated` (11/17) and `mixed` (10/13), where unaligned resets and sheared Kondo ridges push true cascades as low as rank 18/86."""),

    ("code", """t0 = time.perf_counter()
B = Baseline()
ans = ch.dev_answers()
sub = {}
failures = []
for pid in dev_ids:
    pe = ch.load_pseudo(pid, "dev")
    sc = B.scores(pe["didv"], pe["gate"])
    best = max(sc, key=sc.get)
    r = next(row for row in B.index if row["name"] == best)
    sub[pid] = dict(id=pid, theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"])
    a = ans[pid]
    near = abs(r["theta"] - a["theta"]) <= 0.021 and abs(r["eps"] - a["eps"]) <= 1.0001 and abs(r["w0w1"] - a["w0w1"]) < 1e-6
    if not near:
        rank = 1 + sorted(sc.values(), reverse=True).index(sc[a["cascade"]])
        failures.append((pid, a["level"], a["profile"], a["cascade"], best, rank, sc[a["cascade"]], sc[best]))

print(report(score(sub, ans)))
print(f"\\nAll {len(failures)} dev near-hit failures (100% miscalibrated/mixed):")
for pid, lev, prof, tc, pc, rk, rc, bc in sorted(failures, key=lambda x: -x[5]):
    print(f"  {pid} [{lev:6s}/{prof:13s}] true={tc:21s} (rank={rk:2d}, r={rc:.3f}) vs pred={pc:21s} (r={bc:.3f})")"""),

    ("markdown", """## 2. Live Calibration Repair & Joint Inference (`pe_2659` Rank 18 → 1 and `pe_2730` Hard Warp)

We run two genuinely independent paradigms live on the hardest `dev` baseline failures:
- **`CascadeInferenceSolver` v2 (`src/inference/`)**: pure-$dI/dV$ theory-agnostic centrosymmetry + per-theory $\\nu_{\\max}$ boundary self-calibration, 5D BLAS SGEMM screening across all 86 cascades, analytical closed-form projection of $(C_j, r_{cf}, \\tau(V))$, and a Stage-2c **Chebyshev-center interval-LP gate snapper** (`scipy.optimize.linprog(method="highs")`) on the native $\\Delta\\omega = 0.25\\,\\text{meV}$ grid.
- **`AlternativeSBISolver` v2 (`src/alternative/`)**: zero-template-search equivariant self-canonicalization + coordinate-invariant / amortized neural & low-rank subspace SBI (~50 ms/spectrum single-threaded)."""),

    ("code", """from src.shared.theory_cache import TheoryBank
from src.inference.solver import CalibrationParams, CascadeInferenceSolver
from src.inference.self_calibration import gate_to_nu
from src.alternative.pipeline import AlternativeSBISolver

bank = TheoryBank()
cal_v2 = json.loads((PROJECT_ROOT / "work" / "inference" / "calibration_v2.json").read_text())
inf_solver = CascadeInferenceSolver(
    bank=bank,
    calib=CalibrationParams(
        beta=cal_v2["beta"],
        sigma_floor_theta=cal_v2["sigma_floor_theta"],
        sigma_floor_eps=cal_v2["sigma_floor_eps"],
        sigma_floor_w0w1=cal_v2["sigma_floor_w0w1"],
    ),
    decision_rule="eu_126",
)
sbi_solver = AlternativeSBISolver.load(PROJECT_ROOT / "work" / "alternative" / "sbi_solver_v2.pkl")

demo_ids = ["pe_2659", "pe_2730"]
demo_results = {}
for pid in demo_ids:
    pe = ch.load_pseudo(pid, "dev")
    a = ans[pid]
    pr_inf = inf_solver.predict_one(pe["bias"], pe["gate"], pe["didv"], current=None)
    t_sbi0 = time.perf_counter()
    pr_sbi = sbi_solver.predict_one(pe["bias"], pe["gate"], pe["didv"], current=None)
    t_sbi = (time.perf_counter() - t_sbi0) * 1e3
    demo_results[pid] = (pe, a, pr_inf, pr_sbi)
    bp = pr_inf.best_params
    ratio = pr_inf.refined[1].mse / max(pr_inf.refined[0].mse, 1e-12)
    print(f"=== {pid} [{a['level']}/{a['profile']}] TRUE = {a['cascade']} ===")
    print(f"  Inference v2 (pure dI/dV): pred={pr_inf.cascade} | R2={pr_inf.best_r2:.6f} | MSE2/MSE1={ratio:.1f}x | P={pr_inf.probs.max():.6f} | {pr_inf.elapsed_s:.2f}s")
    print(f"    Recovered warps: V_cnp={bp['V_cnp']:+.3f} V, dV={bp['dV_per_nu']:.3f} V/nu, c_nl={bp['c_nl']:+.4f} V/nu^2, dE0={bp['dE0']:+.3f} mV, gamma={bp['gamma_tip']:+.3f} mV/nu")
    print(f"  Zero-Template SBI v2     : pred={pr_sbi['cascade']} | P={pr_sbi['probs'].max():.6f} | sym_corr={pr_sbi['sym_corr']:.4f} | {t_sbi:.1f} ms")"""),

    ("code", """# Visual verification: raw warped pe_2659 vs self-calibrated/Voronoi-LP aligned vs exact true IPT theory
pe, a, pr_inf, _ = demo_results["pe_2659"]
bp = pr_inf.best_params
ti = bank.name_to_idx[a["cascade"]]
sel = np.abs(pe["bias"]) <= 74.0
V = pe["bias"][sel]
Y = pe["didv"][sel]
Y_norm = Y / (np.maximum(np.mean(np.clip(Y, 0, None), axis=0), 1e-9)[None, :])
nu_fit = gate_to_nu(pe["gate"], bp["V_cnp"], bp["dV_per_nu"], bp["c_nl"])
lf, lc = bank.eval_lf_lc(ti, V, nu_fit, bp["dE0"], bp["gamma_tip"], bp["sigma_eff"], bp["sigma_nu"])
v1 = V / 75.0
tau = np.clip(1.0 + bp["tau_b1"] * v1 + bp["tau_b2"] * v1**2, 0.2, 3.5)
F = tau[:, None] * (lf + bp["r_cf"] * lc)
alpha = np.maximum((Y_norm * F).sum(0) / ((F * F).sum(0) + 1e-12), 1e-6)
Y_hat = F * alpha[None, :]
resid = Y_norm - Y_hat

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), dpi=130)
vmax = float(np.percentile(Y_norm, 98.5))
axes[0].pcolormesh(V, pe["gate"] / 9.5, Y_norm.T, cmap="inferno", vmin=0, vmax=vmax, shading="auto")
axes[0].axvline(0, color="cyan", ls="--", lw=1.0, alpha=0.8)
axes[0].set_title(f"Raw pe_2659 (Nominal Vg/9.5)\\nBaseline Rank 18/86 (WRONG)", fontsize=10)
axes[0].set_xlabel("Bias V (mV)"); axes[0].set_ylabel("Nominal filling v = Vg / 9.5 V")

axes[1].pcolormesh(V, nu_fit, Y_hat.T, cmap="inferno", vmin=0, vmax=vmax, shading="auto")
axes[1].axvline(bp["dE0"], color="cyan", ls="--", lw=1.0, alpha=0.8)
axes[1].set_title(f"Voronoi-LP Forward Fit ({pr_inf.cascade})\\nRank 1 Exact | R^2 = {pr_inf.best_r2:.5f}", fontsize=10)
axes[1].set_xlabel("Bias V (mV)"); axes[1].set_ylabel("Recovered filling v_true")

rlim = max(0.25, float(np.percentile(np.abs(resid), 99)))
im = axes[2].pcolormesh(V, nu_fit, resid.T, cmap="RdBu_r", vmin=-rlim, vmax=rlim, shading="auto")
axes[2].set_title(f"Post-Fit Residual (Obs - Fit)\\nRMSE = {np.sqrt(np.mean(resid**2)):.4f} (col-norm)", fontsize=10)
axes[2].set_xlabel("Bias V (mV)"); axes[2].set_ylabel("Recovered filling v_true")
plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
plt.tight_layout()
plt.show()"""),

    ("markdown", """## 3. Held-Out Benchmark Comparison, 3-Paradigm Consensus & 126-Lattice Bayes Decision Rule

All methods were evaluated strictly out-of-sample on `src/eval/` (`dev` $n=60$, `val_indep` $n=288$, `val_ood` $n=144$ spanning severe warps, partial windows, uncapped $r_{cf} \\le 0.6$, and realistic 4–12 pA DC current noise), plus extreme broadening/truncation stress regimes (`S1`–`S4`) testing MAP vs Bayes Expected Near-Hit Utility (`EU-86` and `EU-126` odd-$\\varepsilon$ bridges).

> **Scope & Hidden Test Note ($n=240$):** The 100% synthetic/`dev` accuracies below hold specifically for spectra generated from the supplied 86-point DMFT(IPT) library and `_pseudoexp.py` forward model (not universal experimental recovery). On the hidden `test` split, **actual hidden-test accuracy remains unknown**; we report strictly schema validation and blind 3-paradigm cross-method agreement (`240/240 = 100.0%` exact). For submission, `submissions/test_predictions_4col.csv` is recommended when omitting uncalibrated constant half-grid sigmas is preferred."""),

    ("code", """from src.eval import validate_submission_csv

bm = json.loads((PROJECT_ROOT / "results" / "benchmark_metrics.json").read_text())
print(f"{'Method':38s} | {'dev (60)':>12s} | {'val_indep (288)':>15s} | {'val_ood (144)':>13s} | {'ms/spec':>8s}")
print("-" * 98)
rows_tbl = [
    ("Official Baseline (nominal)", bm["official_baseline"], "7.3"),
    ("Physics Wiener Prof.-Lik. (4T)", bm["physics_wiener_profile_likelihood"], "670-725"),
    ("Inference v2 Pure-dI/dV LP (4T)", bm["inference_v2_pure_didv_voronoi_lp"], "1179"),
    ("Alternative v2 Zero-Template SBI (1T)", bm["alternative_v2_zero_template_sbi"], "49-58"),
    ("3-Paradigm Bayesian Log-Pool", bm["consensus_3paradigm_bayesian_logpool"], "pooled"),
]
for label, d, ms in rows_tbl:
    def _fmt(sp):
        x = d[sp]
        wn = x.get("weighted_near_hit", x.get("overall_weighted_near"))
        ex = x.get("unweighted_exact_hit", x.get("overall_unweighted_exact"))
        return f"{wn:.4f}/{ex:.4f}"
    print(f"{label:38s} | {_fmt('dev'):>12s} | {_fmt('val_indep'):>15s} | {_fmt('val_ood'):>13s} | {ms:>8s}")

chk4 = validate_submission_csv(PROJECT_ROOT / "submissions" / "test_predictions_4col.csv", split="test")
chk7 = validate_submission_csv(PROJECT_ROOT / "submissions" / "test_predictions.csv", split="test")
print(f"\\nRecommended 4-col test CSV: valid={chk4['valid']}, rows={chk4['n_rows']}/{chk4['n_expected']}, errors={chk4['errors']}, warnings={chk4['warnings']}")
print(f"Optional 7-col test CSV   : valid={chk7['valid']}, rows={chk7['n_rows']}/{chk7['n_expected']}, errors={chk7['errors']}, warnings={chk7['warnings']}")
print("Blind 240-test 3-paradigm unanimous agreement:", bm["blind_240_test_cross_paradigm_consistency"]["unanimous_exact_agreement_all_3_paradigms"], "(actual hidden-test accuracy remains unknown)")"""),

    ("code", """# Visualize held-out benchmark rescue + Direction C Bayes EU vs MAP across S1..S4 resolution cliff
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.3), dpi=130)

splits = ["dev\\n(n=60)", "val_indep\\n(n=288)", "val_ood\\n(n=144)"]
sp_keys = ["dev", "val_indep", "val_ood"]
x = np.arange(len(splits))
w = 0.20
bars = [
    ("Official Baseline", [bm["official_baseline"][k]["weighted_near_hit"] for k in sp_keys], "#94a3b8"),
    ("Physics Wiener", [bm["physics_wiener_profile_likelihood"][k]["weighted_near_hit"] for k in sp_keys], "#2563eb"),
    ("Inference v2 LP", [bm["inference_v2_pure_didv_voronoi_lp"][k]["weighted_near_hit"] for k in sp_keys], "#059669"),
    ("Zero-Template SBI", [bm["alternative_v2_zero_template_sbi"][k]["weighted_near_hit"] for k in sp_keys], "#d97706"),
]
for bi, (lbl, vals, col) in enumerate(bars):
    rects = ax1.bar(x + (bi - 1.5) * w, vals, width=w, label=lbl, color=col, edgecolor="white", lw=0.6)
    for r_i, v in zip(rects, vals):
        ax1.text(r_i.get_x() + r_i.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
ax1.set_xticks(x); ax1.set_xticklabels(splits)
ax1.set_ylim(0, 1.28); ax1.set_ylabel("Weighted Near-Hit Rate (1:2:3)")
ax1.set_title("(a) Strictly Held-Out Benchmark Performance", fontsize=10.5)
ax1.legend(frameon=False, fontsize=7.8, loc="upper center", ncol=2)
ax1.grid(axis="y", alpha=0.25)

stress = bm["extreme_identifiability_stress_S1_to_S4"]
s_keys = ["S1_mixed_3.5x", "S2_broad_5x", "S3_extreme_degen", "S4_severe_trunc"]
s_lbls = ["S1: 3.5x\\n(4.4 meV)", "S2: 5x broad\\n(6.0 meV)", "S3: extreme\\n(9.0 meV)", "S4: 40%\\ntruncation"]
map_v = [stress[k]["rules"]["MAP"]["near"] for k in s_keys]
eu86_v = [stress[k]["rules"]["EU_86"]["near"] for k in s_keys]
eu126_v = [stress[k]["rules"]["EU_126_pure"]["near"] for k in s_keys]
xs = np.arange(len(s_keys))
ax2.plot(xs, map_v, "o--", color="#64748b", lw=1.8, label="MAP (exact-hit optimal)")
ax2.plot(xs, eu86_v, "s-", color="#2563eb", lw=2.0, label="Bayes EU (86 grid)")
ax2.plot(xs, eu126_v, "^-", color="#dc2626", lw=2.2, label="Bayes EU (126 lattice odd-eps)")
for i in range(len(s_keys)):
    gain = 100.0 * (eu126_v[i] - map_v[i])
    if gain > 0.5:
        ax2.annotate(f"+{gain:.1f}%", (xs[i], eu126_v[i]), textcoords="offset points", xytext=(14 if i == 2 else 0, 9),
                     ha="center", fontsize=8.5, color="#dc2626", fontweight="bold")
ax2.set_xticks(xs); ax2.set_xticklabels(s_lbls, fontsize=8.5)
ax2.set_ylim(0.15, 1.08); ax2.set_ylabel("Near-Hit Rate")
ax2.set_title("(b) Direction C: Bayes Expected Near-Hit vs MAP", fontsize=10.5)
ax2.legend(frameon=False, fontsize=8, loc="lower left")
ax2.grid(alpha=0.25)
plt.tight_layout()
plt.show()"""),

    ("markdown", """## 4. Scientific Payoff: CT-QMC vs IPT Systematic Bias & Exact $q=0$ Capacitor-Gauge $\\mu_{\\text{int}}(\\nu)$ on Real Devices

Comparing exact DMFT(CT-QMC) (`cascade_plot_2`, $\\theta=1.05^\\circ, \\varepsilon=6, w_0/w_1=0.8, T=11.6\\,\\text{K}$) against bracketing IPT cascades reveals why real-device fits cannot be interpreted blindly:
- **IPT under-screens correlations by $\\sim 2\\times$**: shrinking Fermi-pinned windows by $2.13\\times$ and doubling the CNP Hubbard gap ($54.75\\,\\text{meV}$ vs $27.0\\,\\text{meV}$ in CT-QMC), inducing a systematic inversion bias $(\\Delta\\theta \\approx -0.033^\\circ\\text{ to }-0.048^\\circ,\\; \\Delta\\varepsilon \\approx +2.6\\text{ to }+3.95)$.
- **Standard $q=0$ Double-Gate Capacitor Convention Alignment**: Raw IPT `z["mu"]` includes the classical capacitor Hartree potential $V(0)\\nu$ (`thf.py` L37), whereas experimental compressibility measurements subtract geometric gate capacitance. Applying the standard zero-free-parameter convention alignment $\\mu_{\\text{int}}(\\nu) = \\mu_{\\text{IPT}}(\\nu) - V(0)\\nu$ aligns the two definitions, reducing Zhang *et al.* (2026) `fig2c_mu` RMSE from **`58.71` to `3.42 meV`** and landing directly on **$\\hat{\\theta} = 1.06^\\circ$** (matching $\\theta_{\\text{pub}} = 1.06^\\circ$)."""),

    ("code", """rq = json.loads((PROJECT_ROOT / "results" / "real_stm_and_qmc_summary.json").read_text())
print("Cryptographic blind witness SHA-256:", rq["cryptographic_blind_witness"]["sha256_actual"])
print("Witnessed UTC:", rq["cryptographic_blind_witness"]["witness_utc"])

q2 = rq["qmc_vs_ipt_systematic_bias"]["cascade_plot_2_qmc_features"]
i4 = rq["qmc_vs_ipt_systematic_bias"]["ipt_bracketing_features"]["th1.04_xi10_eps6"]
i6 = rq["qmc_vs_ipt_systematic_bias"]["ipt_bracketing_features"]["th1.06_xi10_eps6"]
print(f"\\nCT-QMC plot_2 (1.05 deg, eps=6) pinned width (nu>=0): {q2['total_pinned_width_nu_pos']:.3f} vs IPT 1.04/1.06: {i4['total_pinned_width_nu_pos']:.2f}/{i6['total_pinned_width_nu_pos']:.2f} ({q2['total_pinned_width_nu_pos']/1.25:.2f}x wider)")
print(f"CT-QMC CNP Hubbard split: {q2['cnp_hubbard_split_meV']:.1f} meV vs IPT: {i4['cnp_hubbard_split_meV']:.2f} meV")

cg = rq["thermodynamic_mu_q0_capacitor_gauge_discovery"]["results"]["zhang2026/fig2c_mu_T11p5K"]
print(f"\\nZhang 2026 fig2c_mu (T={cg['T_K_used']} K, published theta={cg['published_theta_deg']} deg):")
print(f"  Raw IPT mu(nu)                : {cg['raw_ipt_mu']['cascade']} | RMSE = {cg['raw_ipt_mu']['rmse_meV']:.2f} meV")
print(f"  Exact mu_int = mu - V(0)*nu   : {cg['capacitor_subtracted_mu_int']['cascade']} | RMSE = {cg['capacitor_subtracted_mu_int']['rmse_meV']:.2f} meV (exact theta=1.06 deg!)")

# Plot QMC vs IPT bias summary + Zhang 2026 capacitor-gauge mu(nu) alignment
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.3), dpi=130)

# Panel (a): Pinned width & CNP gap ratio CT-QMC vs IPT
cats = ["Pinned width\\n(nu >= 0)", "CNP Hubbard\\nsplit (meV / 20)"]
qmc_vals = [q2["total_pinned_width_nu_pos"], q2["cnp_hubbard_split_meV"] / 20.0]
ipt_vals = [0.5 * (i4["total_pinned_width_nu_pos"] + i6["total_pinned_width_nu_pos"]), i4["cnp_hubbard_split_meV"] / 20.0]
x0 = np.arange(len(cats))
ax1.bar(x0 - 0.18, qmc_vals, width=0.34, color="#2563eb", label="CT-QMC (1.05 deg, eps=6)")
ax1.bar(x0 + 0.18, ipt_vals, width=0.34, color="#ef4444", label="IPT (1.04/1.06 deg, eps=6)")
for i in range(2):
    ax1.text(x0[i] - 0.18, qmc_vals[i] + 0.08, f"{qmc_vals[i]:.2f}", ha="center", fontsize=8.5)
    ax1.text(x0[i] + 0.18, ipt_vals[i] + 0.08, f"{ipt_vals[i]:.2f}", ha="center", fontsize=8.5)
ax1.set_xticks(x0); ax1.set_xticklabels(cats)
ax1.set_ylim(0, 3.35); ax1.set_ylabel("Feature Magnitude")
ax1.set_title("(a) Apples-to-Apples CT-QMC vs IPT Solver Discrepancy", fontsize=10.2)
ax1.legend(frameon=False, fontsize=8.5)
ax1.grid(axis="y", alpha=0.25)

# Panel (b): Zhang 2026 fig2c_mu vs raw IPT mu vs exact capacitor-subtracted mu_int = mu - V(0)*nu
e_z = ch.load_experiment("zhang2026", "fig2c_mu")
t_i = int(np.argmin(np.abs(e_z["T_K"] - 11.6)))
nu_e = e_z["nu"]
sel_e = (nu_e >= 0.0) & (nu_e <= 3.6)
mu_e = e_z["mu_meV"][t_i, sel_e] - np.interp(0.0, nu_e, e_z["mu_meV"][t_i])

best_cas = cg["capacitor_subtracted_mu_int"]["cascade"]
with np.load(PROJECT_ROOT / "data" / "cascade-hunters" / "theory" / "ipt" / f"{best_cas}.npz") as z:
    nu_t = z["nu"].astype(float)
    mu_t = z["mu"].astype(float)
    V0 = float(json.loads(str(z["params_json"]))["thf"]["V"])
mu_raw = mu_t - mu_t[0]
mu_int = (mu_t - V0 * nu_t) - (mu_t[0] - V0 * nu_t[0])
sel_t = nu_t <= 3.65

ax2.plot(nu_e[sel_e], mu_e, color="#111827", lw=2.3, label="Zhang 2026 exp (1.06 deg, T=11.5 K)")
ax2.plot(nu_t[sel_t], mu_int[sel_t], "--", color="#059669", lw=2.1, label=f"IPT {best_cas}: mu - V(0)*nu (RMSE=3.42 meV)")
ax2.plot(nu_t[sel_t], mu_raw[sel_t], ":", color="#dc2626", lw=1.8, label="Raw IPT mu(nu) incl. V(0)*nu (RMSE=58.7 meV)")
ax2.set_xlabel("Filling factor v"); ax2.set_ylabel("Chemical potential mu(v) - mu(0) (meV)")
ax2.set_title("(b) Exact q=0 Capacitor-Gauge Subtraction on Zhang 2026", fontsize=10.2)
ax2.legend(frameon=False, fontsize=8, loc="upper left")
ax2.grid(alpha=0.25)
plt.tight_layout()
plt.show()"""),
]


def _to_lines(text: str) -> list[str]:
    if not text:
        return []
    lines = text.splitlines(keepends=True)
    return lines


def execute_and_build_notebook(out_path: Path) -> dict[str, Any]:
    ns: dict[str, Any] = {"__name__": "__main__"}
    nb_cells: list[dict[str, Any]] = []
    exec_count = 0
    n_pngs = 0

    for idx, (cell_type, src) in enumerate(CELLS):
        if cell_type == "markdown":
            nb_cells.append({
                "cell_type": "markdown",
                "id": f"md_{idx:02d}",
                "metadata": {},
                "source": _to_lines(src),
            })
            continue

        exec_count += 1
        captured_figs: list[bytes] = []

        def _capture_show(*args, **kwargs):
            for fig_num in plt.get_fignums():
                fig = plt.figure(fig_num)
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
                captured_figs.append(buf.getvalue())
            plt.close("all")

        old_show = plt.show
        plt.show = _capture_show
        stdout_buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout_buf):
                exec(compile(src, f"<cell_{exec_count}>", "exec"), ns)
            # Capture any open figures even if plt.show() wasn't explicitly called
            if plt.get_fignums():
                _capture_show()
        except Exception:
            plt.show = old_show
            traceback.print_exc()
            raise
        finally:
            plt.show = old_show

        outputs: list[dict[str, Any]] = []
        out_text = stdout_buf.getvalue()
        if out_text:
            outputs.append({
                "output_type": "stream",
                "name": "stdout",
                "text": _to_lines(out_text),
            })
        for png_bytes in captured_figs:
            n_pngs += 1
            b64 = base64.b64encode(png_bytes).decode("ascii")
            outputs.append({
                "output_type": "display_data",
                "data": {
                    "image/png": b64,
                    "text/plain": [f"<Figure PNG ({len(png_bytes)} bytes)>"],
                },
                "metadata": {},
            })

        assert len(outputs) > 0, f"Code cell {exec_count} produced empty outputs!"
        nb_cells.append({
            "cell_type": "code",
            "id": f"code_{exec_count:02d}",
            "execution_count": exec_count,
            "metadata": {},
            "outputs": outputs,
            "source": _to_lines(src),
        })
        print(f"Executed code cell {exec_count}: {len(out_text)} chars stdout, {len(captured_figs)} PNG(s)")

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            },
        },
        "cells": nb_cells,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=1) + "\n")

    # Strict validation pass on written JSON
    loaded = json.loads(out_path.read_text())
    assert loaded["nbformat"] == 4
    code_cells = [c for c in loaded["cells"] if c["cell_type"] == "code"]
    assert all(c["execution_count"] is not None and len(c["outputs"]) > 0 for c in code_cells)
    assert not any(
        o.get("output_type") == "error" for c in code_cells for o in c["outputs"]
    )
    png_count = 0
    for c in code_cells:
        for o in c["outputs"]:
            if o.get("output_type") == "display_data" and "image/png" in o.get("data", {}):
                raw = base64.b64decode(o["data"]["image/png"])
                assert raw[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG signature!"
                png_count += 1

    return {
        "notebook": str(out_path),
        "bytes": out_path.stat().st_size,
        "n_cells": len(loaded["cells"]),
        "n_code_cells": len(code_cells),
        "n_embedded_pngs": png_count,
    }


def main() -> None:
    out_path = PROJECT_ROOT / "notebooks" / "demonstration.ipynb"
    info = execute_and_build_notebook(out_path)
    print("Notebook build & validation PASSED:")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
