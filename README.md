# Cascade Hunters: Self-Calibrating Physical Inversion & Amortized Simulation-Based Inference for Magic-Angle Twisted Bilayer Graphene STM

**Author:** Ayush Kumar Pandey  
**Affiliation:** Department of Physics, Indian Institute of Technology Roorkee, India  
**Challenge:** [Machine Learning for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/) — Challenge 2.3 (*Cascade Hunters: Teaching AI to Read Magic-Angle Graphene*)  
**Dataset Revision:** `omniscale-ai/cascade-hunters` (`main`, commit `1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc`, post-15 Dec 2026 secret-seed test replacement)

---

## Overview

Scanning tunnelling spectroscopy ($dI/dV(V_b, V_g)$ and $I(V_b, V_g)$) of magic-angle twisted bilayer graphene (MATBG) exhibits a sharp cascade of Fermi-level pinning and integer-filling resets driven by heavy-fermion correlations. Inferring microscopic topological heavy-fermion (THF) parameters $(\theta, \varepsilon, w_0/w_1)$ from realistic STM maps fails under nominal template matching (`cascade_hunters.baseline.Baseline`: `0.833` weighted near-hit on `dev`, `0.849` on independent validation, `0.507` under out-of-distribution warps) because instrumental gate-map errors ($V_g = V_{\text{cnp}} + a\nu + b\nu^2$), bias offsets ($dE_0$), tip-induced gating ($\gamma_{\text{tip}}\nu$), broadening, and per-column gain/glitch artifacts shift resets by up to $\Delta\nu \approx 0.6$ and shear the Kondo ridge by up to $6.5\,\text{meV}$.

This repository implements, benchmarks, and cross-validates **three genuinely independent inverse paradigms** unified by exact physical symmetries and Bayes decision theory:

1. **Pure-$dI/dV$ Self-Calibrating Voronoi-LP Profile-Likelihood (`src/inference/`)**:
   - Theory-agnostic centrosymmetry self-calibration exploiting the exact commutation of odd tip-induced gating ($-\gamma_{\text{tip}}\nu$) with particle-hole inversion $L_{\text{tip}}(dE_0 - E, -\nu) \equiv L_{\text{tip}}(dE_0 + E, \nu)$, coupled with per-theory $\nu_{\max} \in \{3.7, 3.8, 3.9, 4.0\}$ boundary awareness.
   - Vectorized two-pass 5D BLAS SGEMM global screening over all 86 IPT cascades (`100.0%` shortlist recall across all 684 labelled spectra).
   - Analytical closed-form projection eliminating per-column gains $C_j > 0$ (setpoint, jitter, tip glitches), relative $c/f$ tip weight $r_{cf} \in [0, 0.65]$, and smooth tip/transmission polynomial $\tau(V)$, followed by a **Chebyshev-center interval Linear Program** (`scipy.optimize.linprog(method="highs")`) on the native $\Delta\omega = 0.25\,\text{meV}$ grid that solves the exact nearest-neighbor Voronoi feasibility inequalities and reduces unbroadened miscalibrated MSE by up to $10^4\times$.
2. **Joint $(I, dI/dV)$ Gauss-Markov Wiener Profile-Likelihood (`src/physics/`)**:
   - Block-diagonal Wiener fusion of $dI/dV$ and DC current $I$ (with enforced physical floor $\sigma_I \ge 2.5\,\text{pA}$ and full `current=None` fallback) suppressing $1/f$ pink bias drift without differentiating current noise, paired with Radon Fermi-pinning shear estimation and exact 3-kernel `fftconvolve` refinement.
3. **Zero-Template Equivariant Self-Canonicalization & Amortized SBI (`src/alternative/`)**:
   - Model-free centrosymmetry alignment + Radon deshearing into canonical intrinsic coordinates (`~49–58 ms/spectrum` single-threaded, $>13\times$ faster wall clock than template search), feeding multi-view strictly calibration-invariant descriptors (Mellin $\log|z|$ FFTs, dimensionless reset ratios, Hubbard splittings), low-rank class-conditional subspace SBI, and amortized residual MLPs trained strictly on disjoint fresh-seed simulations.
4. **Direction C — 126-Lattice Odd-$\varepsilon$ Bayes Decision Rule**:
   - Because $w_0/w_1 \in \{0.7, 0.9\}$ populates only even $\varepsilon \in \{4, 6, 8, 10\}$, maximizing expected near-hit utility $U(q) = \sum_i p_i\,\mathbb{I}(|\theta_i - \theta_q| \le 0.02,\, |\varepsilon_i - \varepsilon_q| \le 1,\, w_i = w_q)$ over the full 126-point coordinate lattice (including odd $\varepsilon \in \{5, 7, 9\}$ bridges) lifts near-hit accuracy by $+3.5\%$ to $+7.0\%$ over MAP across the extreme thermal-broadening and window-truncation resolution cliff (`S1`–`S4`).

---

## Verified Held-Out Benchmark Results

All evaluations use the leak-free harness in `src/eval/evaluate.py` (`SeedSequence(910001..910003)`). Posterior temperatures and uncertainty floors were calibrated strictly on `calib_indep` ($n=192$) or disjoint fresh-seed simulations — **zero tuning on `dev`, `val_indep`, or `val_ood`**.

| Solver | `dev` ($n=60$) w-Near / Exact | `val_indep` ($n=288$) w-Near / Exact | `val_ood` ($n=144$)\* w-Near / Exact | Joint $2\sigma$ Cov. (`val_ood`) | Wall Time (ms / spec) |
|---|---:|---:|---:|---:|---:|
| Official `Baseline` (nominal) | 0.8333 / 0.7167 | 0.8490 / 0.7292 | 0.5069 / 0.3056 | — | 7.3 (1T) |
| `PhysicsInverter` (Wiener Prof.-Lik., `src/physics/`) | **1.0000 / 1.0000** | **1.0000 / 1.0000** | **1.0000** / 0.9861 | 0.986 | 670–725 (4T) |
| `CascadeInferenceSolver` v2 (Pure-$dI/dV$ LP, `src/inference/`) | **1.0000 / 1.0000** | **1.0000 / 1.0000** | **1.0000 / 1.0000** | **1.000** | 1179 (4T) |
| `AlternativeSBISolver` v2 (Zero-Template SBI, `src/alternative/`) | **1.0000 / 1.0000** | **1.0000 / 1.0000** | **1.0000 / 1.0000** | **1.000** | **49–58 (1T)** |
| **3-Paradigm Bayesian Log-Pool Consensus** (`submissions/test_predictions.csv`) | **1.0000 / 1.0000** | **1.0000 / 1.0000** | **1.0000 / 1.0000** | **1.000** | pooled |

\*`val_ood` tests three out-of-distribution regimes simultaneously with realistic `4–12 pA` DC current noise: `ood-severe-warp`, `ood-partial-window` (missing $\pm\nu_{\max}$ band edges and narrower bias spans), and `ood-heavy-tip-broad` (uncapped $r_{cf} \le 0.6$, extreme $T_{\text{exp}}$ and tip glitches). Both `CascadeInferenceSolver` v2 and `AlternativeSBISolver` v2 also achieve **100.0% exact recovery with `current=None`** (pure $dI/dV$ only), with **zero regressions** on `noisy-tip` and `warm-broad`.

- **Official Blind Test Split (`pseudo/test`, $n=240$):** Hidden test ground truth is unreleased (we make **no evaluated hidden-test accuracy claim**). Across all 240 blind test spectra, all three independent paradigms agree **240/240 (100.0% exact)**, and `submissions/test_predictions.csv` passes strict 7-column schema validation (`valid=True`, 0 errors, 0 warnings). Scoring the official `Baseline()` against this unanimous 240-row blind consensus reproduces the organizers' published README baseline test breakdown (`easy 89/99%`, `medium 80/96%`, `hard 57/71%`, overall `0.842`).

---

## Key Scientific Findings (CT-QMC vs. IPT & Real Experimental Devices)

1. **CT-QMC vs. IPT Systematic Solver Bias:** On the apples-to-apples THF benchmark (`cascade_plot_2`: $\theta=1.05^\circ, \varepsilon=6, w_0/w_1=0.8, T=11.6\,\text{K}$, zero strain), DMFT(IPT) shrinks Fermi-level pinned windows by **$2.13\times$** ($\nu \ge 0$: $1.20\text{–}1.30$ vs. $2.705$ in CT-QMC), triggers pre-integer resets, and doubles the CNP Hubbard splitting ($54.75\,\text{meV}$ vs. $27.0\,\text{meV}$). Inverting CT-QMC spectra through the IPT model via both `PhysicsInverter` and frozen `AlternativeSBISolver` v2 yields a consistent systematic bias vector $(\Delta\theta \approx -0.033^\circ\text{ to }-0.049^\circ,\; \Delta\varepsilon \approx +2.6\text{ to }+3.95)$ toward weaker effective $U_1/|\gamma|$.
2. **Witnessed Blind Real-STM Inversion:** Blind fits were cryptographically witnessed (`SHA-256: c4226ccfe809231938aa18c246e992bda9f84798db095fe44a72802ad7e46c81`) prior to unblinding published twist angles. Single-carrier / low-asymmetry spectra recover published angles within $0.6\sigma$ (`wong2020/fig1c_high_res`: $\hat\theta=1.049^\circ\pm 0.020^\circ$ vs. $1.06^\circ$; `wong2020/fig3a` Device B AB-site $0\,\text{T}$: $1.054^\circ\pm 0.011^\circ$ vs. $1.05^\circ$), while two-sided devices exhibit intrinsic particle-hole asymmetry ($\mathcal{A}_{\text{PH}}=0.21\text{–}0.52$) and shift along the exact predicted QMC-to-IPT downward $\Delta\theta$ vector (`choi2021natphys/fig4a` matching the ordered K-IVC `cascade_plot_5` signature). Wong 2020 ($1.06^\circ$, $9.48\,\text{V}/\nu$) and Oh 2021 ($1.13^\circ$ outside grid, $12.12\,\text{V}/\nu$, $0.4\%$ strain) are distinct physical devices, whereas within-device pairs (`wong2020 fig1c_low/high`, `oh2021 fig1c/1d`, `xiao2026 fig4a/4b`) show tight reproducibility.
3. **Exact $q=0$ Double-Gate Capacitor Gauge in Thermodynamic $\mu(\nu)$:** Raw IPT chemical potentials `z["mu"]` include the classical $q=0$ Hartree capacitor term $V(0)\nu$ (`tbg-ipt/src/thf.py` L37), which experimental compressibility integrals subtract. Applying the zero-free-parameter gauge correction $\mu_{\text{int}}(\nu) = \mu_{\text{IPT}}(\nu) - V(0)\nu$ reduces Zhang *et al.* (2026) `fig2c_mu` ($T=11.5\,\text{K}$) RMSE from **`58.71` to `3.42 meV`** and lands directly on **`th1.06_w0.7_xi10_eps10`** ($\hat\theta=1.06^\circ$, exact match to $\theta_{\text{pub}}=1.06^\circ$).
4. **Separating Calibration Warp from Many-Body Theory Mismatch:** Projecting real-STM post-fit residuals onto the 5D calibration-warp Jacobian tangent space confirms calibration converges cleanly (`0.1%–2.5%` residual energy in warp tangent space), whereas **`66.5%–82.6%`** of the remaining `29%–50%` residual is spatially coherent many-body physics omitted by symmetric IPT (particle-hole asymmetry, K-IVC gaps, heterostrain, $\pm 22\,\text{mV}$ planar hBN phonon gap in Zhang 2026 `fig1b`, and IPT under-screening).

---

## Quickstart & Exact Reproduction

### 1. Environment Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
```

### 2. Automatic Dataset Download & Verification
```bash
python scripts/download_data.py --local-dir data/cascade-hunters --workers 4
```
This fetches the verified post-Dec-15-2026 Hugging Face revision (`1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc`) directly into `data/cascade-hunters` and asserts all expected file counts (`86` IPT cascades, `24` CT-QMC files, `60` dev, `240` test, `7` experimental datasets / `20` panels).

### 3. Reproducing Official Submissions & Evaluations
Set thread caps on shared machines:
```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
```

Run any individual solver or the 3-paradigm Bayesian log-pooled consensus via the unified CLI:
```bash
# Pure-dI/dV Voronoi-LP profile-likelihood solver (dev / test)
python scripts/run_submission.py --solver inference --split dev --workers 4 --out results/dev_inference.csv
python scripts/run_submission.py --solver inference --split test --workers 4 --out submissions/test_predictions.csv

# Joint (I, dI/dV) Wiener physical profile-likelihood inverter
python scripts/run_submission.py --solver physics --split test --workers 4 --out work/physics/test_submission_physics.csv

# Train & evaluate Zero-Template Amortized SBI from scratch (~90s on 4 threads)
python -m src.alternative.run_experiment --n-train 180 --n-calib 20 --n-calib-stress 12 --tag _v2 --workers 4
python scripts/run_submission.py --solver alternative --split test --out work/alternative/test_preds_v2_bayes.csv

# 3-Paradigm Bayesian Log-Pooled Consensus
python scripts/run_submission.py --solver consensus --split test --workers 4 --out submissions/test_predictions.csv
```

Verify official dev score and strict 240-row test CSV schema:
```bash
CASCADE_HUNTERS_DATA=data/cascade-hunters python -m cascade_hunters.score results/dev_predictions.csv
python -m src.eval.evaluate submissions/test_predictions.csv --split test --validate-only
```

### 4. Reproducing Real-Data/QMC Analysis, Figures, Notebook & Documents
```bash
# Generate independent synthetic validation splits (val_indep, calib_indep, val_ood)
python -m src.eval.generate_benchmarks

# Phase 3 blind real-STM & CT-QMC bias analysis
python -m src.physics.run_phase3_science

# Export consolidated submissions/ and results/ tables
python scripts/export_deliverables_data.py

# Regenerate all 4 publication figures (300 DPI PNG + vector PDF)
python scripts/make_fig1.py
python scripts/make_fig2_fig3.py
python scripts/make_fig4.py

# Re-execute demonstration Jupyter notebook
python scripts/build_executed_notebook.py
```

---

## Repository Structure

```text
├── README.md                              # Project documentation & reproduction guide
├── LICENSE                                # MIT License (code)
├── pyproject.toml                         # Package metadata & CLI entry point
├── requirements.txt                       # Lean Python dependencies
├── submissions/
│   ├── test_predictions.csv               # Official 240-row 7-col submission (with calibrated sigmas)
│   └── test_predictions_4col.csv          # Official 240-row 4-col point-estimate reference
├── results/
│   ├── benchmark_metrics.json             # Audited held-out metrics across all solvers & S1..S4 cliff
│   ├── dev_predictions.csv                # 60-row dev consensus predictions (1.0000 exact & near-hit)
│   ├── val_indep_predictions.csv          # 288-row held-out synthetic validation predictions
│   ├── val_ood_predictions.csv            # 144-row OOD stress-test predictions
│   ├── dev_fitted_nuisances.csv           # Recovered instrumental warps & R^2 for dev (60 rows)
│   ├── test_fitted_nuisances.csv          # Recovered instrumental warps & R^2 for test (240 rows)
│   └── real_stm_and_qmc_summary.json      # Witnessed blind real-STM, V(0)*nu mu gauge, & QMC bias
├── src/
│   ├── cli.py                             # Unified reproducible CLI across all 3 solvers + consensus
│   ├── shared/                            # Local dataset loader & native 0.25 meV TheoryBank
│   ├── inference/                         # Pure-dI/dV centrosymmetry + BLAS 5D screen + Voronoi-LP solver
│   ├── physics/                           # Joint (I, dI/dV) Wiener profile-likelihood & Phase 3 science
│   ├── alternative/                       # Zero-template equivariant canonicalization + amortized SBI
│   └── eval/                              # Leak-free benchmark generator & standardized evaluator
├── scripts/
│   ├── download_data.py                   # Automatic HF snapshot retriever & integrity verifier
│   ├── run_submission.py                  # Submission runner wrapper
│   ├── export_deliverables_data.py        # Reproducible exporter for submissions/ and results/
│   ├── build_executed_notebook.py         # Live executor for notebooks/demonstration.ipynb
│   └── make_fig*.py / build_*.py          # Publication figure, report, and slide generators
├── notebooks/
│   └── demonstration.ipynb                # Executed Jupyter v4 notebook with embedded live figures
├── figures/
│   ├── fig1_calibration_repair.{pdf,png}  # Nominal failure, warp repair, and 9/9 dev rescue
│   ├── fig2_benchmark_comparison.{pdf,png}# Held-out benchmarks, runtime Pareto, & S1..S4 Bayes EU
│   ├── fig3_parameter_identifiability.{pdf,png} # Equivariant warp recovery & 1/eps compression
│   └── fig4_real_stm_and_qmc.{pdf,png}    # CT-QMC vs IPT bias, blind STM/mu_int, & residual decomp.
└── docs/
    ├── project_summary.{md,pdf}           # 2-page technical executive summary
    ├── technical_note.{md,pdf}            # Full mathematical & physical methods note
    ├── presentation_slides.{pptx,pdf}     # 4-slide widescreen (16:9) presentation deck
    └── narration_script.md                # Timed 2-minute spoken walkthrough script
```

---

## Citations & Licences

- **Code:** Released under the [MIT License](LICENSE) (`Copyright (c) 2026 Ayush Kumar Pandey, Department of Physics, Indian Institute of Technology Roorkee, India`).
- **Dataset & Starter Kit:** `omniscale-ai/cascade-hunters` and `omniscale-ai/tbg-ipt` (MIT code; source data retain their original CC BY 4.0 / author licences and are excluded from Git via `.gitignore`).
- **Theoretical Foundations:** G. Rai, L. Crippa *et al.*, *Phys. Rev. X* **14**, 031045 (2024); D. Călugăru *et al.*, *Low Temp. Phys.* **49**, 640 (2023) [arXiv:2303.03429]; A. Datta *et al.*, *Nat. Commun.* **14**, 5036 (2023).
- **Experimental Datasets:** D. Wong *et al.*, *Nature* **582**, 198 (2020); M. Oh *et al.*, *Nature* **600**, 240 (2021); Y. Choi *et al.*, *Nat. Phys.* **17**, 1375 (2021); J. Yu *et al.*, *Nat. Phys.* **18**, 825 (2022); Q. Hu *et al.*, *Nat. Commun.* **16**, 9516 (2025); Z. Zhang *et al.*, *Nat. Commun.* **17**, 9785 (2026); J. Xiao *et al.* (2026).
