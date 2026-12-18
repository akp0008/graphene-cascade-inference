# Cascade Hunters: Self-Calibrating Physical Inversion & Amortized Simulation-Based Inference for Magic-Angle Twisted Bilayer Graphene STM

**Author:** Ayush Kumar Pandey  
**Affiliation:** Department of Physics, Indian Institute of Technology Roorkee, India  
**Challenge:** [Machine Learning for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/) — Challenge 2.3 (*Cascade Hunters: Teaching AI to Read Magic-Angle Graphene*)  
**Dataset Revision:** `omniscale-ai/cascade-hunters` (`main`, commit `1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc`, post-15 Dec 2026 secret-seed test replacement)

---

## Overview

Scanning tunnelling spectroscopy ($dI/dV(V_b, V_g)$ and $I(V_b, V_g)$) of magic-angle twisted bilayer graphene (MATBG) exhibits a cascade of Fermi-level pinning and integer-filling resets driven by heavy-fermion correlations. Inferring topological heavy-fermion (THF) parameters $(\theta, \varepsilon, w_0/w_1)$ from distorted STM maps fails under nominal template matching (`cascade_hunters.baseline.Baseline`: `0.8333` weighted near-hit on `dev`, `0.8490` on independent synthetic validation `val_indep`, `0.5069` under out-of-distribution warps `val_ood`) because gate-map errors ($V_g = V_{\text{cnp}} + a\nu + b\nu^2$), bias offsets ($dE_0$), tip-induced gating ($\gamma_{\text{tip}}\nu$), broadening, and per-column gain/glitch artifacts shift resets by up to $\Delta\nu \approx 0.6$ and shear the Kondo ridge by up to $6.5\,\text{meV}$.

This repository implements, benchmarks, and cross-validates **three independent inverse paradigms** grounded in exact symmetries of the forward measurement operator and Bayes decision theory:

1. **Pure-$dI/dV$ Self-Calibrating Voronoi-LP Profile-Likelihood (`src/inference/`)**:
   - Theory-agnostic centrosymmetry self-calibration exploiting the exact commutation of odd tip-induced gating ($-\gamma_{\text{tip}}\nu$) with particle-hole inversion $L_{\text{tip}}(dE_0 - E, -\nu) \equiv L_{\text{tip}}(dE_0 + E, \nu)$, paired with per-theory $\nu_{\max} \in \{3.7, 3.8, 3.9, 4.0\}$ boundary awareness.
   - Vectorized two-pass 5D BLAS SGEMM global screening over all 86 IPT cascades (`100.0%` shortlist recall across all 684 labelled spectra).
   - Closed-form analytical projection eliminating per-column gains $C_j > 0$ (setpoint, jitter, tip glitches), relative $c/f$ tip weight $r_{cf} \in [0, 0.65]$, and smooth tip/transmission polynomial $\tau(V)$, followed by a Chebyshev-center interval Linear Program (`scipy.optimize.linprog(method="highs")`) on the native $\Delta\omega = 0.25\,\text{meV}$ grid solving the nearest-neighbor Voronoi feasibility inequalities.
2. **Joint $(I, dI/dV)$ Gauss-Markov Wiener Profile-Likelihood (`src/physics/`)**:
   - Block-diagonal Wiener fusion of $dI/dV$ and DC current $I$ (with an enforced physical floor $\sigma_I \ge 2.5\,\text{pA}$ and verified `current=None` fallback) suppressing $1/f$ pink bias drift without differentiating current noise, paired with Radon Fermi-pinning shear estimation and exact 3-kernel `fftconvolve` refinement.
3. **Zero-Template Equivariant Self-Canonicalization & Amortized SBI (`src/alternative/`)**:
   - Model-free centrosymmetry alignment and Radon deshearing into canonical intrinsic coordinates (`~49–58 ms/spectrum` single-threaded, $>13\times$ faster wall clock than template search), feeding calibration-invariant descriptors (Mellin $\log|z|$ FFTs, dimensionless reset ratios, Hubbard splittings), low-rank class-conditional subspace SBI, and amortized residual MLPs trained strictly on disjoint fresh-seed simulations.
4. **126-Lattice Odd-$\varepsilon$ Bayes Decision Rule**:
   - Because $w_0/w_1 \in \{0.7, 0.9\}$ populates only even $\varepsilon \in \{4, 6, 8, 10\}$, maximizing expected near-hit utility $U(q) = \sum_i p_i\,\mathbb{I}(|\theta_i - \theta_q| \le 0.02,\, |\varepsilon_i - \varepsilon_q| \le 1,\, w_i = w_q)$ over the full 126-point coordinate lattice (including odd $\varepsilon \in \{5, 7, 9\}$ bridges) lifts near-hit accuracy by $+3.5\%$ to $+7.0\%$ over MAP across the extreme broadening and truncation resolution cliff (`S1`–`S4`).

---

## Performance Summary & Scope

To keep evaluation metrics completely transparent, we separate four distinct quantities:
- **(a) Official `dev` split ($n=60$, held-out):** All three independent solvers and their Bayesian log-pool achieve **100.0% (`60/60`) exact and weighted near-hit** vs. `0.8333` (`51/60` near, `43/60` exact) for the official baseline.
- **(b) Independent synthetic benchmarks (`src/eval/`, disjoint `SeedSequence(910001..910003)`):** On held-out `val_indep` ($n=288$), all three solvers achieve **100.0% (`288/288`) exact and weighted near-hit** vs. `0.8490` baseline. On out-of-distribution `val_ood` ($n=144$, combining severe warps, interior-cropped partial windows, uncapped $r_{cf} \le 0.6$, heavy broadening/glitches, and `4–12 pA` DC current noise), all three achieve **100.0% (`144/144`) weighted near-hit** vs. `0.5069` baseline (`144/144` exact for `CascadeInferenceSolver` v2 and `AlternativeSBISolver` v2; `142/144` = `98.61%` exact for `PhysicsInverter`).
- **(c) Blind cross-method agreement on hidden `test` ($n=240$):** All three independent paradigms agree **240/240 (100.0% exact)** on the 240 hidden test spectra.
- **(d) Hidden-test ground-truth status:** **Actual hidden-test accuracy remains unknown** until evaluated by the challenge organizers; the `240/240` figure measures cross-method consistency only.

> **Scope and Model Dependence:** The `100%` recovery rates above hold for spectra generated from the supplied 86-point DMFT(IPT) cascade library passed through the `_pseudoexp.py` forward measurement model. They do **not** imply universal parameter recovery on real experimental STM devices, where omitted many-body physics, intrinsic particle-hole asymmetry, strain, and out-of-grid twist angles dominate post-fit residuals (see Real Experimental Devices & CT-QMC Analysis below).

| Solver | `dev` ($n=60$) w-Near / Exact | `val_indep` ($n=288$) w-Near / Exact | `val_ood` ($n=144$) w-Near / Exact | Wall Time (ms / spec) |
|---|---:|---:|---:|---:|
| Official `Baseline` (nominal) | 0.8333 / 0.7167 | 0.8490 / 0.7292 | 0.5069 / 0.3056 | 7.3 (1T) |
| `PhysicsInverter` (Wiener Prof.-Lik., `src/physics/`) | **1.0000 / 1.0000** | **1.0000 / 1.0000** | **1.0000** / 0.9861 | 670–725 (4T) |
| `CascadeInferenceSolver` v2 (Pure-$dI/dV$ LP, `src/inference/`) | **1.0000 / 1.0000** | **1.0000 / 1.0000** | **1.0000 / 1.0000** | 1179 (4T) |
| `AlternativeSBISolver` v2 (Zero-Template SBI, `src/alternative/`) | **1.0000 / 1.0000** | **1.0000 / 1.0000** | **1.0000 / 1.0000** | **49–58 (1T)** |
| **3-Paradigm Bayesian Log-Pool Consensus** | **1.0000 / 1.0000** | **1.0000 / 1.0000** | **1.0000 / 1.0000** | pooled |

Posterior temperatures were calibrated strictly on `calib_indep` ($n=192$) or disjoint fresh-seed simulations — zero tuning on `dev`, `val_indep`, or `val_ood`. Both `CascadeInferenceSolver` v2 and `AlternativeSBISolver` v2 also retain `100.0%` exact recovery with `current=None` (pure $dI/dV$ only), with zero regressions on `noisy-tip` and `warm-broad`.

---

## Official Submission Files (`submissions/`)

Two schema-validated 240-row test CSVs are provided, sharing identical 240/240 point predictions from the unanimous 3-paradigm consensus (both pass `src.eval.evaluate.validate_submission_csv(..., split="test")` with `valid=True`, 0 errors, and 0 warnings):

- **`submissions/test_predictions_4col.csv` (Recommended primary submission):** 4-column format (`id,theta,eps,w0w1`). Because all three solvers had zero validation errors on `calib_indep` and `val_indep`, sub-grid uncertainty magnitudes cannot be empirically calibrated against observed error events; every row in the 7-column file collapses to the constant half-grid quadrature floor `(0.005 deg, 0.25 eps, 0.01 w0w1)`. Omitting uncalibrated constant sigmas is therefore the more conservative choice.
- **`submissions/test_predictions.csv` (Optional 7-column reference):** Identical point predictions with the documented half-grid quadrature floor uncertainties (`id,theta,eps,w0w1,theta_sigma,eps_sigma,w0w1_sigma`).

---

## Real Experimental Devices & CT-QMC Analysis

1. **CT-QMC vs. IPT Systematic Solver Bias:** On the apples-to-apples THF benchmark (`cascade_plot_2`: $\theta=1.05^\circ, \varepsilon=6, w_0/w_1=0.8, T=11.6\,\text{K}$, zero strain), DMFT(IPT) shrinks Fermi-level pinned windows by **$2.13\times$** ($\nu \ge 0$: $1.20\text{–}1.30$ vs. $2.705$ in CT-QMC), shifts resets to pre-integer fillings, and doubles the CNP Hubbard splitting ($54.75\,\text{meV}$ vs. $27.0\,\text{meV}$). Inverting CT-QMC spectra through the IPT model via both `PhysicsInverter` and frozen `AlternativeSBISolver` v2 yields a consistent systematic bias vector $(\Delta\theta \approx -0.033^\circ\text{ to }-0.049^\circ,\; \Delta\varepsilon \approx +2.6\text{ to }+3.95)$ toward weaker effective $U_1/|\gamma|$.
2. **Witnessed Blind Real-STM Inversion & Device Metadata Reconciliation:** Blind fits were cryptographically witnessed (`SHA-256: c4226ccfe809231938aa18c246e992bda9f84798db095fe44a72802ad7e46c81`) prior to comparing published device angles in `experiment/*/meta.json`:
   - **Wong 2020 vs. Oh 2021 reconciliation:** Although the challenge README mentions testing consistency between Wong 2020 and Oh 2021 as `"one device"`, the supplied dataset metadata (`experiment/wong2020/meta.json` and `experiment/oh2021/meta.json`) explicitly document distinct physical devices: `wong2020` Device A (`fig1c_low_res`, `fig1c_high_res`, AA site, $\theta_{\text{pub}}=1.06^\circ$, $9.48\,\text{V}/\nu$), `wong2020` Device B (`fig3a` at $B_\perp=0\,\text{T}$ and `fig3b` at $B_\perp=9\,\text{T}$, AB site, $\theta_{\text{pub}}=1.05^\circ$, $0.2\%$ strain), and `oh2021` Device A (`fig1c`, `fig1d`, AA site, $\theta_{\text{pub}}=1.13^\circ$ — outside the $1.10^\circ$ IPT grid ceiling — $0.4\%$ strain, $12.12\,\text{V}/\nu$). True within-device pairs in the supplied data are `wong2020 fig1c_low_res` vs. `fig1c_high_res`, `oh2021 fig1c` vs. `fig1d`, and `xiao2026 fig4a` vs. `fig4b`, all of which show tight within-device reproducibility.
   - **Single-carrier vs. two-sided spectra:** On single-carrier / low-asymmetry panels (`wong2020/fig1c_high_res`: $\hat\theta=1.049^\circ\pm 0.020^\circ$ vs. $1.06^\circ$; `wong2020/fig3a` Device B AB-site $0\,\text{T}$: $1.054^\circ\pm 0.011^\circ$ vs. $1.05^\circ$), blind fits lie within $0.6\sigma$ of $\theta_{\text{pub}}$, while two-sided devices exhibit intrinsic particle-hole asymmetry ($\mathcal{A}_{\text{PH}}=0.21\text{–}0.52$) and downward $\Delta\theta$ shifts consistent in sign and magnitude with the QMC-to-IPT bias vector.
3. **Observed Structured Residuals vs. Candidate Physical Mechanisms:** Projecting real-STM post-fit residuals onto the 5D calibration-warp Jacobian tangent space shows that axis warps converge cleanly (`0.1%–2.5%` residual energy in the warp tangent space), while total residual remains `29%–50%`, of which **`66.5%–82.6%`** is spatially coherent structure orthogonal to instrumental calibration. **Candidate physical explanations** for these observed structured residuals include IPT dynamic under-screening, intrinsic particle-hole asymmetry, heterostrain, device-specific tunnelling effects (such as the $\pm 22\,\text{mV}$ inelastic hBN phonon gap in `zhang2026/fig1b`), and possible symmetry-breaking orders (for example, `choi2021natphys/fig4a` yields a similar low-energy IPT fit to the ordered CT-QMC `cascade_plot_5` reference, though post-fit residuals alone do not uniquely prove K-IVC or any single ordered ground state).
4. **Thermodynamic $\mu(\nu)$ Chemical-Potential Convention Alignment:** In `tbg-ipt` (`src/thf.py` L37), raw `z["mu"]` stores the total chemical potential including the classical $q=0$ double-gate capacitor Hartree energy $V(0)\nu$, whereas experimental compressibility integrals subtract geometric gate capacitance. Applying the standard convention alignment $\mu_{\text{int}}(\nu) = \mu_{\text{IPT}}(\nu) - V(0)\nu$ (zero free parameters) aligns the two definitions and reduces Zhang *et al.* (2026) `fig2c_mu` ($T=11.5\,\text{K}$, $\theta_{\text{pub}}=1.06^\circ$) RMSE from `58.71` to `3.42 meV`, selecting `th1.06_w0.7_xi10_eps10` ($\hat\theta=1.06^\circ$).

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
Fetches the verified post-Dec-15-2026 Hugging Face revision (`1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc`) into `data/cascade-hunters` and verifies expected counts (`86` IPT cascades, `24` CT-QMC files, `60` dev, `240` test, `7` experimental datasets / `20` panels).

### 3. Live End-to-End Inference via Unified CLI (`src/cli.py`)
All solvers compute predictions live from raw `(bias, gate, didv, current)` arrays without reading any pre-saved CSV/NPZ predictions:
```bash
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4

# Pure-dI/dV Voronoi-LP profile-likelihood solver (recommended 4-col test CSV)
python scripts/run_submission.py --solver inference --split test --workers 4 --no-sigmas --out submissions/test_predictions_4col.csv

# Joint (I, dI/dV) Wiener physical profile-likelihood inverter
python scripts/run_submission.py --solver physics --split test --workers 4 --out work/physics/test_submission_physics.csv

# Train & evaluate Zero-Template Amortized SBI from scratch (~90s on 4 threads)
python -m src.alternative.run_experiment --n-train 180 --n-calib 20 --n-calib-stress 12 --tag _v2 --workers 4
python scripts/run_submission.py --solver alternative --split test --out work/alternative/test_preds_v2_bayes.csv

# Live 3-Paradigm Bayesian Log-Pooled Consensus
python scripts/run_submission.py --solver consensus --split test --workers 4 --no-sigmas --out submissions/test_predictions_4col.csv
```

Verify official dev score and strict 240-row test CSV schema:
```bash
CASCADE_HUNTERS_DATA=data/cascade-hunters python -m cascade_hunters.score results/dev_predictions.csv
python -m src.eval.evaluate submissions/test_predictions_4col.csv --split test --validate-only
python -m src.eval.evaluate submissions/test_predictions.csv --split test --validate-only
```

### 4. Reproducing Benchmarks, Real-Data/QMC Analysis, Figures, Notebook & Documents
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
│   ├── test_predictions_4col.csv          # Recommended 240-row 4-col submission (point estimates)
│   └── test_predictions.csv               # Optional 240-row 7-col submission (with half-grid floor sigmas)
├── results/
│   ├── benchmark_metrics.json             # Audited held-out metrics across all solvers & S1..S4 cliff
│   ├── dev_predictions.csv                # 60-row dev consensus predictions (1.0000 exact & near-hit)
│   ├── val_indep_predictions.csv          # 288-row held-out synthetic validation predictions
│   ├── val_ood_predictions.csv            # 144-row OOD stress-test predictions
│   ├── dev_fitted_nuisances.csv           # Recovered instrumental warps & R^2 for dev (60 rows)
│   ├── test_fitted_nuisances.csv          # Recovered instrumental warps & R^2 for test (240 rows)
│   └── real_stm_and_qmc_summary.json      # Witnessed blind real-STM, mu_int alignment, & QMC bias
├── src/
│   ├── cli.py                             # Unified live CLI across all 3 independent solvers + consensus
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
