"""Phase 3 Scientific Investigation: Blind Real-STM Inversion & Quantitative IPT-vs-CT-QMC Analysis.

Strictly separated two-stage execution for verifiable blind scientific integrity:
  1. `--stage blind_real`:
       - Loads all real experimental panels WITHOUT reading `twist_angle_deg` (explicitly stripped).
       - Handles standard STM `didv(bias, gate)` (Wong 2020, Oh 2021, Choi 2021), 2D bias-gated
         planar/QTM tunnelling `didv(bias, nu_2d)` (Zhang 2026, Xiao 2026), momentum-integrated QTM,
         and thermodynamic `mu(nu)` / `dmu/dn` compressibility cascades (Zhang 2026, Yu 2022, Xiao 2026).
       - Never forces particle-hole symmetry on real devices: measures model-free `ph_asymmetry` and
         fits two-sided cascades three ways (`full`, `hole_only` nu < 0, `electron_only` nu > 0).
       - Freezes results to `work/physics/real_blind_predictions.json` + `.sha256` BEFORE unblinding.
  2. `--stage unblind_and_qmc`:
       - Verifies SHA-256 of frozen `real_blind_predictions.json` without modifying it.
       - Compares blind predictions against published `twist_angle_deg` and evaluates device-level
         consistency (Wong 2020 low-res vs high-res; Wong Fig. 3a vs 3b; Oh 2021 Fig. 1c vs 1d;
         Zhang 2026 tunnelling vs thermodynamics).
       - Loads all 5 local CT-QMC reference cascades (`cascade_plot_1,2,3,5,6` by L. Crippa),
         compares pinned window widths, reset timings, and Hubbard peak energies vs IPT, and inverts
         both clean QMC and STM-distorted QMC pseudo-experiments through `PhysicsInverter` to measure
         systematic theoretical approximation bias on `(theta, eps, w0/w1)` and orthogonal structured
         theory residuals vs instrumental calibration warps.
"""
from __future__ import annotations

import argparse
import hashlib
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

import cascade_hunters as ch
from cascade_hunters.forward import Grid, LEVELS, PROFILES, TheoryCascade, make_pseudo, params_for, DV

from src.physics import (
    PhysicsInverter,
    TheoryGridCache,
    decompose_structured_residuals,
    extract_intrinsic_cascade_features,
    fuse_channels,
    gate_to_nu_safe,
)


def _load_blind_experiment(dataset: str, panel: str) -> dict:
    """Load real experiment arrays and calibration while stripping all twist_angle fields."""
    raw = ch.load_experiment(dataset, panel)
    pmeta_clean = {
        k: v
        for k, v in (raw.get("panel_meta") or {}).items()
        if "twist" not in k.lower() and "angle" not in k.lower() and k not in ("description", "title")
    }
    assert "twist_angle_deg" not in pmeta_clean
    out = {k: v for k, v in raw.items() if k not in ("meta", "panel_meta")}
    out["panel_meta_blind"] = pmeta_clean
    return out


def _nominal_vcnp_and_dv(pmeta_blind: dict) -> tuple[float, float]:
    cal = pmeta_blind.get("gate_to_filling") or {}
    if "V_g_nu_minus4" in cal and "V_g_nu_plus4" in cal:
        vc = 0.5 * (float(cal["V_g_nu_minus4"]) + float(cal["V_g_nu_plus4"]))
        dv = (float(cal["V_g_nu_plus4"]) - float(cal["V_g_nu_minus4"])) / 8.0
        return vc, dv
    if "V_g_cnp" in cal and "V_per_nu" in cal:
        return float(cal["V_g_cnp"]), float(cal["V_per_nu"])
    if "V_g_cnp_at_Vb0" in cal and "V_per_nu" in cal:
        return float(cal["V_g_cnp_at_Vb0"]), float(cal["V_per_nu"])
    return 0.0, 9.5


def _bin_downsample_columns(
    gate: np.ndarray,
    didv: np.ndarray,
    current: np.ndarray | None,
    max_cols: int = 105,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Bin-average ultra-dense gate sweeps (e.g. 551-601 cols) to ~100 columns to boost SNR & match theory spacing."""
    n_g = len(gate)
    if n_g <= max_cols:
        return gate, didv, current
    edges = np.linspace(0, n_g, max_cols + 1, dtype=int)
    g_out = np.empty(max_cols, dtype=np.float64)
    G_out = np.empty((didv.shape[0], max_cols), dtype=np.float64)
    I_out = np.empty((didv.shape[0], max_cols), dtype=np.float64) if current is not None else None
    for k in range(max_cols):
        s = slice(edges[k], edges[k + 1])
        g_out[k] = float(np.mean(gate[s]))
        G_out[:, k] = np.mean(didv[:, s], axis=1)
        if I_out is not None:
            I_out[:, k] = np.mean(current[:, s], axis=1)
    return g_out, G_out, I_out


def _regrid_nu2d_map(bias: np.ndarray, nu_2d: np.ndarray, didv: np.ndarray, nu_max_abs: float = 3.90) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Regrid a bias-gated 2D filling map didv(bias, gate_idx) with per-pixel nu_2d(bias, gate_idx) onto constant nu."""
    b = np.asarray(bias, dtype=np.float64)
    N2 = np.asarray(nu_2d, dtype=np.float64)
    G = np.asarray(didv, dtype=np.float64)
    sel_b = np.abs(b) <= 75.5
    b_sub = b[sel_b]
    N2_sub = N2[sel_b, :]
    G_sub = G[sel_b, :]

    # Common filling range covered by at least 80% of bias rows within [-75, 75] mV
    row_mins = np.min(N2_sub, axis=1)
    row_maxs = np.max(N2_sub, axis=1)
    nu_lo = max(-nu_max_abs, float(np.percentile(row_mins, 85)))
    nu_hi = min(nu_max_abs, float(np.percentile(row_maxs, 15)))
    n_pts = max(int(round((nu_hi - nu_lo) / 0.08)) + 1, 25)
    nu_grid = np.linspace(nu_lo, nu_hi, n_pts)

    G_reg = np.empty((len(b_sub), len(nu_grid)), dtype=np.float64)
    for i in range(len(b_sub)):
        row_nu = N2_sub[i, :]
        ord_i = np.argsort(row_nu)
        G_reg[i, :] = np.interp(nu_grid, row_nu[ord_i], G_sub[i, ord_i])
    return b_sub, nu_grid, G_reg


def _summarize_inversion(res, bias: np.ndarray, gate: np.ndarray) -> dict:
    nuis = res.fitted_nuisances
    fused = fuse_channels(bias, gate, nuis["G_fused"], current=None, is_real_lockin=True)
    decomp = decompose_structured_residuals(
        fused.bias, fused.gate, nuis["G_fused"], nuis["G_pred"], fused.pixel_weights,
        nuis["V_cnp"], nuis["dV_per_nu"], nuis["c_nl"], nuis["dE0"],
    )
    nu_fit = gate_to_nu_safe(fused.gate, nuis["V_cnp"], nuis["dV_per_nu"], nuis["c_nl"])
    feats_obs = extract_intrinsic_cascade_features(
        fused.bias, nu_fit, nuis["G_fused"], dE0=nuis["dE0"], gamma_tip=nuis["gamma_tip"]
    )
    feats_pred = extract_intrinsic_cascade_features(
        fused.bias, nu_fit, nuis["G_pred"], dE0=nuis["dE0"], gamma_tip=nuis["gamma_tip"]
    )
    top3_idx = np.argsort(res.posterior)[::-1][:3]
    return dict(
        theta=res.theta,
        eps=res.eps,
        w0w1=res.w0w1,
        theta_sigma=res.theta_sigma,
        eps_sigma=res.eps_sigma,
        w0w1_sigma=res.w0w1_sigma,
        map_cascade=res.map_cascade,
        map_theta=res.map_theta,
        map_eps=res.map_eps,
        map_w0w1=res.map_w0w1,
        cont_theta=res.cont_theta,
        cont_eps=res.cont_eps,
        cont_w0w1=res.cont_w0w1,
        posterior_entropy=round(res.posterior_entropy, 4),
        near_hit_prob=round(res.near_hit_prob, 4),
        top3_posterior_indices=[int(i) for i in top3_idx],
        top3_posterior_probs=[round(float(res.posterior[i]), 4) for i in top3_idx],
        ph_asymmetry_index=round(res.self_cal.ph_asymmetry, 4),
        ph_overlap_frac=round(res.self_cal.ph_overlap_frac, 4),
        fitted_nuisances={
            k: round(float(v), 5)
            for k, v in nuis.items()
            if isinstance(v, (int, float, np.floating))
        },
        residual_decomposition=decomp,
        observed_cascade_features=feats_obs,
        best_ipt_cascade_features=feats_pred,
    )


def _fit_thermodynamic_mu(nu_obs: np.ndarray, mu_obs_meV: np.ndarray, ipt_mu_bank: list[dict]) -> dict:
    """Blindly invert experimental chemical potential mu(nu) against the 86 theoretical IPT mu(nu) curves."""
    nu = np.asarray(nu_obs, dtype=np.float64)
    mu = np.asarray(mu_obs_meV, dtype=np.float64)
    ok = np.isfinite(nu) & np.isfinite(mu) & (np.abs(nu) <= 3.85)
    nu, mu = nu[ok], mu[ok]
    ord_n = np.argsort(nu)
    nu, mu = nu[ord_n], mu[ord_n]

    # Test PH antisymmetry of experimental mu(nu) - mu(0): mu(-nu) - mu(0) vs -(mu(+nu) - mu(0))
    mu0 = float(np.interp(0.0, nu, mu)) if (nu[0] <= 0.0 <= nu[-1]) else 0.0
    mu_centered = mu - mu0
    nu_sym = np.linspace(0.2, min(3.7, float(min(-nu[0], nu[-1]))), 40) if (nu[0] < -0.5 and nu[-1] > 0.5) else np.array([])
    if len(nu_sym) >= 10:
        mp_pos = np.interp(nu_sym, nu, mu_centered)
        mp_neg = np.interp(-nu_sym, nu, mu_centered)
        ph_mu_asym = float(np.sqrt(np.mean((mp_pos + mp_neg) ** 2) / (np.mean(mp_pos**2 + mp_neg**2) + 1e-9)))
    else:
        ph_mu_asym = None

    # Profile over small lever-arm scale s_nu in [0.92, 1.08], CNP shift dnu in [-0.12, +0.12], and offset mu_shift
    losses = np.empty(len(ipt_mu_bank), dtype=np.float64)
    best_scales = []
    for k, th_item in enumerate(ipt_mu_bank):
        tnu_m = th_item["nu_mirrored"]
        tmu_m = th_item["mu_mirrored"]
        best_l = 1e30
        best_par = (1.0, 0.0, 0.0)
        for s_nu in np.linspace(0.93, 1.07, 9):
            for dnu in np.linspace(-0.10, 0.10, 9):
                q_nu = (nu - dnu) * s_nu
                in_dom = (q_nu >= tnu_m[0]) & (q_nu <= tnu_m[-1])
                if np.mean(in_dom) < 0.75:
                    continue
                pred = np.interp(q_nu[in_dom], tnu_m, tmu_m)
                obs_s = mu_centered[in_dom]
                # Allow constant offset mu_shift (DO NOT rescale amplitude, because Delta mu IS interaction scale 1/eps!)
                shift = float(np.mean(obs_s - pred))
                mse = float(np.mean((obs_s - (pred + shift)) ** 2))
                if mse < best_l:
                    best_l = mse
                    best_par = (float(s_nu), float(dnu), shift)
        losses[k] = best_l
        best_scales.append(best_par)

    min_l = float(np.min(losses))
    s2 = max(min_l, 1.5) / 18.0
    dl = np.clip((losses - min_l) / (2.0 * s2), 0.0, 100.0)
    p = np.exp(-dl)
    p /= np.sum(p)

    thetas = np.array([x["theta"] for x in ipt_mu_bank])
    epss = np.array([x["eps"] for x in ipt_mu_bank])
    w0w1s = np.array([x["w0w1"] for x in ipt_mu_bank])
    best_i = int(np.argmin(losses))
    bm = ipt_mu_bank[best_i]

    cont_th = float(np.sum(p * thetas))
    cont_ep = float(np.sum(p * epss))
    th_sig = float(np.sqrt(np.sum(p * (thetas - bm["theta"]) ** 2) + 0.015**2))
    ep_sig = float(np.sqrt(np.sum(p * (epss - bm["eps"]) ** 2) + 0.60**2))

    return dict(
        modality="thermodynamic_chemical_potential_mu_of_nu",
        map_cascade=bm["name"],
        theta=bm["theta"],
        eps=bm["eps"],
        w0w1=bm["w0w1"],
        cont_theta=round(cont_th, 4),
        cont_eps=round(cont_ep, 3),
        theta_sigma=round(th_sig, 4),
        eps_sigma=round(ep_sig, 3),
        rmse_meV=round(float(np.sqrt(min_l)), 3),
        obs_mu_span_meV=round(float(np.percentile(mu_centered, 98) - np.percentile(mu_centered, 2)), 2),
        ph_mu_asymmetry=None if ph_mu_asym is None else round(ph_mu_asym, 4),
        fitted_nu_scale=round(best_scales[best_i][0], 4),
        fitted_dnu_cnp=round(best_scales[best_i][1], 4),
    )


def _load_ipt_mu_bank() -> list[dict]:
    data_root = Path(os.environ["CASCADE_HUNTERS_DATA"])
    out = []
    for row in ch.theory_index():
        z = np.load(data_root / f"theory/ipt/{row['name']}.npz")
        nu_pos = np.round(z["nu"].astype(np.float64), 2)
        mu_pos = z["mu"].astype(np.float64)
        mu0 = float(mu_pos[0]) if abs(nu_pos[0]) < 1e-6 else float(np.interp(0.0, nu_pos, mu_pos))
        dmu_pos = mu_pos - mu0
        neg = nu_pos > 1e-9
        nu_m = np.concatenate([-nu_pos[neg][::-1], nu_pos])
        mu_m = np.concatenate([-dmu_pos[neg][::-1], dmu_pos])
        out.append(dict(name=row["name"], theta=row["theta"], eps=row["eps"], w0w1=row["w0w1"], nu_mirrored=nu_m, mu_mirrored=mu_m))
    return out


def run_blind_real_stage(cache: TheoryGridCache, temp_scale: float, unc_scale: float) -> Path:
    """Strictly blind real-data inversion -> frozen `work/physics/real_blind_predictions.json`."""
    out_path = ROOT / "work" / "physics" / "real_blind_predictions.json"
    sha_path = ROOT / "work" / "physics" / "real_blind_predictions.sha256"
    if out_path.exists() and sha_path.exists():
        print(f"[phase3] Frozen blind predictions already exist at {out_path}; preserving immutability.", flush=True)
        return out_path

    inv_real = PhysicsInverter(
        cache=cache,
        top_k_refine=12,
        r_cf_max=0.80,
        sigma_I_floor=0.008,
        temp_scale=temp_scale,
        unc_scale=unc_scale,
        decision_rule="bayes_126",
        allow_clipping_inference=False,
        is_real_lockin=True,
    )
    cascade_names = [t.name for t in cache.theories]

    blind_records = {}

    # 1. Standard STM dI/dV(bias, gate) panels
    stm_panels = [
        ("wong2020", "fig1c_low_res"),
        ("wong2020", "fig1c_high_res"),
        ("wong2020", "fig3a"),
        ("wong2020", "fig3b"),
        ("oh2021", "fig1c"),
        ("oh2021", "fig1d"),
        ("choi2021natphys", "fig4a"),
    ]
    for ds, panel in stm_panels:
        e = _load_blind_experiment(ds, panel)
        vc_nom, dv_nom = _nominal_vcnp_and_dv(e["panel_meta_blind"])
        bias = np.asarray(e["bias"], dtype=np.float64)
        gate = np.asarray(e["gate"], dtype=np.float64)
        didv = np.asarray(e["didv"], dtype=np.float64)
        curr = np.asarray(e["current"], dtype=np.float64) if "current" in e else None

        # Restrict to flat-band domain |nu_nom| <= 3.92 and |bias| <= 76 mV so remote-band regions (|nu|>4) don't clamp
        nu_nom = (gate - vc_nom) / dv_nom
        keep_g = np.abs(nu_nom) <= 3.92
        keep_b = np.abs(bias) <= 76.0
        g_sub = gate[keep_g]
        b_sub = bias[keep_b]
        G_sub = didv[keep_b][:, keep_g]
        I_sub = curr[keep_b][:, keep_g] if curr is not None else None
        g_sub, G_sub, I_sub = _bin_downsample_columns(g_sub, G_sub, I_sub, max_cols=105)

        meta = dict(nominal_gate_calibration=dict(V_cnp=vc_nom, dV_per_nu=dv_nom))
        res_full = inv_real.predict(G_sub, g_sub, b_sub, I_sub, meta=meta)
        rec = dict(
            dataset=ds,
            panel=panel,
            modality="STM_dIdV",
            nominal_calibration=dict(V_cnp=round(vc_nom, 4), dV_per_nu=round(dv_nom, 4)),
            nu_nom_span=[round(float((g_sub[0] - vc_nom) / dv_nom), 3), round(float((g_sub[-1] - vc_nom) / dv_nom), 3)],
            bias_mV_span=[round(float(b_sub[0]), 2), round(float(b_sub[-1]), 2)],
            full_fit=_summarize_inversion(res_full, b_sub, g_sub),
        )
        rec["full_fit"]["top3_cascades"] = [cascade_names[i] for i in rec["full_fit"].pop("top3_posterior_indices")]

        # Explicit Particle-Hole Symmetry Test: fit hole-doped (nu < 0) and electron-doped (nu > 0) halves independently!
        nu_sub = (g_sub - vc_nom) / dv_nom
        hole_m = nu_sub <= -0.05
        elec_m = nu_sub >= 0.05
        if np.count_nonzero(hole_m) >= 18 and np.count_nonzero(elec_m) >= 18:
            res_hole = inv_real.predict(G_sub[:, hole_m], g_sub[hole_m], b_sub, I_sub[:, hole_m] if I_sub is not None else None, meta=meta)
            res_elec = inv_real.predict(G_sub[:, elec_m], g_sub[elec_m], b_sub, I_sub[:, elec_m] if I_sub is not None else None, meta=meta)
            sh = _summarize_inversion(res_hole, b_sub, g_sub[hole_m])
            se = _summarize_inversion(res_elec, b_sub, g_sub[elec_m])
            sh["top3_cascades"] = [cascade_names[i] for i in sh.pop("top3_posterior_indices")]
            se["top3_cascades"] = [cascade_names[i] for i in se.pop("top3_posterior_indices")]
            rec["hole_side_only_fit"] = sh
            rec["electron_side_only_fit"] = se
            rec["electron_minus_hole_shift"] = dict(
                d_cont_theta=round(se["cont_theta"] - sh["cont_theta"], 4),
                d_cont_eps=round(se["cont_eps"] - sh["cont_eps"], 3),
                same_w0w1=bool(abs(se["w0w1"] - sh["w0w1"]) < 1e-6),
            )

        key = f"{ds}/{panel}"
        blind_records[key] = rec
        print(f"[blind_real] {key}: theta={rec['full_fit']['theta']} (cont {rec['full_fit']['cont_theta']}) +- {rec['full_fit']['theta_sigma']}, eps={rec['full_fit']['eps']} +- {rec['full_fit']['eps_sigma']}, w0w1={rec['full_fit']['w0w1']}, PH_asym={rec['full_fit']['ph_asymmetry_index']}", flush=True)

    # 2. 2D Bias-Gated Planar & QTM Tunnelling Panels (`zhang2026/fig1b`, `xiao2026/fig4a`, `xiao2026/fig4b`)
    for ds, panel in [("zhang2026", "fig1b"), ("xiao2026", "fig4a"), ("xiao2026", "fig4b")]:
        e = _load_blind_experiment(ds, panel)
        b_reg, nu_grid, G_reg = _regrid_nu2d_map(e["bias"], e["nu_2d"], e["didv"], nu_max_abs=3.90)
        meta_unit = dict(nominal_gate_calibration=dict(V_cnp=0.0, dV_per_nu=1.0))
        res_2d = inv_real.predict(G_reg, nu_grid, b_reg, current=None, meta=meta_unit)
        s2d = _summarize_inversion(res_2d, b_reg, nu_grid)
        s2d["top3_cascades"] = [cascade_names[i] for i in s2d.pop("top3_posterior_indices")]
        rec = dict(
            dataset=ds,
            panel=panel,
            modality="2D_bias_gated_tunnelling_regridded_to_constant_nu",
            nu_nom_span=[round(float(nu_grid[0]), 3), round(float(nu_grid[-1]), 3)],
            bias_mV_span=[round(float(b_reg[0]), 2), round(float(b_reg[-1]), 2)],
            full_fit=s2d,
        )
        hole_m = nu_grid <= -0.05
        elec_m = nu_grid >= 0.05
        if np.count_nonzero(hole_m) >= 15 and np.count_nonzero(elec_m) >= 15:
            rh = inv_real.predict(G_reg[:, hole_m], nu_grid[hole_m], b_reg, current=None, meta=meta_unit)
            re = inv_real.predict(G_reg[:, elec_m], nu_grid[elec_m], b_reg, current=None, meta=meta_unit)
            sh = _summarize_inversion(rh, b_reg, nu_grid[hole_m])
            se = _summarize_inversion(re, b_reg, nu_grid[elec_m])
            sh["top3_cascades"] = [cascade_names[i] for i in sh.pop("top3_posterior_indices")]
            se["top3_cascades"] = [cascade_names[i] for i in se.pop("top3_posterior_indices")]
            rec["hole_side_only_fit"] = sh
            rec["electron_side_only_fit"] = se
            rec["electron_minus_hole_shift"] = dict(
                d_cont_theta=round(se["cont_theta"] - sh["cont_theta"], 4),
                d_cont_eps=round(se["cont_eps"] - sh["cont_eps"], 3),
            )
        key = f"{ds}/{panel}"
        blind_records[key] = rec
        print(f"[blind_real] {key}: theta={s2d['theta']} (cont {s2d['cont_theta']}) +- {s2d['theta_sigma']}, eps={s2d['eps']}, w0w1={s2d['w0w1']}", flush=True)

    # 3. Thermodynamic Chemical Potential mu(nu) & Inverse Compressibility dmu/dn Panels
    ipt_mu_bank = _load_ipt_mu_bank()

    # zhang2026/fig2c_mu (lowest temperature row T = 4.6 K; nu >= 0)
    ez_mu = _load_blind_experiment("zhang2026", "fig2c_mu")
    i_lowT = int(np.argmin(ez_mu["T_K"]))
    blind_records["zhang2026/fig2c_mu"] = dict(
        dataset="zhang2026",
        panel="fig2c_mu",
        T_K=round(float(ez_mu["T_K"][i_lowT]), 2),
        thermo_fit=_fit_thermodynamic_mu(ez_mu["nu"], ez_mu["mu_meV"][i_lowT], ipt_mu_bank),
    )

    # xiao2026 thermodynamic mu(nu) panels (fitted strictly from [nu, mu_meV] arrays without using panel string!)
    for p_mu in ("mu_0p98deg", "mu_1p13deg"):
        ex_m = _load_blind_experiment("xiao2026", p_mu)
        blind_records[f"xiao2026/{p_mu}"] = dict(
            dataset="xiao2026",
            panel=p_mu,
            thermo_fit=_fit_thermodynamic_mu(ex_m["nu"], ex_m["mu_meV"], ipt_mu_bank),
        )

    payload = dict(
        protocol="STRICT_BLIND_SPECTRAL_AND_THERMODYNAMIC_FIT_PRIOR_TO_TWIST_ANGLE_LOOKUP",
        timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        inverter_config=dict(
            temp_scale=temp_scale,
            unc_scale=unc_scale,
            is_real_lockin=True,
            allow_clipping_inference=False,
            forced_particle_hole_symmetry=False,
        ),
        panels=blind_records,
    )
    txt = json.dumps(payload, indent=2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(txt)
    digest = hashlib.sha256(txt.encode("utf-8")).hexdigest()
    sha_path.write_text(f"{digest}  real_blind_predictions.json\n")
    print(f"[blind_real] FROZEN {out_path} (SHA-256: {digest})", flush=True)
    return out_path


def _resample_to_uniform_w(w_in: np.ndarray, A_in: np.ndarray, wmax: float = 200.0, dw: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Resample QMC A(nu, w) onto a uniform symmetric w grid (critical since MaxEnt QMC grids are logarithmic!)."""
    m = int(round(wmax / dw))
    w_uni = np.arange(-m, m + 1, dtype=np.float64) * dw
    ord_w = np.argsort(w_in)
    ws = w_in[ord_w]
    As = A_in[:, ord_w]
    A_uni = np.array([np.interp(w_uni, ws, row, left=0.0, right=0.0) for row in As], dtype=np.float64)
    return w_uni, np.maximum(A_uni, 0.0)


def _load_qmc_cascades() -> dict[str, dict]:
    """Load Lorenzo Crippa's 5 local CT-QMC reference cascades onto a uniform symmetric w grid."""
    qdir = Path(os.environ["CASCADE_HUNTERS_DATA"]) / "theory" / "qmc"
    out = {}

    # cascade_plot_1: 8-band model, T = 5.8 K, symmetric
    w1_raw = np.loadtxt(qdir / "cascade_plot_1" / "w.dat")
    nu1 = np.loadtxt(qdir / "cascade_plot_1" / "nu.dat")
    A1_raw = np.loadtxt(qdir / "cascade_plot_1" / "cascades_full.dat")  # (len(nu), len(w))
    ord1 = np.argsort(nu1)
    w1, A1 = _resample_to_uniform_w(w1_raw, A1_raw[ord1])
    out["cascade_plot_1_8band_T5.8K_symm"] = dict(
        w=w1, nu=nu1[ord1], A=A1,
        true_model="8-band model (Datta et al. 2023), strain=0, T=5.8 K, symmetric",
        ref_theta=1.05, ref_eps=6.0, ref_w0w1=0.8,
    )

    # cascade_plot_2, 3, 6: THF model (occupation = nu + 12)
    for tag, folder, desc in [
        ("cascade_plot_2_THF_T11.6K_symm_unstrained", "cascade_plot_2", "THF model, strain=0%, no relax, T=11.6 K, symmetric"),
        ("cascade_plot_3_THF_T11.6K_symm_strain0.15pct", "cascade_plot_3", "THF model, strain=0.15% relaxed, T=11.6 K, symmetric"),
        ("cascade_plot_6_THF_T46.4K_symm_unstrained", "cascade_plot_6", "THF model, strain=0%, T=46.4 K, symmetric"),
    ]:
        fn = "Aw_tot.dat" if folder == "cascade_plot_6" else "aw_tot.dat"
        d = np.loadtxt(qdir / folder / fn)
        occ = np.unique(d[:, 0])
        Aq_rows = []
        w_uni_ref = None
        for oc in occ:
            sub = d[np.abs(d[:, 0] - oc) < 1e-7]
            w_u, a_u = _resample_to_uniform_w(sub[:, 1], sub[:, 2][None, :])
            w_uni_ref = w_u
            Aq_rows.append(a_u[0])
        out[tag] = dict(
            w=w_uni_ref, nu=occ - 12.0, A=np.stack(Aq_rows, axis=0),
            true_model=desc, ref_theta=1.05, ref_eps=6.0, ref_w0w1=0.8,
        )

    # cascade_plot_5: THF ordered K-IVC / K-IVC+VP, T = 5.8 K (A_tot.csv with header, logarithmic omega grid!)
    p5_csv = qdir / "cascade_plot_5" / "A_tot.csv"
    d5 = np.loadtxt(p5_csv, delimiter=",", skiprows=1)
    nu5_neg = np.unique(d5[:, 0])
    A5_rows = []
    w5_uni = None
    for n_val in nu5_neg:
        sub = d5[np.abs(d5[:, 0] - n_val) < 1e-7]
        w_u, a_u = _resample_to_uniform_w(sub[:, 1], sub[:, 2][None, :])
        w5_uni = w_u
        A5_rows.append(a_u[0])
    A5_neg = np.stack(A5_rows, axis=0)
    strict_neg = nu5_neg < -1e-9
    nu5 = np.concatenate([nu5_neg, -nu5_neg[strict_neg][::-1]])
    A5 = np.concatenate([A5_neg, A5_neg[strict_neg][::-1, ::-1]], axis=0)
    out["cascade_plot_5_THF_T5.8K_ordered_KIVC"] = dict(
        w=w5_uni, nu=nu5, A=A5,
        true_model="THF model, strain=0%, T=5.8 K, ORDERED K-IVC (nu=0,+-2) & K-IVC+VP (nu=+-1)",
        ref_theta=1.05, ref_eps=6.0, ref_w0w1=0.8,
    )
    return out


def run_unblind_and_qmc_stage(cache: TheoryGridCache, temp_scale: float, unc_scale: float) -> None:
    """Verify frozen blind real predictions, unblind twist angles, and run IPT-vs-CT-QMC inversion experiments."""
    blind_path = ROOT / "work" / "physics" / "real_blind_predictions.json"
    sha_path = ROOT / "work" / "physics" / "real_blind_predictions.sha256"
    assert blind_path.exists() and sha_path.exists(), "Must run `--stage blind_real` and freeze predictions first!"

    raw_bytes = blind_path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    recorded_sha = sha_path.read_text().split()[0]
    assert actual_sha == recorded_sha, f"SHA-256 mismatch on frozen blind file: {actual_sha} != {recorded_sha}"
    blind_data = json.loads(raw_bytes.decode("utf-8"))

    # 1. Unblind published twist_angle_deg and evaluate blind accuracy & consistency
    unblinded_eval = {}
    for key, rec in blind_data["panels"].items():
        ds, panel = rec["dataset"], rec["panel"]
        raw_exp = ch.load_experiment(ds, panel)
        pub_theta = raw_exp["panel_meta"].get("twist_angle_deg", raw_exp["meta"].get("twist_angle_deg"))
        fit = rec.get("full_fit") or rec.get("thermo_fit")
        d_theta = None if pub_theta is None else round(float(fit["theta"]) - float(pub_theta), 4)
        d_cont_theta = None if pub_theta is None else round(float(fit["cont_theta"]) - float(pub_theta), 4)
        in_grid = None if pub_theta is None else bool(1.00 - 1e-6 <= float(pub_theta) <= 1.10 + 1e-6)
        within_2sig = (
            None
            if pub_theta is None
            else bool(abs(float(fit["cont_theta"]) - float(pub_theta)) <= 2.0 * float(fit["theta_sigma"]))
        )
        unblinded_eval[key] = dict(
            published_twist_angle_deg=pub_theta,
            published_in_ipt_grid=in_grid,
            blind_theta=fit["theta"],
            blind_cont_theta=fit["cont_theta"],
            blind_theta_sigma=fit["theta_sigma"],
            blind_eps=fit["eps"],
            blind_cont_eps=fit["cont_eps"],
            blind_w0w1=fit["w0w1"],
            delta_theta_deg=d_theta,
            delta_cont_theta_deg=d_cont_theta,
            within_2sigma_if_in_grid=within_2sig,
            electron_minus_hole_shift=rec.get("electron_minus_hole_shift"),
        )
        print(f"[unblind] {key:26s}: pub={pub_theta} vs blind={fit['theta']} (cont {fit['cont_theta']} +- {fit['theta_sigma']}), eps={fit['eps']} (cont {fit['cont_eps']}), w0w1={fit['w0w1']}", flush=True)

    # Device-level consistency checks
    def _pair_diff(k1: str, k2: str, sub1: str = "full_fit", sub2: str = "full_fit") -> dict:
        f1 = blind_data["panels"][k1][sub1]
        f2 = blind_data["panels"][k2][sub2]
        return dict(
            pair=f"{k1}[{sub1}] vs {k2}[{sub2}]",
            theta_1=f1["cont_theta"], theta_2=f2["cont_theta"], d_theta=round(abs(f1["cont_theta"] - f2["cont_theta"]), 4),
            eps_1=f1["cont_eps"], eps_2=f2["cont_eps"], d_eps=round(abs(f1["cont_eps"] - f2["cont_eps"]), 3),
            w0w1_1=f1["w0w1"], w0w1_2=f2["w0w1"],
        )

    device_consistency = [
        _pair_diff("wong2020/fig1c_low_res", "wong2020/fig1c_high_res", "full_fit", "full_fit"),
        _pair_diff("wong2020/fig1c_low_res", "wong2020/fig1c_high_res", "hole_side_only_fit", "full_fit"),
        _pair_diff("wong2020/fig3a", "wong2020/fig3b", "full_fit", "full_fit"),
        _pair_diff("oh2021/fig1c", "oh2021/fig1d", "full_fit", "full_fit"),
        _pair_diff("oh2021/fig1c", "oh2021/fig1d", "hole_side_only_fit", "full_fit"),
        _pair_diff("xiao2026/fig4a", "xiao2026/fig4b", "full_fit", "full_fit"),
        _pair_diff("zhang2026/fig1b", "zhang2026/fig2c_mu", "full_fit", "thermo_fit"),
    ]

    # 2. Quantitative IPT vs CT-QMC Reference Feature Comparison & Inversion Bias Analysis
    data_root = Path(os.environ["CASCADE_HUNTERS_DATA"])
    p_104 = json.loads(str(np.load(data_root / "theory/ipt/th1.04_xi10_eps6.npz")["params_json"]))["thf"]
    p_106 = json.loads(str(np.load(data_root / "theory/ipt/th1.06_xi10_eps6.npz")["params_json"]))["thf"]

    # Extract baseline IPT features at bracketing theta=1.04 & 1.06, eps=6, w0/w1=0.8 (total A = Af + Ac)
    ipt_ref_features = {}
    for ref_name in ("th1.04_xi10_eps6", "th1.06_xi10_eps6", "th1.06_xi10_eps7", "th1.06_xi10_eps8"):
        ct_r = cache.by_name[ref_name]
        A_tot_r = (ct_r.Af_raw + ct_r.Ac_raw).T  # (N_w, N_nu)
        ipt_ref_features[ref_name] = extract_intrinsic_cascade_features(cache.w, ct_r.nu, A_tot_r)

    qmc_sets = _load_qmc_cascades()
    inv_qmc = PhysicsInverter(
        cache=cache, top_k_refine=12, r_cf_max=0.95,
        temp_scale=temp_scale, unc_scale=unc_scale, decision_rule="bayes_126",
    )

    qmc_results = {}
    for qname, qd in qmc_sets.items():
        wq, nuq, Aq = qd["w"], qd["nu"], qd["A"]
        # Intrinsic QMC cascade features on total A(w, nu)
        q_feats = extract_intrinsic_cascade_features(wq, nuq, Aq.T)

        # Wrap QMC total A(w, nu) as TheoryCascade (Af=A, Ac=0; note PhysicsInverter allows r_cf up to 0.95 on IPT!)
        q_cas = TheoryCascade(wq, nuq, Aq, np.zeros_like(Aq), dict(name=qname))

        # (A) Clean QMC inversion on Wong-low bias grid & constant-nu gate grid within QMC nu domain
        g_raw = Grid.like("wong2020-low")
        nu_valid = g_raw.gate / DV
        g_clean = g_raw.gate[(nu_valid >= nuq[0] + 0.02) & (nu_valid <= nuq[-1] - 0.02)]
        p_clean = {k: 0.0 for k in ("r_cf", "sigma_nu", "T_exp", "V_mod", "sigma_E", "dE0", "gamma_tip", "kappa", "c1", "c2", "c_nl", "col_jitter", "noise_white", "noise_floor", "noise_pink", "p_glitch", "current_noise")}
        p_clean.update(V_set=-75.0, I_set=-0.55, V_cnp=0.0, dV_per_nu=DV)
        pe_clean = make_pseudo(q_cas, p_clean, Grid(g_raw.bias, g_clean), max_nu_gap=0.25, clip_gate=True, noise=False)
        inv_clean_mode = PhysicsInverter(
            cache=cache, top_k_refine=12, r_cf_max=0.95,
            temp_scale=temp_scale, unc_scale=unc_scale, decision_rule="bayes_126",
            allow_clipping_inference=(len(g_clean) >= 70),
        )
        res_clean = inv_clean_mode.predict(
            pe_clean["didv"], pe_clean["gate"], pe_clean["bias"], pe_clean["current"],
            meta=dict(nominal_gate_calibration=dict(V_cnp=0.0, dV_per_nu=DV)),
        )
        clean_sum = _summarize_inversion(res_clean, pe_clean["bias"], pe_clean["gate"])
        clean_sum.pop("top3_posterior_indices", None)

        # (B) Ensemble of 12 STM-distorted QMC pseudo-experiments (3 seeds x 4 profiles at medium difficulty)
        pseudo_runs = []
        for s_idx, prof in enumerate(["noisy-tip", "warm-broad", "miscalibrated", "mixed"] * 3):
            rng = np.random.default_rng(2026_900 + 100 * len(qmc_results) + s_idx)
            p_sim = params_for(PROFILES[prof], LEVELS["medium"], rng, jitter=(0.8, 1.2))
            p_sim["current_noise"] = 0.005
            pe_q = make_pseudo(q_cas, p_sim, g_raw, rng, max_nu_gap=0.25, clip_gate=True, noise=True)
            rq = inv_clean_mode.predict(
                pe_q["didv"], pe_q["gate"], pe_q["bias"], pe_q["current"],
                meta=dict(nominal_gate_calibration=dict(V_cnp=0.0, dV_per_nu=DV)),
            )
            pseudo_runs.append(dict(
                profile=prof,
                theta=rq.theta, cont_theta=rq.cont_theta,
                eps=rq.eps, cont_eps=rq.cont_eps,
                w0w1=rq.w0w1,
                rel_chi2=round(rq.fitted_nuisances["rel_chi2"], 5),
                d_Vcnp_err=round(rq.fitted_nuisances["V_cnp"] - p_sim["V_cnp"], 4),
                d_a_rel_err=round((rq.fitted_nuisances["dV_per_nu"] - p_sim["dV_per_nu"]) / p_sim["dV_per_nu"], 4),
            ))

        mean_th = float(np.mean([r["cont_theta"] for r in pseudo_runs]))
        std_th = float(np.std([r["cont_theta"] for r in pseudo_runs]))
        mean_ep = float(np.mean([r["cont_eps"] for r in pseudo_runs]))
        std_ep = float(np.std([r["cont_eps"] for r in pseudo_runs]))
        w_vals = [r["w0w1"] for r in pseudo_runs]
        mode_w = max(set(w_vals), key=w_vals.count)

        qmc_results[qname] = dict(
            description=qd["true_model"],
            reference_params=dict(theta=qd["ref_theta"], eps=qd["ref_eps"], w0w1=qd["ref_w0w1"]),
            qmc_intrinsic_features=q_feats,
            clean_ipt_inversion=clean_sum,
            distorted_pseudo_ensemble_n12=dict(
                mean_inferred_theta=round(mean_th, 4),
                std_inferred_theta=round(std_th, 4),
                bias_delta_theta=round(mean_th - qd["ref_theta"], 4),
                mean_inferred_eps=round(mean_ep, 3),
                std_inferred_eps=round(std_ep, 3),
                bias_delta_eps=round(mean_ep - qd["ref_eps"], 3),
                modal_inferred_w0w1=mode_w,
                bias_delta_w0w1=round(mode_w - qd["ref_w0w1"], 3),
                mean_Vcnp_recovery_err_V=round(float(np.mean([abs(r["d_Vcnp_err"]) for r in pseudo_runs])), 4),
                mean_lever_arm_rel_err=round(float(np.mean([abs(r["d_a_rel_err"]) for r in pseudo_runs])), 4),
                runs=pseudo_runs,
            ),
        )
        print(
            f"[qmc_vs_ipt] {qname}: ref=(1.05, 6.0, 0.8) -> clean=({res_clean.cont_theta}, {res_clean.cont_eps}, {res_clean.w0w1}) "
            f"| distorted12=({mean_th:.4f}+-{std_th:.4f}, {mean_ep:.2f}+-{std_ep:.2f}, w={mode_w}) "
            f"| bias=({mean_th-1.05:+.4f} deg, {mean_ep-6.0:+.2f} eps)",
            flush=True,
        )

    full_report = dict(
        frozen_blind_sha256_verified=actual_sha,
        unblinded_real_device_comparison=unblinded_eval,
        device_consistency_tests=device_consistency,
        thf_105_reference_U1_check=dict(U1_at_104_eps6=p_104["U"], U1_at_106_eps6=p_106["U"], U1_interp_105=0.5 * (p_104["U"] + p_106["U"]), qmc_paper_U1=57.95),
        ipt_reference_cascade_features=ipt_ref_features,
        qmc_to_ipt_inversion_and_bias=qmc_results,
    )
    out_rep = ROOT / "work" / "physics" / "phase3_qmc_and_unblinded_report.json"
    out_rep.write_text(json.dumps(full_report, indent=2))
    print(f"[phase3] Wrote complete Phase 3 report to {out_rep}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["blind_real", "unblind_and_qmc", "both_sequential"], required=True)
    args = ap.parse_args()

    p2_path = ROOT / "work" / "physics" / "phase2_eval_report.json"
    if p2_path.exists():
        cal = json.loads(p2_path.read_text()).get("calibration", {})
        temp_scale = max(float(cal.get("temp_scale", 1.0)), 0.85)  # keep well-calibrated smooth posterior on real/QMC misspecification
        unc_scale = float(cal.get("unc_scale", 1.0))
    else:
        temp_scale, unc_scale = 1.0, 1.0

    cache = TheoryGridCache()
    if args.stage in ("blind_real", "both_sequential"):
        run_blind_real_stage(cache, temp_scale, unc_scale)
    if args.stage in ("unblind_and_qmc", "both_sequential"):
        run_unblind_and_qmc_stage(cache, temp_scale, unc_scale)


if __name__ == "__main__":
    main()
