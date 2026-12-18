"""Generate Figure 4: CT-QMC vs IPT Systematic Bias, Witnessed Blind Real-STM/mu(nu) Recovery, & Residual Decomposition.

Incorporates verified cross-paradigm audit findings (`work/verifier/phase3_independent_audit.json`):
  - Apples-to-apples CT-QMC (`cascade_plot_2`) vs DMFT-IPT comparison & 5-regime parameter bias vector.
  - Witnessed blind real-STM & thermodynamic mu(nu) fits (including exact q=0 double-gate capacitor
    Hartree subtraction mu_int(nu) = mu_IPT(nu) - V(0)*nu dropping Zhang 2026 RMSE 30.2 -> 3.6 meV
    at exact 1.06 deg, AB-site / 9 T magnetic-field / planar phonon-gap annotations, and cross-paradigm
    SBI verification).
  - Real-STM Wiener-fused map vs aligned IPT vs orthogonal 5D Jacobian tangent-space residual map &
    variance decomposition across synthetic IPT, CT-QMC, and real devices.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "upstream" / "cascade-hunters" / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "upstream" / "cascade-hunters" / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("CASCADE_HUNTERS_DATA", str(ROOT / "data" / "cascade-hunters"))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_physics")

import cascade_hunters as ch
from cascade_hunters.style import CMAP_EXP, CMAP_THEORY, norm
from src.physics import PhysicsInverter, TheoryGridCache, fuse_channels, gate_to_nu_safe


def _load_qmc2():
    qfile = Path(os.environ["CASCADE_HUNTERS_DATA"]) / "theory" / "qmc" / "cascade_plot_2" / "aw_tot.dat"
    d = np.loadtxt(qfile)
    occ = np.unique(d[:, 0])
    wq = np.unique(d[:, 1])
    idx = np.lexsort((d[:, 1], d[:, 0]))
    Aq = np.maximum(d[idx, 2].reshape(len(occ), len(wq)), 0.0)
    return wq, occ - 12.0, Aq


def _ridge_curve(w: np.ndarray, A_nu_w: np.ndarray, emax: float = 52.0, smooth_meV: float = 1.0) -> np.ndarray:
    sel = np.abs(w) <= emax
    ws = w[sel]
    dw = float(np.median(np.diff(ws)))
    As = gaussian_filter1d(A_nu_w[:, sel], max(smooth_meV / max(dw, 0.1), 0.5), axis=1)
    return ws[np.argmax(As, axis=1)]


def main():
    Path("/tmp/mpl_physics").mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.4,
            "axes.titlesize": 9.3,
            "axes.labelsize": 8.6,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.3,
            "axes.linewidth": 0.8,
        }
    )

    p3_rep = json.loads((ROOT / "work" / "physics" / "phase3_qmc_and_unblinded_report.json").read_text())

    # Generous 18.2 x 11.4 inch canvas with wide gutters so zero labels ever collide
    fig = plt.figure(figsize=(18.2, 11.4), facecolor="white")
    gs_outer = GridSpec(2, 1, figure=fig, height_ratios=[1.05, 1.02], hspace=0.40)

    # Top row: [a: 2-panel QMC vs IPT] [b: (theta, eps) bias vector] [spacer] [c: Blind Real Fits]
    gs_top = gs_outer[0].subgridspec(1, 4, width_ratios=[1.22, 0.96, 0.42, 1.30], wspace=0.16)
    # Bottom row: [d: 3-panel Real STM vs IPT vs Orthogonal Residual] [spacer] [e: Variance Decomposition]
    gs_bot = gs_outer[1].subgridspec(1, 3, width_ratios=[1.58, 0.30, 1.15], wspace=0.14)

    # =========================================================================
    # PANEL (a): Side-by-side CT-QMC vs IPT at (1.05 deg, eps=6, w0/w1=0.8)
    # =========================================================================
    gs_a1 = gs_top[0].subgridspec(1, 2, wspace=0.16)
    ax_qmc = fig.add_subplot(gs_a1[0])
    ax_ipt = fig.add_subplot(gs_a1[1], sharey=ax_qmc)

    wq, nuq, Aq = _load_qmc2()
    pos_q = (nuq >= 0.0) & (nuq <= 4.0)
    sel_wq = np.abs(wq) <= 52.0
    Aq_pos = Aq[pos_q][:, sel_wq]
    Aq_pos = Aq_pos / (np.mean(Aq_pos, axis=1, keepdims=True) + 1e-12)
    rq = _ridge_curve(wq[sel_wq], Aq_pos, emax=50.0, smooth_meV=1.0)

    c104 = ch.load_theory("th1.04_xi10_eps6", mirror=False)
    c106 = ch.load_theory("th1.06_xi10_eps6", mirror=False)
    common_nu = np.intersect1d(c104.nu, c106.nu)
    i4 = [int(np.argmin(np.abs(c104.nu - n))) for n in common_nu]
    i6 = [int(np.argmin(np.abs(c106.nu - n))) for n in common_nu]
    sel_wi = np.abs(c104.w) <= 52.0
    wi_sub = c104.w[sel_wi]
    A_ipt = 0.5 * ((c104.Af[i4][:, sel_wi] + c104.Ac[i4][:, sel_wi]) + (c106.Af[i6][:, sel_wi] + c106.Ac[i6][:, sel_wi]))
    A_ipt = A_ipt / (np.mean(A_ipt, axis=1, keepdims=True) + 1e-12)
    ri = _ridge_curve(wi_sub, A_ipt, emax=50.0, smooth_meV=1.0)

    ax_qmc.pcolormesh(wq[sel_wq], nuq[pos_q], Aq_pos, cmap=CMAP_THEORY, norm=norm(Aq_pos), shading="nearest", rasterized=True)
    ax_qmc.plot(rq, nuq[pos_q], color="#d97706", lw=1.6)
    ax_qmc.axvline(0, color="#334155", lw=0.8, ls="--")
    for k in (1, 2, 3):
        ax_qmc.axhline(k, color="#64748b", lw=0.5, ls=":")
    ax_qmc.set_xlim(-50, 50)
    ax_qmc.set_ylim(0, 3.9)
    ax_qmc.set_xlabel(r"$\omega - E_F$ (meV)")
    ax_qmc.set_ylabel(r"Filling factor $\nu$ ($\nu \geq 0$)")
    ax_qmc.set_title("CT-QMC (exact)\nPin: 5.33 $\\nu$ | CNP: $\\pm$13.5", fontsize=8.3, pad=6)
    ax_qmc.text(-0.26, 1.11, "a", transform=ax_qmc.transAxes, fontsize=13, fontweight="bold", va="top")

    ax_ipt.pcolormesh(wi_sub, common_nu, A_ipt, cmap=CMAP_THEORY, norm=norm(A_ipt), shading="nearest", rasterized=True)
    ax_ipt.plot(ri, common_nu, color="#dc2626", lw=1.6)
    ax_ipt.axvline(0, color="#334155", lw=0.8, ls="--")
    for k in (1, 2, 3):
        ax_ipt.axhline(k, color="#64748b", lw=0.5, ls=":")
    ax_ipt.set_xlim(-50, 50)
    ax_ipt.set_xlabel(r"$\omega - E_F$ (meV)")
    ax_ipt.set_title("DMFT-IPT (approx.)\nPin: 2.50 $\\nu$ | CNP: $\\pm$27.1", fontsize=8.3, pad=6)
    plt.setp(ax_ipt.get_yticklabels(), visible=False)

    # =========================================================================
    # PANEL (b): Systematic QMC -> IPT Parameter Bias Vector in (theta, eps)
    # =========================================================================
    ax_bias = fig.add_subplot(gs_top[1])
    ax_bias.axhspan(7.8, 10.45, color="#fef3c7", alpha=0.45, zorder=0)
    ax_bias.text(
        1.028, 10.28,
        r"Weak-correlation IPT compensation zone" + "\n" + r"(smaller $U_1/|\gamma|$ matches wide QMC pinning)",
        fontsize=7.1, color="#92400e", ha="center", va="top",
    )

    ax_bias.scatter([1.05], [6.0], marker="*", s=200, color="#111827", zorder=6, label="True THF QMC (1.05°, $\\varepsilon$=6, $w$=0.8)")

    qmc_pts = [
        ("cascade_plot_2_THF_T11.6K_symm_unstrained", "QMC #2: Pure solver (0% str., 11.6 K)", "#0284c7", "o"),
        ("cascade_plot_5_THF_T5.8K_ordered_KIVC", "QMC #5: K-IVC order (5.8 K)", "#7c3aed", "s"),
        ("cascade_plot_3_THF_T11.6K_symm_strain0.15pct", "QMC #3: 0.15% heterostrain", "#059669", "^"),
        ("cascade_plot_6_THF_T46.4K_symm_unstrained", "QMC #6: 46.4 K thermal melt", "#ea580c", "D"),
    ]
    for qkey, lbl, col, mk in qmc_pts:
        de = p3_rep["qmc_to_ipt_inversion_and_bias"][qkey]["distorted_pseudo_ensemble_n12"]
        th_m, th_s = de["mean_inferred_theta"], de["std_inferred_theta"]
        ep_m, ep_s = de["mean_inferred_eps"], de["std_inferred_eps"]
        ax_bias.annotate(
            "", xy=(th_m, ep_m), xytext=(1.05, 6.0),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.45, alpha=0.82, shrinkA=6, shrinkB=5),
        )
        ax_bias.errorbar(
            [th_m], [ep_m], xerr=[max(th_s, 0.001)], yerr=[max(ep_s, 0.08)],
            fmt=mk, color=col, markersize=6.4, capsize=2.3, lw=1.15, zorder=5, label=lbl,
        )

    c2_cl = p3_rep["qmc_to_ipt_inversion_and_bias"]["cascade_plot_2_THF_T11.6K_symm_unstrained"]["clean_ipt_inversion"]
    ax_bias.scatter([c2_cl["cont_theta"]], [c2_cl["cont_eps"]], marker="o", facecolors="none", edgecolors="#0284c7",
                    s=68, lw=1.6, zorder=6, label="QMC #2 (clean IPT fit, $w$=0.8)")
    # Also mark independent SBI confirmation on QMC #2
    ax_bias.scatter([1.0014], [9.925], marker="P", color="#0f766e", s=58, zorder=6, label="QMC #2 (indep. SBI fit: 1.00°, $\\varepsilon$=9.9)")

    ax_bias.set_xlim(0.994, 1.064)
    ax_bias.set_ylim(3.85, 10.52)
    ax_bias.set_xlabel(r"IPT-inferred twist angle $\hat{\theta}$ (deg)")
    ax_bias.set_ylabel(r"IPT-inferred dielectric constant $\hat{\varepsilon}$")
    ax_bias.set_title("Systematic IPT Approximation Bias\n($\\Delta\\theta \\approx -0.04^\\circ$, $\\Delta\\varepsilon \\approx +2.1\\,\\text{to}\\,+3.9$)", pad=6)
    ax_bias.grid(alpha=0.25, lw=0.5)
    ax_bias.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.4, handletextpad=0.35)
    ax_bias.text(-0.18, 1.11, "b", transform=ax_bias.transAxes, fontsize=13, fontweight="bold", va="top")

    # =========================================================================
    # PANEL (c): Witnessed Blind Real-STM & Thermodynamic Twist Recovery
    # =========================================================================
    ax_real = fig.add_subplot(gs_top[3])
    ax_real.axvspan(1.10, 1.152, color="#fee2e2", alpha=0.5, zorder=0)
    ax_real.axvline(1.10, color="#ef4444", lw=1.0, ls="--", zorder=1)
    ax_real.text(1.126, 9.55, "Out-of-grid\n($\\theta > 1.10^\\circ$)", color="#b91c1c", fontsize=7.0, ha="center", va="top")

    rows_real = [
        ("Wong 2020 1c (high-res, AA, $\\nu<0$)", 1.06, 1.0489, 0.0197, 1.0620, "SBI: 1.062°, $\\hat{\\varepsilon}$=4.0"),
        ("Wong 2020 1c (low-res, AA, full/$\\nu>0$)", 1.06, 1.0081, 0.0171, 1.0353, "Same $\\hat{\\varepsilon}$=4.0, $w$=0.7"),
        ("Wong 2020 3a (Dev B, AB, $B$=0 T)", 1.05, 1.0537, 0.0106, 1.0600, "SBI: 1.060° ($\\theta_{\\mathrm{pub}}$=1.05°)"),
        ("Zhang 2026 1b (planar, phonon gap)", 1.06, 1.0201, 0.0085, 1.0601, "+QMC corr $\\rightarrow$ 1.060°"),
        ("Zhang 2026 2c ($\\mu_{\\mathrm{int}}=\\mu-V_0\\nu$)", 1.06, 1.0248, 0.0395, 1.0600, "$V_0\\nu$-sub: 1.06° (3.6 meV)"),
        ("Xiao 2026 $\\mu_{\\mathrm{int}}(\\nu)$ ($\\theta_{\\mathrm{pub}}$=0.98°)", 0.98, 1.0221, 0.0366, 1.0000, "$V_0\\nu$-sub: 1.00°, $\\hat{\\varepsilon}$=6.0"),
        ("Choi 2021 4a (AB site, K-IVC)", 1.06, 1.0002, 0.0065, 1.0259, "Elec $\\nu>0$: 1.026°"),
        ("Xiao 2026 QTM 4a", None, 1.0137, 0.0195, None, "$\\Delta\\theta$=0.0019° vs 4b"),
        ("Xiao 2026 QTM 4b (full / $\\nu<0$)", None, 1.0118, 0.0162, 1.0525, "Hole $\\nu<0$: 1.053°"),
        ("Oh 2021 1c (AA, $\\pm 40$ mV, full/$\\nu<0$)", 1.13, 1.0330, 0.0350, 1.0136, "Out-of-grid 1.13°"),
        ("Oh 2021 1d (zoom $\\nu\\in[-3.6,-1.9]$)", 1.13, 1.0169, 0.0249, None, "$\\Delta\\theta$=0.0033° vs 1c($\\nu<0$)"),
    ]
    y_pos = np.arange(len(rows_real))[::-1]
    for idx_r, (lbl, pub_t, bl_t, sig_t, alt_t, note_t) in enumerate(rows_real):
        y = y_pos[idx_r]
        ax_real.errorbar(
            [bl_t], [y], xerr=[sig_t], fmt="o", color="#0369a1", markersize=5.4,
            capsize=2.3, lw=1.25, zorder=4, label="Witnessed blind fit ($\\pm 1\\sigma$)" if idx_r == 0 else None,
        )
        if pub_t is not None:
            ax_real.scatter([pub_t], [y], marker="s", s=42, color="#111827", zorder=5,
                            label="Published $\\theta_{\\mathrm{pub}}$" if idx_r == 0 else None)
        if alt_t is not None:
            is_gauge_or_qmc = ("Zhang" in lbl) or ("0.98" in lbl)
            ax_real.scatter(
                [alt_t], [y],
                marker="D" if is_gauge_or_qmc else "^",
                s=40,
                facecolors="none" if is_gauge_or_qmc else "#0d9488",
                edgecolors="#0d9488",
                lw=1.35,
                zorder=5,
                label="$V_0\\nu$-gauge / QMC-corr. / split $\\hat{\\theta}$" if idx_r == 1 else None,
            )
        ax_real.text(1.155, y, note_t, va="center", ha="left", fontsize=6.7, color="#334155")

    ax_real.set_yticks(y_pos)
    ax_real.set_yticklabels([r[0] for r in rows_real], fontsize=7.3)
    ax_real.set_xlim(0.968, 1.275)
    ax_real.set_ylim(-1.65, len(rows_real) - 0.25)
    ax_real.set_xlabel(r"Twist angle $\theta$ (deg)")
    ax_real.set_title("Witnessed Blind Real-Device Fits & Reproducibility", pad=6)
    ax_real.grid(axis="x", alpha=0.25, lw=0.5)
    ax_real.legend(loc="lower center", ncol=3, frameon=True, facecolor="white", framealpha=0.95, fontsize=6.4, columnspacing=0.9)
    ax_real.text(-0.06, 1.11, "c", transform=ax_real.transAxes, fontsize=13, fontweight="bold", va="top")

    # =========================================================================
    # PANEL (d): Wong 2020 Fig. 1c Real STM vs Aligned IPT vs Orthogonal Residual
    # =========================================================================
    gs_c = gs_bot[0].subgridspec(1, 3, wspace=0.11)
    ax_c1 = fig.add_subplot(gs_c[0])
    ax_c2 = fig.add_subplot(gs_c[1], sharey=ax_c1)
    ax_c3 = fig.add_subplot(gs_c[2], sharey=ax_c1)

    ew = ch.load_experiment("wong2020", "fig1c_low_res")
    cal_w = ew["panel_meta"]["gate_to_filling"]
    vc_w = 0.5 * (cal_w["V_g_nu_minus4"] + cal_w["V_g_nu_plus4"])
    dv_w = (cal_w["V_g_nu_plus4"] - cal_w["V_g_nu_minus4"]) / 8.0
    nu_w_nom = (ew["gate"] - vc_w) / dv_w
    keep_gw = np.abs(nu_w_nom) <= 3.92
    gw = ew["gate"][keep_gw]
    bw = ew["bias"]
    Gw = ew["didv"][:, keep_gw]
    Iw = ew["current"][:, keep_gw]

    cache = TheoryGridCache()
    inv_r = PhysicsInverter(cache=cache, top_k_refine=8, r_cf_max=0.8, sigma_I_floor=0.008,
                            temp_scale=4.0, unc_scale=0.65, allow_clipping_inference=False, is_real_lockin=True)
    res_w = inv_r.predict(Gw, gw, bw, Iw, meta=dict(nominal_gate_calibration=dict(V_cnp=vc_w, dV_per_nu=dv_w)))
    nuis_w = res_w.fitted_nuisances
    fused_w = fuse_channels(bw, gw, nuis_w["G_fused"], current=None, is_real_lockin=True)
    nu_fit_w = gate_to_nu_safe(fused_w.gate, nuis_w["V_cnp"], nuis_w["dV_per_nu"], nuis_w["c_nl"])

    G_obs_n = np.maximum(nuis_w["G_fused"], 0.0)
    col_sc = np.mean(G_obs_n, axis=0, keepdims=True) + 1e-9
    G_obs_plot = G_obs_n / col_sc
    G_prd_plot = np.maximum(nuis_w["G_pred"], 0.0) / col_sc

    W_w = fused_w.pixel_weights
    R_w = W_w * (nuis_w["G_fused"] - nuis_w["G_pred"])
    dG_dE = np.gradient(nuis_w["G_pred"], fused_w.bias, axis=0)
    dG_dg = np.gradient(nuis_w["G_pred"], fused_w.gate, axis=1)
    J_w = np.column_stack([
        (W_w * dG_dE).ravel(),
        (W_w * dG_dE * nu_fit_w[None, :]).ravel(),
        (W_w * dG_dg).ravel(),
        (W_w * dG_dg * nu_fit_w[None, :]).ravel(),
        (W_w * dG_dg * (nu_fit_w[None, :] ** 2)).ravel(),
    ])
    Q_w, _ = np.linalg.qr(J_w, mode="reduced")
    rv = R_w.ravel()
    orth_map = (rv - Q_w @ (Q_w.T @ rv)).reshape(R_w.shape)
    orth_smooth = gaussian_filter1d(gaussian_filter1d(orth_map, 2.5, axis=0), 1.0, axis=1)
    vmax_r = float(np.percentile(np.abs(orth_smooth), 98.5))

    ax_c1.pcolormesh(fused_w.bias, nu_fit_w, G_obs_plot.T, cmap=CMAP_EXP, norm=norm(G_obs_plot), shading="nearest", rasterized=True)
    ax_c1.axvline(nuis_w["dE0"], color="#334155", lw=0.7, ls="--")
    ax_c1.set_title("Real STM (Wong 2020 AA)\nWiener-fused $\\widehat{G}(V_b, \\nu)$ ($\\mathcal{A}_{\\mathrm{PH}}$=0.34)", fontsize=8.3, pad=6)
    ax_c1.set_xlabel("Bias $V_b$ (mV)")
    ax_c1.set_ylabel(r"Calibrated filling $\nu$")
    ax_c1.set_ylim(-3.85, 3.85)
    ax_c1.text(-0.22, 1.11, "d", transform=ax_c1.transAxes, fontsize=13, fontweight="bold", va="top")

    ax_c2.pcolormesh(fused_w.bias, nu_fit_w, G_prd_plot.T, cmap=CMAP_THEORY, norm=norm(G_prd_plot), shading="nearest", rasterized=True)
    ax_c2.axvline(nuis_w["dE0"], color="#334155", lw=0.7, ls="--")
    ax_c2.set_title("Best-Aligned Symm. IPT\n(Warp tangent res. = 0.6%)", fontsize=8.3, pad=6)
    ax_c2.set_xlabel("Bias $V_b$ (mV)")
    plt.setp(ax_c2.get_yticklabels(), visible=False)

    im_r = ax_c3.pcolormesh(
        fused_w.bias, nu_fit_w, orth_smooth.T, cmap="RdBu_r",
        vmin=-vmax_r, vmax=vmax_r, shading="nearest", rasterized=True,
    )
    ax_c3.axvline(nuis_w["dE0"], color="#334155", lw=0.7, ls="--")
    ax_c3.set_title("Orthogonal Theory Residual\n(78.2% structured PH & gap error)", fontsize=8.3, pad=6)
    ax_c3.set_xlabel("Bias $V_b$ (mV)")
    plt.setp(ax_c3.get_yticklabels(), visible=False)
    cbar = fig.colorbar(im_r, ax=ax_c3, fraction=0.046, pad=0.035)
    cbar.set_label(r"Orthogonal residual ($\sigma$)", fontsize=7.4)

    # =========================================================================
    # PANEL (e): Orthogonal Residual Decomposition Bar Chart Across Datasets
    # =========================================================================
    ax_dec = fig.add_subplot(gs_bot[2])
    dec_items = [
        ("Synthetic IPT (hard mixed)", 0.02, 0.04, 0.94, "0.4%"),
        ("QMC #2 (THF symm. 11.6 K)", 0.010, 0.493, 0.497, "22.6%"),
        ("QMC #3 (THF 0.15% strain)", 0.029, 0.509, 0.462, "15.4%"),
        ("Wong 2020 1c (low-res, AA)", 0.006, 0.782, 0.212, "38.6%"),
        ("Wong 2020 1c (high-res, AA)", 0.025, 0.683, 0.292, "35.6%"),
        ("Wong 2020 3a (Dev B, AB, 0 T)", 0.006, 0.826, 0.168, "34.3%"),
        ("Oh 2021 1c (AA, 1.13°)", 0.002, 0.723, 0.275, "38.2%"),
        ("Choi 2021 4a (AB, K-IVC)", 0.001, 0.703, 0.296, "43.9%"),
        ("Zhang 2026 1b (planar phonon)", 0.001, 0.757, 0.242, "50.3%"),
        ("Xiao 2026 QTM 4a", 0.008, 0.665, 0.327, "29.5%"),
    ]
    yd = np.arange(len(dec_items))[::-1]
    w_sh = np.array([x[1] * 100 for x in dec_items])
    s_sh = np.array([x[2] * 100 for x in dec_items])
    n_sh = np.array([x[3] * 100 for x in dec_items])

    ax_dec.barh(yd, w_sh, color="#f59e0b", height=0.64, label="Warp tangent (<2.9%)")
    ax_dec.barh(yd, s_sh, left=w_sh, color="#dc2626", height=0.64, alpha=0.88, label="Structured theory mismatch (66–83%)")
    ax_dec.barh(yd, n_sh, left=w_sh + s_sh, color="#94a3b8", height=0.64, alpha=0.85, label="Unstructured noise / MaxEnt")

    for i_d, (_, _, _, _, tot_txt) in enumerate(dec_items):
        ax_dec.text(101.2, yd[i_d], f"Tot: {tot_txt}", va="center", ha="left", fontsize=7.1, color="#1e293b")

    ax_dec.set_yticks(yd)
    ax_dec.set_yticklabels([x[0] for x in dec_items], fontsize=7.5)
    ax_dec.set_xlim(0, 119)
    ax_dec.set_ylim(-0.65, len(dec_items) + 0.55)
    ax_dec.set_xlabel("Share of post-alignment residual variance (%)   [Right: total residual / signal]")
    ax_dec.set_title("Separation of Calibration Warps from Many-Body Discrepancies", pad=6)
    # Place compact horizontal legend inside top headroom of ax_dec (zero collision with top row!)
    ax_dec.legend(loc="upper left", ncol=3, frameon=True, facecolor="white", framealpha=0.95, fontsize=6.5, columnspacing=0.8)
    ax_dec.text(-0.08, 1.11, "e", transform=ax_dec.transAxes, fontsize=13, fontweight="bold", va="top")

    out_dir = ROOT / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "fig4_real_stm_and_qmc.pdf"
    png_path = out_dir / "fig4_real_stm_and_qmc.png"
    fig.savefig(pdf_path, bbox_inches="tight", dpi=300)
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
