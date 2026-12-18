"""Build strictly 2-page publication-quality Project Summary PDF (`docs/project_summary.pdf`).

Owned exclusively by @alternative.
Verifies exact page count == 2 via `pypdf.PdfReader`.

Usage:
    .venv/bin/python scripts/build_project_summary.py
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# Register DejaVuSans & DejaVuSansMono from matplotlib's bundled TTFs for full Unicode math support
_TTF_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DV", str(_TTF_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DV-Bold", str(_TTF_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DV-Italic", str(_TTF_DIR / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DV-BoldItalic", str(_TTF_DIR / "DejaVuSans-BoldOblique.ttf")))
pdfmetrics.registerFont(TTFont("DVMono", str(_TTF_DIR / "DejaVuSansMono.ttf")))
registerFontFamily("DV", normal="DV", bold="DV-Bold", italic="DV-Italic", boldItalic="DV-BoldItalic")

NAVY = colors.HexColor("#102A43")
STEEL = colors.HexColor("#1F4E79")
ACCENT = colors.HexColor("#C84B31")
TEAL = colors.HexColor("#0E6E58")
SLATE = colors.HexColor("#486581")
BG_BOX = colors.HexColor("#F4F7FA")
BG_WARN = colors.HexColor("#FFF7F2")
BORDER = colors.HexColor("#BCCCDC")
DARK = colors.HexColor("#1E242B")


def _footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.6)
    canvas.line(0.55 * inch, 0.44 * inch, letter[0] - 0.55 * inch, 0.44 * inch)
    canvas.setFont("DV", 7.2)
    canvas.setFillColor(SLATE)
    canvas.drawString(
        0.55 * inch, 0.28 * inch,
        "ML for Microscopy Hackathon 3 — Challenge 2.3 (Cascade Hunters) | Ayush Kumar Pandey (IIT Roorkee)",
    )
    canvas.drawRightString(letter[0] - 0.55 * inch, 0.28 * inch, f"Page {doc.page} of 2")
    canvas.restoreState()


def build_pdf(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=0.52 * inch,
        rightMargin=0.52 * inch,
        topMargin=0.44 * inch,
        bottomMargin=0.52 * inch,
        title="Cascade Hunters: Two-Page Project Summary",
        author="Ayush Kumar Pandey, Department of Physics, Indian Institute of Technology Roorkee, India",
    )

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle(
        "Title", parent=styles["Normal"], fontName="DV-Bold", fontSize=10.8,
        leading=13.2, textColor=colors.white, alignment=TA_LEFT, spaceAfter=2,
    )
    s_auth = ParagraphStyle(
        "Auth", parent=styles["Normal"], fontName="DV", fontSize=7.5,
        leading=9.4, textColor=colors.HexColor("#DCE7F2"), alignment=TA_LEFT,
    )
    s_h1 = ParagraphStyle(
        "H1", parent=styles["Normal"], fontName="DV-Bold", fontSize=8.6,
        leading=10.5, textColor=NAVY, spaceBefore=4.4, spaceAfter=2.0,
    )
    s_body = ParagraphStyle(
        "Body", parent=styles["Normal"], fontName="DV", fontSize=7.25,
        leading=9.65, textColor=DARK, alignment=TA_JUSTIFY, spaceAfter=2.4,
    )
    s_bul = ParagraphStyle(
        "Bul", parent=s_body, leftIndent=9, firstLineIndent=-6.5, spaceAfter=2.0,
    )
    s_eq = ParagraphStyle(
        "Eq", parent=styles["Normal"], fontName="DV-Bold", fontSize=7.2,
        leading=9.2, textColor=NAVY, alignment=TA_CENTER,
    )
    s_cap = ParagraphStyle(
        "Cap", parent=styles["Normal"], fontName="DV-Italic", fontSize=6.7,
        leading=8.4, textColor=SLATE, alignment=TA_JUSTIFY, spaceBefore=1.8, spaceAfter=1.2,
    )
    s_th = ParagraphStyle(
        "TH", parent=styles["Normal"], fontName="DV-Bold", fontSize=6.75,
        leading=8.4, textColor=colors.white, alignment=TA_CENTER,
    )
    s_td = ParagraphStyle(
        "TD", parent=styles["Normal"], fontName="DV", fontSize=6.65,
        leading=8.35, textColor=DARK, alignment=TA_CENTER,
    )
    s_td_l = ParagraphStyle("TDL", parent=s_td, alignment=TA_LEFT)

    W = letter[0] - 1.04 * inch  # 7.46 inches
    story = []

    # ---- Header Banner ----
    hdr_tbl = Table(
        [[
            Paragraph(
                "Cascade Hunters: Symmetry-Guided Inversion, Amortized Simulation-Based Inference, "
                "and Many-Body Theory Bias in Magic-Angle Graphene STM Spectra",
                s_title,
            )
        ], [
            Paragraph(
                "<b>Ayush Kumar Pandey</b> — Department of Physics, Indian Institute of Technology Roorkee, India"
                "&nbsp;&nbsp;|&nbsp;&nbsp;ML for Microscopy Hackathon 3, Challenge 2.3",
                s_auth,
            )
        ]],
        colWidths=[W],
    )
    hdr_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, 0), 7),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
        ("TOPPADDING", (0, 1), (-1, 1), 1),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 6),
    ]))
    story.append(hdr_tbl)
    story.append(Spacer(1, 4.5))

    # ---- Section 1 ----
    story.append(Paragraph("1. Problem Formulation and Forensic Diagnosis of Baseline Failure", s_h1))
    story.append(Paragraph(
        "Near the magic twist angle (θ ≈ 1.0°–1.1°), twisted bilayer graphene (TBG) exhibits flat-band electronic cascades "
        "in scanning tunnelling spectroscopy (<i>dI/dV</i> and <i>I</i> vs. bias <i>V</i><sub>b</sub> and gate <i>V</i><sub>g</sub>): "
        "a heavy-<i>f</i> resonance pins near <i>E</i><sub>F</sub> and resets near integer fillings ν ∈ [−4, 4]. Within the supplied "
        "86-cascade DMFT(IPT) library (θ ∈ [1.00°, 1.10°] step 0.02°, ε ∈ {4..10}, <i>w</i><sub>0</sub>/<i>w</i><sub>1</sub> ∈ {0.7, 0.8, 0.9}, "
        "with even-only ε ∈ {4, 6, 8, 10} on 44/86 cascades for <i>w</i><sub>0</sub>/<i>w</i><sub>1</sub> ∈ {0.7, 0.9} and "
        "non-converged cutoffs ν<sub>max</sub> ∈ {3.7..4.0}) and <font face='DVMono'>_pseudoexp.py</font> distortion simulator, inference is "
        "confounded by nonlinear gate calibration <i>V</i><sub>g</sub>(ν) = <i>V</i><sub>CNP</sub> + <i>a</i>ν + <i>b</i>ν<sup>2</sup>, "
        "bias offset Δ<i>E</i><sub>0</sub>, tip-induced gating −γ<sub>tip</sub>ν, energy/filling broadening, <i>c</i>-electron weight "
        "<i>r</i><sub>cf</sub>, transmission τ(<i>V</i><sub>b</sub>), column gains <i>C</i><sub>j</sub>, and window clipping.",
        s_body,
    ))
    story.append(Paragraph(
        "The official nominal-calibration baseline (ν = <i>V</i><sub>g</sub> / 9.5 V, |<i>V</i><sub>b</sub>| ≤ 60 mV) scores "
        "<b>0.833</b> weighted near-hit on <font face='DVMono'>dev</font> (<i>n</i>=60; 43/60 exact, 51/60 near), <b>0.849</b> on "
        "independent synthetic <font face='DVMono'>val_indep</font> (<i>n</i>=288), and <b>0.507</b> on out-of-distribution "
        "<font face='DVMono'>val_ood</font> (<i>n</i>=144). Forensic reconstruction of all <b>9/9</b> <font face='DVMono'>dev</font> "
        "near-hit misses (<font face='DVMono'>miscalibrated</font>: 6/17; <font face='DVMono'>mixed</font>: 3/13; 0 misses on "
        "<font face='DVMono'>noisy-tip</font> 18/18 and <font face='DVMono'>warm-broad</font> 12/12) shows that every failure stems "
        "from unmodeled axis warps pushing the true cascade as low as rank <b>18/86</b> (<i>r</i> = 0.51–0.75 → 0.94–0.99 "
        "upon alignment) while discarding 6–10% of log-spectral contrast above |<i>V</i><sub>b</sub>| = 60 mV.",
        s_body,
    ))

    # ---- Section 2 ----
    story.append(Paragraph("2. Exact Forward Symmetries, Dual Independent Paradigms, and 126-Lattice Bayes Decision Rule", s_h1))
    eq_box = Table(
        [[Paragraph(
            "PH-Centrosymmetry &amp; Tip-Gating Commutation:&nbsp;&nbsp;"
            "<i>L</i><sub>tip</sub>(Δ<i>E</i><sub>0</sub> + <i>E</i>, ν) ≡ <i>L</i><sub>tip</sub>(Δ<i>E</i><sub>0</sub> − <i>E</i>, −ν) "
            "&nbsp;∀ γ<sub>tip</sub>, broadening, <i>r</i><sub>cf</sub>, all 86 IPT cascades",
            s_eq,
        )]],
        colWidths=[W],
    )
    eq_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BG_BOX),
        ("BOX", (0, 0), (-1, -1), 0.75, STEEL),
        ("TOPPADDING", (0, 0), (-1, -1), 4.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.0),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(eq_box)
    story.append(Spacer(1, 3.0))

    story.append(Paragraph(
        "• <b>Model-Free Equivariant Self-Calibration:</b> Because −γ<sub>tip</sub>ν is odd in ν, exact centrosymmetry commutes with tip gating. "
        "Setting <i>z</i> = <i>a</i>ν and β = <i>b</i>/<i>a</i><sup>2</sup>, the PH reflection <i>V</i><sub>g</sub>*(<i>z</i>) = <i>V</i><sub>CNP</sub> − <i>z</i> + β<i>z</i><sup>2</sup> "
        "is independent of lever arm <i>a</i>, while the antisymmetric gate-average of ln <i>G</i> isolates odd transmission slope α<sub>1</sub> in closed form. "
        "Legendre-orthogonal alignment recovers (<i>V</i><sub>CNP</sub>, β, Δ<i>E</i><sub>0</sub>, α<sub>1</sub>) template-free "
        "(Hard 2× medians: |Δ<i>V</i><sub>CNP</sub>|=0.028 V, |Δ<i>c</i><sub>nl</sub>|=0.0051 V/ν<sup>2</sup>, |Δ(Δ<i>E</i><sub>0</sub>)|=0.040 mV, <i>r</i><sub>PH</sub>=0.993; "
        "<font face='DVMono'>val_ood</font> min <i>r</i><sub>PH</sub>=0.963). A central Radon transform on squared-prominence conductance "
        "is strictly shear-equivariant, cancelling γ<sub>tip</sub> to 0.099 meV/ν median residual.",
        s_bul,
    ))
    story.append(Paragraph(
        "• <b>Paradigm A — Physics-Constrained Profile-Likelihood (<font face='DVMono'>src/physics/</font>, <font face='DVMono'>src/inference/</font>):</b> "
        "Joint (<i>I</i>, <i>dI/dV</i>) Wiener fusion (enforcing σ<sub>I</sub> ≥ 2.5 pA floor and <font face='DVMono'>current=None</font> fallback, "
        "never exploiting <font face='DVMono'>_pseudo_set</font>'s <font face='DVMono'>current_noise=0</font>) suppresses 1/<i>f</i> drift while preserving sharp peaks, "
        "paired with per-theory ν<sub>max</sub> clipping, analytical (<i>C</i><sub>j</sub>, <i>r</i><sub>cf</sub>, τ) projection, and 5D warp refinement (~725 ms/spec, 4T), "
        "cross-checked by an independent pure-<i>dI/dV</i> Voronoi-LP profile-likelihood solver (~900 ms/spec, 4T).",
        s_bul,
    ))
    story.append(Paragraph(
        "• <b>Paradigm B — Zero-Template Invariant &amp; Amortized SBI (<font face='DVMono'>src/alternative/</font>, ~50 ms/spec 1T, &gt;50× less CPU):</b> "
        "Trained on 15,480 fresh domain-randomized simulations (<font face='DVMono'>seed 2026710000+</font>, disjoint from verifier "
        "<font face='DVMono'>SeedSequence(910001..910003)</font>, with 2–15 pA current noise, partial windows, and <font face='DVMono'>current=None</font>) and calibrated "
        "on 2,752 independent simulations: (i) pixel-free strictly (<i>a</i>, <i>b</i>, γ<sub>tip</sub>, Δ<i>E</i><sub>0</sub>)-invariant Mellin + reset-ratio + CNP classifier "
        "(<font face='DVMono'>strict_inv_rff</font>); (ii) Fisher-whitened low-rank Student-<i>t</i> subspaces; and (iii) Pre-Norm Residual MLPs across span, nominal, and interior-core frames.",
        s_bul,
    ))
    story.append(Paragraph(
        "• <b>Direction C — 126-Lattice Bayes Decision Rule:</b> Because 44/86 cascades (<i>w</i><sub>0</sub>/<i>w</i><sub>1</sub> ∈ {0.7, 0.9}) populate only even ε ∈ {4, 6, 8, 10}, "
        "odd ε<sub>q</sub> ∈ {5, 7, 9} on the 126-node Cartesian lattice act as valid near-hit bridges covering both ε ± 1. Maximizing expected near-hit utility "
        "retains 100% exact hits when resolved while outperforming MAP by <b>+3.5% to +7.0%</b> across the σ<sub>eff</sub> = 6–9 meV broadening cliff (S2–S4).",
        s_bul,
    ))

    # ---- Embedded Figure 1 cleanly at bottom of Page 1 ----
    fig1_path = REPO_ROOT / "figures/fig1_calibration_repair.png"
    story.append(Spacer(1, 2))
    img1 = Image(str(fig1_path), width=W, height=W * (5.25 / 16.4) * 0.94)
    story.append(img1)
    story.append(Paragraph(
        "<b>Figure 1 | Nominal calibration failure and joint repair.</b> (a) Hard mixed dev spectrum (<font face='DVMono'>pe_0896</font>) on the nominal frame "
        "(<i>V</i><sub>g</sub>/9.5 V), showing sheared Kondo ridge (cyan) and warped integer fillings (gold); nominal baseline picks the wrong <i>w</i><sub>0</sub>/<i>w</i><sub>1</sub> and θ "
        "(true rank 4/86, <i>r</i>=0.513). (b) Model-free PH + Radon canonicalized map matching exact IPT truth (<i>r</i>=0.977, <i>P</i>=1.000). "
        "(c) All 9/9 baseline dev misses (ranks 2–18) rescued to Rank 1 exact across all three solvers with 0/51 regressions.",
        s_cap,
    ))

    # ==================== PAGE 2 ====================
    story.append(PageBreak())

    story.append(Paragraph("3. Audited Leak-Free Benchmarks, Method Agreement, and Scope", s_h1))
    t_bench_data = [
        [
            Paragraph("Method (Paradigm, Wall Time)", s_th),
            Paragraph("dev (n=60)<br/>w-near / exact", s_th),
            Paragraph("val_indep (n=288)<br/>w-near / exact", s_th),
            Paragraph("calib_indep (n=192)<br/>w-near / exact", s_th),
            Paragraph("val_ood (n=144)<br/>w-near / exact", s_th),
            Paragraph("current=None<br/>exact check", s_th),
        ],
        [Paragraph("Official Baseline (nominal corr., 7.3 ms 1T)", s_td_l),
         Paragraph("0.833 / 0.717", s_td), Paragraph("0.849 / 0.729", s_td),
         Paragraph("0.828 / 0.719", s_td), Paragraph("0.507 / 0.306", s_td), Paragraph("—", s_td)],
        [Paragraph("Physics Wiener Prof.-Lik. (src/physics/, 725 ms 4T)", s_td_l),
         Paragraph("<b>1.000 / 1.000</b>", s_td), Paragraph("<b>1.000 / 1.000</b>", s_td),
         Paragraph("0.992 / 0.995", s_td), Paragraph("<b>1.000</b> / 0.986", s_td), Paragraph("60/60 (dev)", s_td)],
        [Paragraph("Pure-dI/dV Prof.-Lik. (src/inference/, 900 ms 4T)", s_td_l),
         Paragraph("<b>1.000 / 1.000</b>", s_td), Paragraph("<b>1.000 / 1.000</b>", s_td),
         Paragraph("<b>1.000 / 1.000</b>", s_td), Paragraph("<b>1.000 / 1.000</b>", s_td), Paragraph("native pure-dI/dV", s_td)],
        [Paragraph("Zero-Template SBI (src/alternative/, <b>50 ms 1T</b>)", s_td_l),
         Paragraph("<b>1.000 / 1.000</b>", s_td), Paragraph("<b>1.000 / 1.000</b>", s_td),
         Paragraph("<b>1.000 / 1.000</b>", s_td), Paragraph("<b>1.000 / 1.000</b>", s_td), Paragraph("<b>492/492</b> (all 3)", s_td)],
        [Paragraph("<i>Ablation:</i> Pixel-Free strict_inv_rff (zero 2D grid, 1T)", s_td_l),
         Paragraph("<b>1.000 / 1.000</b>", s_td), Paragraph("<b>1.000 / 1.000</b>", s_td),
         Paragraph("—", s_td), Paragraph("<b>1.000</b> / 0.965", s_td), Paragraph("—", s_td)],
    ]
    tb = Table(t_bench_data, colWidths=[2.35 * inch, 0.96 * inch, 1.07 * inch, 1.07 * inch, 0.98 * inch, 0.97 * inch])
    tb.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_BOX]),
        ("BACKGROUND", (0, 4), (-1, 4), colors.HexColor("#FFF3E8")),
        ("GRID", (0, 0), (-1, -1), 0.45, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 2.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(tb)
    story.append(Spacer(1, 3.0))
    story.append(Paragraph(
        "<b>Accuracy Distinction &amp; Model Scope:</b> We explicitly distinguish four quantities: (a) <b>100% (60/60)</b> accuracy on labelled <font face='DVMono'>dev</font> "
        "(0/51 easy regressions); (b) <b>100% (288/288)</b> on independent synthetic <font face='DVMono'>val_indep</font> and <b>100% (144/144)</b> near-hit on "
        "<font face='DVMono'>val_ood</font> (98.6% Physics vs. 100% Inference/SBI exact; 492/492 SBI exact with <font face='DVMono'>current=None</font>); "
        "(c) <b>240/240 (100.0% exact)</b> unanimous blind agreement across all three independent solvers on unlabelled test spectra; and "
        "(d) <b>actual hidden-test accuracy remains unknown</b> prior to organizer evaluation. These synthetic metrics depend on the supplied 86-point IPT grid "
        "and <font face='DVMono'>_pseudoexp.py</font> distortion model and do not imply universal experimental parameter recovery. Because zero validation errors leave "
        "sub-grid uncertainty spread uncalibrated empirically, the conservative 4-column <font face='DVMono'>test_predictions_4col.csv</font> is recommended alongside the 7-column file.",
        s_body,
    ))

    # ---- Section 4: Phase 3 Science ----
    story.append(Paragraph("4. CT-QMC vs. IPT Solver Bias and Witnessed Blind Real-STM / Thermodynamic Checks", s_h1))
    story.append(Paragraph(
        "<b>CT-QMC vs. IPT Systematic Bias:</b> On the symmetric THF benchmark (<font face='DVMono'>cascade_plot_2</font>: θ=1.05°, ε=6, <i>w</i><sub>0</sub>/<i>w</i><sub>1</sub>=0.8, "
        "<i>T</i>=11.6 K, 0% strain), IPT under-screens correlations: total <i>E</i><sub>F</sub>-pinned width shrinks by <b>2.13×</b> (2.40–2.60 vs. 5.33 ν-units in CT-QMC), "
        "resets detach pre-integer (|ν<sub>reset</sub>| ≈ 0.85, 1.95, 2.85 vs. 1.16, 2.23, 3.29), and the CNP gap doubles (54 vs. 27 meV). "
        "Inverting CT-QMC (<font face='DVMono'>cascade_plot_2..6</font>) through IPT systematically shifts predictions by "
        "<b>Δθ ≈ −0.033° to −0.050° and Δε ≈ +2.6 to +3.95</b>, confirmed independently by <font face='DVMono'>PhysicsInverter</font> and frozen <font face='DVMono'>AlternativeSBISolver</font>.",
        s_body,
    ))

    t_real_data = [
        [
            Paragraph("Real Dataset / Panel (Modality)", s_th),
            Paragraph("Blind Fit (Physics / SBI)", s_th),
            Paragraph("meta.json θ<sub>pub</sub>", s_th),
            Paragraph("Audit Diagnosis &amp; Device Notes", s_th),
        ],
        [Paragraph("wong2020 / fig1c_high_res (STM, hole)", s_td_l),
         Paragraph("1.049°±0.020° / 1.062°", s_td), Paragraph("1.06° (Dev A)", s_td),
         Paragraph("Recovers θ<sub>pub</sub> within 0.56σ (9.48 V/ν); matches low_res on (ε<sub>fit</sub>=4, w=0.7)", s_td_l)],
        [Paragraph("wong2020 / fig3a (STM 0 T, AB site)", s_td_l),
         Paragraph("1.054°±0.011° / 1.060°", s_td), Paragraph("1.05° (Dev B)", s_td),
         Paragraph("0.2% strain, 9.79 V/ν; recovers θ<sub>pub</sub> within 0.35σ (fig3b is at B<sub>⊥</sub>=9 T)", s_td_l)],
        [Paragraph("oh2021 / fig1c &amp; fig1d (separate Dev A)", s_td_l),
         Paragraph("1.014° vs 1.017° (σ=0.035°)", s_td), Paragraph("1.13° (&gt;grid)", s_td),
         Paragraph("0.4% strain, 12.12 V/ν — distinct from Wong 2020 per meta.json; 3× σ flags out-of-grid", s_td_l)],
        [Paragraph("zhang2026 / fig2c_mu (thermo. μ(ν))", s_td_l),
         Paragraph("<b>1.06°</b> (RMSE <b>3.61 meV</b>)", s_td), Paragraph("1.06°±0.02°", s_td),
         Paragraph("Standard q=0 Hartree capacitor subtraction μ<sub>int</sub>=μ<sub>IPT</sub>−V(0)ν cuts RMSE 30.2→3.61 meV", s_td_l)],
        [Paragraph("xiao2026 / mu_0p98deg &amp; fig4a/b", s_td_l),
         Paragraph("1.00°, ε=6 / 0.0019° split", s_td), Paragraph("0.98° / n/a", s_td),
         Paragraph("Capacitor convention cuts μ RMSE 44.1→7.00 meV (nearest grid 1.00°); fig4a/b θ not in meta.json", s_td_l)],
        [Paragraph("choi2021 / fig4a &amp; zhang2026 / fig1b", s_td_l),
         Paragraph("1.000°, ε=9.9 / 1.020°", s_td), Paragraph("1.06° / 1.06°*", s_td),
         Paragraph("Choi shows QMC-like large-ε IPT shift; Zhang fig1b (*caption 1.08°) has ±22 mV phonon gap", s_td_l)],
    ]
    tr = Table(t_real_data, colWidths=[1.76 * inch, 1.32 * inch, 0.88 * inch, 3.44 * inch])
    tr.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), STEEL),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_BOX]),
        ("GRID", (0, 0), (-1, -1), 0.45, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(Spacer(1, 1.5))
    story.append(tr)
    story.append(Spacer(1, 2.5))
    story.append(Paragraph(
        "<i>Blind Provenance &amp; Convention Notes:</i> Predictions were SHA-256 frozen (<font face='DVMono'>c4226ccfe809...</font>) before reading <font face='DVMono'>meta.json</font>. "
        "Reconciling the prompt's Wong/Oh note: <font face='DVMono'>meta.json</font> establishes Wong 2020 (Dev A 1.06°, 9.48 V/ν; Dev B 1.05°) and Oh 2021 (1.13°, 12.12 V/ν) as distinct devices. "
        "Subtracting <i>V</i>(0)ν from <font face='DVMono'>tbg-ipt</font> μ(ν) is a standard convention alignment removing the classical <i>q</i>=0 gate-capacitor Hartree term already excluded from compressibility measurements.",
        s_cap,
    ))

    # ---- Section 5: Observed Residuals vs Candidate Mechanisms & Identifiability ----
    story.append(Paragraph("5. Observed Residuals vs. Candidate Physics and Identifiability Limits", s_h1))
    story.append(Paragraph(
        "Projecting real-STM residuals onto the 5D calibration-warp Jacobian tangent space vs. its orthogonal complement shows that instrumental "
        "warps converge cleanly (<b>0.1%–2.5%</b> tangent residual), whereas total residual stays <b>29%–50%</b> (vs. &lt;0.8% on synthetic IPT), "
        "with <b>66.5%–82.6%</b> forming <b>observed spatially coherent structured patterns</b> (including PH asymmetry <i>A</i><sub>PH</sub>=0.21–0.52 "
        "and wider pinned windows). These residuals do not uniquely prove a specific ordered state; <b>candidate physical explanations</b> include "
        "IPT dynamic under-screening, intrinsic PH asymmetry, heterostrain, and possible symmetry-breaking gaps (e.g., K-IVC):",
        s_body,
    ))

    id_box = Table(
        [[
            Paragraph(
                "<b>Relatively Robust Quantities:</b><br/>"
                "• Dimensionless gate/bias warps (<i>V</i><sub>CNP</sub>/<i>a</i>, <i>b</i>/<i>a</i><sup>2</sup>, Δ<i>E</i><sub>0</sub>, γ<sub>tip</sub>)<br/>"
                "• Model-free PH asymmetry <i>A</i><sub>PH</sub> &amp; pinned-window duty cycles<br/>"
                "• In-grid synthetic (θ, ε, <i>w</i><sub>0</sub>/<i>w</i><sub>1</sub>) within <font face='DVMono'>_pseudoexp.py</font><br/>"
                "• Wide-bias (|<i>V</i><sub>b</sub>|≥60 mV) in-grid θ (accounting for QMC bias) &amp; convention-aligned μ(ν)",
                ParagraphStyle("ID1", parent=s_td_l, fontSize=7.2, leading=9.2),
            ),
            Paragraph(
                "<b>Confounded Under Symmetric IPT:</b><br/>"
                "• Absolute ε on real TBG (low-<i>E</i> gap/μ screening vs. high-<i>E</i> Hubbard wings)<br/>"
                "• Fine ε ∈ {8, 9, 10} under σ<sub>eff</sub> ≥ 5 meV (|∂<sub>ε</sub><i>U</i><sub>1</sub>| ∝ ε<sup>−2</sup> ≈ 3–5 meV; entropy flags error)<br/>"
                "• (θ, <i>w</i><sub>0</sub>/<i>w</i><sub>1</sub>) under narrow windows (|<i>V</i><sub>b</sub>| ≤ 40 mV clipping remote Γ<sub>3</sub> bands; 47–61% contrast sits in |<i>V</i><sub>b</sub>| &gt; 25 mV)",
                ParagraphStyle("ID2", parent=s_td_l, fontSize=7.2, leading=9.2),
            ),
        ]],
        colWidths=[W * 0.48, W * 0.52],
    )
    id_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), colors.HexColor("#EDF7F2")),
        ("BACKGROUND", (1, 0), (1, 0), BG_WARN),
        ("BOX", (0, 0), (0, 0), 0.7, TEAL),
        ("BOX", (1, 0), (1, 0), 0.7, ACCENT),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(id_box)

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    n_pages = len(PdfReader(str(out_path)).pages)
    print(f"[summary] Built {out_path} ({out_path.stat().st_size/1024:.1f} KB, pages={n_pages})")
    assert n_pages == 2, f"Expected strictly 2 pages, got {n_pages}"


if __name__ == "__main__":
    build_pdf(REPO_ROOT / "docs/project_summary.pdf")
