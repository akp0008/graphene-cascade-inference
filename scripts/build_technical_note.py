"""Build publication-grade `docs/technical_note.pdf` from the physics exposition in `docs/technical_note.md`.

Uses ReportLab Platypus with Matplotlib's bundled DejaVuSerif / DejaVuSans / DejaVuSansMono
TrueType fonts (full Greek & mathematical Unicode support) + 350-DPI `matplotlib.mathtext`
display equations + styled Physical Review X tables + embedded Figure 4.
"""
from __future__ import annotations

import io
import os
import re
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_physics")


def _register_fonts() -> None:
    ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    mapping = {
        "DJSerif": "DejaVuSerif.ttf",
        "DJSerif-Bold": "DejaVuSerif-Bold.ttf",
        "DJSerif-Italic": "DejaVuSerif-Italic.ttf",
        "DJSerif-BoldItalic": "DejaVuSerif-BoldItalic.ttf",
        "DJSans": "DejaVuSans.ttf",
        "DJSans-Bold": "DejaVuSans-Bold.ttf",
        "DJSans-Oblique": "DejaVuSans-Oblique.ttf",
        "DJMono": "DejaVuSansMono.ttf",
    }
    for name, fname in mapping.items():
        pdfmetrics.registerFont(TTFont(name, str(ttf_dir / fname)))
    pdfmetrics.registerFontFamily(
        "DJSerif",
        normal="DJSerif",
        bold="DJSerif-Bold",
        italic="DJSerif-Italic",
        boldItalic="DJSerif-BoldItalic",
    )
    pdfmetrics.registerFontFamily(
        "DJSans",
        normal="DJSans",
        bold="DJSans-Bold",
        italic="DJSans-Oblique",
        boldItalic="DJSans-Bold",
    )


def _P(text: str, style: ParagraphStyle) -> Paragraph:
    """Paragraph wrapper that formats inline code and scales <sub>/<sup> tags for journal typography."""
    s = re.sub(r"`([^`]+)`", r'<font name="DJMono" size="7.6">\1</font>', text)
    s = re.sub(r"<sub>([^<>]+)</sub>", r'<sub><font size="5.8">\1</font></sub>', s)
    s = re.sub(r"<sup>([^<>]+)</sup>", r'<sup><font size="5.8">\1</font></sup>', s)
    return Paragraph(s, style)


def _render_equation_flowable(tex_expr: str, eq_num: str, max_width_pt: float = 440.0) -> Table:
    """Render a crisp 350-DPI TeX display equation via Matplotlib mathtext paired with right-aligned equation tag."""
    plt.rcParams["mathtext.fontset"] = "cm"
    fig = plt.figure(figsize=(6.2, 0.45), dpi=350)
    fig.patch.set_alpha(0.0)
    txt = fig.text(0.5, 0.5, f"${tex_expr}$", fontsize=11.0, ha="center", va="center", color="#0f172a")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=350, bbox_inches="tight", pad_inches=0.03, transparent=False, facecolor="white")
    plt.close(fig)
    buf.seek(0)

    from PIL import Image as PILImage

    pil_im = PILImage.open(buf)
    w_px, h_px = pil_im.size
    w_pt = w_px * 72.0 / 350.0
    h_pt = h_px * 72.0 / 350.0
    if w_pt > max_width_pt:
        scale = max_width_pt / w_pt
        w_pt *= scale
        h_pt *= scale

    buf.seek(0)
    im_flow = Image(buf, width=w_pt, height=h_pt)
    tag_style = ParagraphStyle("EqTag", fontName="DJSerif", fontSize=8.8, leading=11, alignment=TA_LEFT, textColor=colors.HexColor("#334155"))
    tbl = Table([[im_flow, Paragraph(f"({eq_num})", tag_style)]], colWidths=[465, 39])
    tbl.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (0, 0), (0, 0), "CENTER"),
                ("ALIGN", (1, 0), (1, 0), "RIGHT"),
                ("TOPPADDING", (0, 0), (-1, -1), 1),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
            ]
        )
    )
    return tbl


def _styled_table(rows: list[list], col_widths: list[float], font_size: float = 7.4) -> Table:
    hdr_style = ParagraphStyle("TH", fontName="DJSans-Bold", fontSize=font_size, leading=font_size + 2.0, textColor=colors.white)
    cell_style = ParagraphStyle("TD", fontName="DJSans", fontSize=font_size, leading=font_size + 2.1, textColor=colors.HexColor("#0f172a"))

    formatted = []
    for r_i, row in enumerate(rows):
        st = hdr_style if r_i == 0 else cell_style
        formatted.append([_P(str(c), st) for c in row])

    t = Table(formatted, colWidths=col_widths, repeatRows=1)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a5f")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
        ("LINEBELOW", (0, 0), (-1, 0), 1.0, colors.HexColor("#0f172a")),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, colors.HexColor("#1e3a5f")),
        ("INNERGRID", (0, 1), (-1, -1), 0.3, colors.HexColor("#cbd5e1")),
    ]
    for r_i in range(1, len(rows)):
        if r_i % 2 == 0:
            cmds.append(("BACKGROUND", (0, r_i), (-1, r_i), colors.HexColor("#f8fafc")))
    t.setStyle(TableStyle(cmds))
    return t


def _header_footer(canvas, doc):
    canvas.saveState()
    if doc.page > 1:
        canvas.setFont("DJSans", 7.3)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(0.75 * inch, 10.48 * inch, "Cascade Hunters Technical Note — Physical Symmetries, Profile-Likelihood/SBI Inference & CT-QMC vs. IPT Discrepancy")
        canvas.setStrokeColor(colors.HexColor("#cbd5e1"))
        canvas.setLineWidth(0.5)
        canvas.line(0.75 * inch, 10.40 * inch, 7.75 * inch, 10.40 * inch)
    canvas.setFont("DJSans", 7.5)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawString(0.75 * inch, 0.45 * inch, "Ayush Kumar Pandey · Department of Physics, IIT Roorkee, India")
    canvas.drawRightString(7.75 * inch, 0.45 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf() -> Path:
    Path("/tmp/mpl_physics").mkdir(parents=True, exist_ok=True)
    _register_fonts()

    out_pdf = ROOT / "docs" / "technical_note.pdf"
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=letter,
        leftMargin=0.72 * inch,
        rightMargin=0.72 * inch,
        topMargin=0.66 * inch,
        bottomMargin=0.62 * inch,
        title="Physical Symmetries, Profile-Likelihood & Equivariant Inference, and Many-Body Model Discrepancy in Magic-Angle Graphene Tunneling Cascades",
        author="Ayush Kumar Pandey, Department of Physics, Indian Institute of Technology Roorkee, India",
    )

    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("TitlePRX", fontName="DJSans-Bold", fontSize=13.2, leading=16.5, alignment=TA_CENTER, textColor=colors.HexColor("#0f172a"), spaceAfter=5)
    auth_st = ParagraphStyle("Author", fontName="DJSerif-Bold", fontSize=9.8, leading=12.5, alignment=TA_CENTER, textColor=colors.HexColor("#1e293b"))
    affil_st = ParagraphStyle("Affil", fontName="DJSerif-Italic", fontSize=8.6, leading=11.5, alignment=TA_CENTER, textColor=colors.HexColor("#475569"), spaceAfter=7)
    abs_st = ParagraphStyle("Abstract", fontName="DJSerif", fontSize=8.2, leading=11.0, alignment=TA_JUSTIFY, leftIndent=18, rightIndent=18, textColor=colors.HexColor("#1e293b"), spaceAfter=8)
    h1_st = ParagraphStyle("H1", fontName="DJSans-Bold", fontSize=10.2, leading=13.0, textColor=colors.HexColor("#1e3a5f"), spaceBefore=8.5, spaceAfter=3.5, keepWithNext=True)
    h2_st = ParagraphStyle("H2", fontName="DJSans-Bold", fontSize=8.9, leading=11.5, textColor=colors.HexColor("#0f172a"), spaceBefore=5.5, spaceAfter=2.0, keepWithNext=True)
    body_st = ParagraphStyle("Body", fontName="DJSerif", fontSize=8.4, leading=11.3, alignment=TA_JUSTIFY, textColor=colors.HexColor("#0f172a"), spaceAfter=3.3)
    cap_st = ParagraphStyle("Caption", fontName="DJSans", fontSize=7.5, leading=9.8, alignment=TA_JUSTIFY, textColor=colors.HexColor("#334155"), spaceBefore=2.5, spaceAfter=5)
    box_st = ParagraphStyle("Box", fontName="DJSerif", fontSize=8.1, leading=10.8, alignment=TA_JUSTIFY, textColor=colors.HexColor("#0f172a"))

    story = []

    # Header block
    story.append(_P("Physical Symmetries, Profile-Likelihood &amp; Equivariant Inference, and Many-Body Model Discrepancy in Magic-Angle Graphene Tunneling Cascades", title_st))
    story.append(_P("Ayush Kumar Pandey", auth_st))
    story.append(_P("Department of Physics, Indian Institute of Technology Roorkee, Roorkee 247667, India", affil_st))
    story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#1e3a5f"), spaceBefore=1, spaceAfter=6))

    story.append(
        _P(
            "<b>Abstract.</b> Scanning tunneling spectroscopy (STS) of magic-angle twisted bilayer graphene (MATBG) exhibits a correlation-driven heavy-fermion cascade of Fermi-level quasiparticle pinning and integer-filling resets. Inferring microscopic parameters—twist angle θ, environmental dielectric constant ε, and interlayer AA/AB tunneling ratio w<sub>0</sub>/w<sub>1</sub>—from distorted differential conductance dI/dV(V<sub>b</sub>, V<sub>g</sub>) and tunneling current I(V<sub>b</sub>, V<sub>g</sub>) maps is confounded by quadratic gate miscalibration, bias offsets, tip-induced gating, thermal/lock-in broadening, spatial ν-disorder, tip transmission backgrounds, column gain jitter, tip glitches, and boundary clipping. We derive the exact Topological Heavy-Fermion (THF) DMFT-IPT observation operator and prove an exact commutation theorem between particle-hole (PH) centrosymmetry and odd tip-induced gating (−γ<sub>tip</sub>ν) that enables theory-free recovery of (V<sub>cnp</sub>, β = b/a<sup>2</sup>, dE<sub>0</sub>, α<sub>1</sub>). Combining symmetry self-calibration, Radon pinning deshearing, block-diagonal Gauss–Markov (I, dI/dV) Wiener fusion, closed-form projection of ~85 intensity nuisances, and a 126-lattice Bayes expected near-hit decision rule—alongside an independent 51 ms zero-template equivariant/amortized SBI solver and a pure-dI/dV Voronoi-LP solver—achieves: (a) 100% dev accuracy (60/60), (b) 100% near-hit accuracy on independent synthetic `val_indep` (288/288) and `val_ood` (144/144, vs. 50.7% baseline; 98.6% vs. 100% exact), and (c) 240/240 (100% exact) blind cross-method agreement on hidden `test`, while <b>actual hidden-test accuracy remains unknown</b>. These synthetic results depend explicitly on the supplied 86-point IPT grid and `_pseudoexp.py` forward simulator rather than guaranteeing universal experimental parameter recovery. Inverting CT-QMC reference cascades and cryptographically witnessed blind real STM and μ(ν) datasets (Wong 2020, Oh 2021, Choi 2021, Zhang 2026, Xiao 2026) shows that single-site IPT shrinks pinned windows by 2.13× and doubles the neutrality gap, inducing a within-THF bias (Δθ ≈ −0.04°, Δε ≈ +2.0 to +3.95), while orthogonal Jacobian tangent-space projection separates converged calibration warps (0.1%–2.9%) from observed structured post-fit residuals (66.5%–82.6%).",
            abs_st,
        )
    )
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#cbd5e1"), spaceBefore=0, spaceAfter=4))

    # SECTION I
    story.append(_P("I. MICROSCOPIC THF+DMFT(IPT) FORWARD OPERATOR AND BASELINE FAILURE MECHANISM", h1_st))
    story.append(_P("A. Microscopic Correlators, Sparse Parameter Lattice, and Per-Theory Convergence Domains", h2_st))
    story.append(
        _P(
            "Each candidate cascade m ∈ {1, …, 86} solves the Song–Bernevig Topological Heavy-Fermion (THF) Hamiltonian H<sub>THF</sub> = H<sub>0</sub>(<b>k</b>; θ, w<sub>0</sub>/w<sub>1</sub>) + H<sub>int</sub>(θ, ε, w<sub>0</sub>/w<sub>1</sub>) at double-gate screening length ξ = 10 nm and electronic temperature T<sub>theory</sub> = 11.6 K (Rai, Crippa <i>et al.</i>, <i>Phys. Rev. X</i> <b>14</b>, 031045 (2024); Călugăru <i>et al.</i>, arXiv:2303.03429, arXiv:2509.18256). Per spin, eight itinerant conduction orbitals (c: four Γ<sub>3</sub> and four Γ<sub>1</sub>⊕Γ<sub>2</sub>) hybridize with four localized moiré AA-site heavy-fermion orbitals (f). Single-particle parameters (γ, M, v<sub>*</sub>, v'<sub>*</sub>, λ/a<sub>M</sub>) vary with (θ, w<sub>0</sub>/w<sub>1</sub>), whereas all Coulomb interaction constants (U<sub>1</sub>, U<sub>2</sub>, W<sub>1</sub>, W<sub>3</sub>, J, K, V, W<sub>av</sub>) scale inversely with ε: U<sub>int</sub>(θ, ε, w<sub>0</sub>/w<sub>1</sub>) = ε<sup>−1</sup>Ũ<sub>int</sub>(θ, w<sub>0</sub>/w<sub>1</sub>). Single-site real-axis DMFT with modified N<sub>f</sub> = 8 Kajueter–Kotliar IPT and Hartree-only mean field (IPT_TERMS=lmf: W<sub>av</sub> = (W<sub>1</sub>+W<sub>3</sub>)/2, double-gate Hartree V(0)/Ω<sub>0</sub> on c, U<sub>2</sub> = t<sub>0</sub> = 0, Γ<sub>c</sub> = 1.0 meV) produces orbital-summed local spectral densities A<sub>f</sub>(ω, ν) ≥ 0 and A<sub>c</sub>(ω, ν) ≥ 0 on ω ∈ [−300, +300] meV (Δω = 0.25 meV).",
            body_st,
        )
    )
    story.append(
        _P(
            "Two structural features of the 86-cascade library critically shape inference: (1) <i>Sparse dielectric lattice</i>: w<sub>0</sub>/w<sub>1</sub> = 0.8 spans all 6 × 7 = 42 nodes (θ ∈ {1.00°, …, 1.10°}, ε ∈ {4..10}), whereas w<sub>0</sub>/w<sub>1</sub> = 0.9 (24 cascades) and w<sub>0</sub>/w<sub>1</sub> = 0.7 (20 cascades, θ ≤ 1.08°) populate <b>only even integer ε ∈ {4, 6, 8, 10}</b> (Δε = 2); and (2) <i>Per-theory convergence support</i>: 60/86 cascades omit non-converged boundary/reset points (38–41 fillings), yielding theory-specific upper limits ν<sub>max,m</sub> ∈ {3.7, 3.8, 3.9, 4.0}. Because unstrained t<sub>0</sub> = v''<sub>*</sub> = 0 THF is particle-hole (PH) symmetric, all ν &lt; 0 rows are constructed deterministically via exact PH mirroring:",
            body_st,
        )
    )
    story.append(_render_equation_flowable(r"A_f(\omega, -\nu) \equiv A_f(-\omega, \nu), \qquad A_c(\omega, -\nu) \equiv A_c(-\omega, \nu), \qquad \nu \in \mathcal{N}_m \subset [-\nu_{\max,m},\, +\nu_{\max,m}].", "1"))

    story.append(_P("B. Exact Six-Stage STM Measurement Forward Operator and Baseline Failure Forensics", h2_st))
    story.append(
        _P(
            "Given raw acquisition grids {V<sub>i</sub>} (i = 0, …, N<sub>b</sub> − 1; wong2020-low: 188 bias points in [−75.0, +74.6] mV, ΔV = 0.8 mV) and V<sub>g,raw</sub> (101 gate points in [−50, +50] V, ΔV<sub>g</sub> = 1.0 V), the measurement operator maps (Θ<sub>phys</sub>, Φ<sub>inst</sub>) ↦ (I, G ≡ dI/dV) sequentially: (i) Quadratic gate map V<sub>g</sub>(ν) = V<sub>cnp</sub> + aν + bν<sup>2</sup> (lever arm a ≡ dV<sub>g</sub>/dν, nonlinearity b ≡ c<sub>nl</sub>) inverted on the monotonic branch and clipped (`clip_gate=True`) to columns satisfying |ν<sub>true</sub>(V<sub>g</sub>)| ≤ ν<sub>max,m</sub> + 10<sup>−9</sup>; (ii) Tip orbital projection A<sub>f</sub> + r<sub>cf</sub>A<sub>c</sub> smeared across spatial filling disorder σ<sub>ν</sub> via 7-point Gauss–Hermite quadrature with <i>nearest-neighbor</i> lookup NN(N<sub>m</sub>) (avoiding artificial interpolation across first-order resets); (iii) Convolution along ω with even thermal, lock-in, and Gaussian kernels K<sub>tot</sub> = K<sub>therm</sub>(k<sub>B</sub>T<sub>exp</sub>) ∗ K<sub>lockin</sub>(V<sub>mod</sub>) ∗ K<sub>gauss</sub>(σ<sub>E</sub>) of combined variance σ<sub>eff</sub><sup>2</sup> = (π<sup>2</sup>/3)(k<sub>B</sub>T<sub>exp</sub>)<sup>2</sup> + V<sub>mod</sub><sup>2</sup>/4 + σ<sub>E</sub><sup>2</sup>, evaluated at shifted bias V<sub>i</sub> − dE<sub>0</sub> − γ<sub>tip</sub>ν<sub>j</sub>:",
            body_st,
        )
    )
    story.append(_render_equation_flowable(r"L_{\mathrm{tip}}(V_i, V_{g,j}) = \mathrm{Interp}_\omega\left((L(\nu_j,\cdot) * K_{\mathrm{tot}});\; V_i - dE_0 - \gamma_{\mathrm{tip}}\nu_j\right) = L_{\mathrm{tip}}^{(f)}(V_i, V_{g,j}) + r_{cf}\,L_{\mathrm{tip}}^{(c)}(V_i, V_{g,j});", "2"))
    story.append(
        _P(
            "(iv) Multiplication by row-only WKB transmission/tip-DOS background τ(V<sub>i</sub>) = max(10<sup>−3</sup>, exp(κV<sub>i</sub>/100)(1 + c<sub>1</sub>V<sub>i</sub> + c<sub>2</sub>V<sub>i</sub><sup>2</sup>)), cumulative trapezoidal integration I<sub>raw</sub> = T<sub>0</sub>g<sub>raw</sub> anchored at I<sub>raw</sub>(0) = 0, and constant-current setpoint normalization s<sub>j</sub> = I<sub>set</sub>/I<sub>raw</sub>(V<sub>set</sub>, V<sub>g,j</sub>) (V<sub>set</sub> = −75 mV, I<sub>set</sub> = −0.55 nA). Crucially, s<sub>j</sub> combines with log-normal column jitter J<sub>j</sub> and Bernoulli tip-jump glitches Γ<sub>j</sub> into a <b>single shared positive column gain</b> C<sub>j</sub> ≡ s<sub>j</sub>J<sub>j</sub>Γ<sub>j</sub> &gt; 0 across both noiseless channels:",
            body_st,
        )
    )
    story.append(_render_equation_flowable(r"G^{(0)}_{i,j} = 10^3\,C_j\,\tau(V_i)\,L_{\mathrm{tip}}(V_i, V_{g,j})\;\;[\mathrm{nS}], \qquad I^{(0)}_{\cdot,j} = 10^{-3}\,\mathcal{T}_0\,G^{(0)}_{\cdot,j}\;\;[\mathrm{nA}].", "3"))
    story.append(
        _P(
            "Finally, lock-in dI/dV receives heteroscedastic white noise (σ<sub>white</sub>|G|), floor noise (σ<sub>floor</sub>m<sub>G</sub>), and bias-correlated 1/f pink drift prior to Γ<sub>j</sub>, whereas DC current receives independent white Gaussian noise σ<sub>I</sub> (5 pA in DEFAULT_PRIOR; 0 in `_pseudo_set.params_for`). Forensic audit of the official `Baseline` on `dev` (n = 60, weighted near-hit 0.8333) confirms 18/18 on `noisy-tip` and 12/12 on `warm-broad`, while <b>all 9/9 failures occur in `miscalibrated` (11/17) and `mixed` (10/13)</b>: uncalibrated ν = V<sub>g</sub>/9.5 V displaces resets by Δν ≈ 0.16–0.58 (confounding δa/a with (θ, ε)), dE<sub>0</sub> + γ<sub>tip</sub>ν shifts the ~1.5 meV Kondo spike by up to 6.5 meV (pushing true cascades down to rank 18 on `pe_2659`), and |V<sub>b</sub>| ≤ 60 mV discards outer Hubbard/remote-Γ<sub>3</sub> anchors.",
            body_st,
        )
    )

    # SECTION II
    story.append(_P("II. EXACT SYMMETRIES, GAUSS–MARKOV SENSOR FUSION, AND PROFILE-LIKELIHOOD INVERSION", h1_st))
    story.append(_P("A. Commutation Theorem for PH Centrosymmetry and Odd Tip-Induced Gating", h2_st))
    story.append(
        _P(
            "<b>Theorem 1 (Theory-Free Centrosymmetry Involution).</b> <i>For any mirrored cascade satisfying Eq. (1), any σ<sub>ν</sub> ≥ 0, any even broadening kernel K<sub>tot</sub>(−x) = K<sub>tot</sub>(x), any r<sub>cf</sub> ≥ 0, and <b>any</b> real tip-gating slope γ<sub>tip</sub> ∈ <b>R</b>, the shifted tip LDOS obeys the exact identity:</i>",
            body_st,
        )
    )
    story.append(_render_equation_flowable(r"L_{\mathrm{tip}}\left(dE_0 - \delta V,\; V_g(-\nu)\right) \equiv L_{\mathrm{tip}}\left(dE_0 + \delta V,\; V_g(+\nu)\right) \qquad \forall\,\delta V \in \mathbf{R},\; \forall\,\nu \in [-\nu_{\max,m},\, +\nu_{\max,m}].", "4"))
    story.append(
        _P(
            "<i>Proof.</i> Symmetric Gauss–Hermite nodes and even kernels preserve L<sub>b</sub>(−ν, −ω̃) = L<sub>b</sub>(ν, ω̃). At conjugate points V<sup>±</sup> = dE<sub>0</sub> ± δV and opposite fillings ±ν, ω̃<sup>−</sup> = (dE<sub>0</sub> − δV) − dE<sub>0</sub> − γ<sub>tip</sub>(−ν) = −(δV − γ<sub>tip</sub>ν) = −ω̃<sup>+</sup> because −γ<sub>tip</sub>ν is odd in ν and commutes with (δV, ν) ↦ (−δV, −ν). □ Consequently, paired gates V<sub>g</sub><sup>±</sup> = V<sub>cnp</sub> ± z + βz<sup>2</sup> (z = aν, β = b/a<sup>2</sup>) satisfy ½(V<sub>g</sub><sup>+</sup> + V<sub>g</sub><sup>−</sup>) = V<sub>cnp</sub> + (β/4)(V<sub>g</sub><sup>+</sup> − V<sub>g</sub><sup>−</sup>)<sup>2</sup> independent of scale a and (θ, ε, w<sub>0</sub>/w<sub>1</sub>), while odd log-ratios isolate α<sub>1</sub> ≈ κ/100 + c<sub>1</sub>. Separable 1D+1D bilinear alignment recovers (V<sub>cnp</sub>, β, dE<sub>0</sub>, α<sub>1</sub>) in &lt;20 ms (|ΔV<sub>cnp</sub>| ≈ 0.03 V, |ΔdE<sub>0</sub>| ≈ 0.03 meV) and defines a model-free PH asymmetry metric A<sub>PH</sub> ∈ [0, 1]. While γ<sub>tip</sub> is invisible to PH reflection, Fermi-level Luttinger pinning maps ω̃ = 0 onto V<sub>pinned</sub>(V<sub>g</sub>) = dE<sub>0</sub> + γ<sub>tip</sub>ν, allowing group-equivariant Radon peak-curvature projection to remove γ<sub>tip</sub>/a model-free. On verified clipped sweeps (`clip_gate=True`), endpoint bounds bracket a ∈ [(V<sub>g,max</sub>−V<sub>g,min</sub>)/(2ν<sub>max,m</sub>), (V<sub>g,max</sub>−V<sub>g,min</sub>+2ΔV<sub>g</sub>)/(2ν<sub>max,m</sub>)) per theory ν<sub>max,m</sub> (and in `src/inference/` v2, HiGHS Chebyshev-center interval-LP solves the exact Voronoi nearest-neighbor gate inequalities, cutting unbroadened MSE by up to 10<sup>4</sup>×).",
            body_st,
        )
    )

    story.append(_P("B. Block-Diagonal Gauss–Markov (I, dI/dV) Wiener Fusion and Analytical Projection", h2_st))
    story.append(
        _P(
            "Because lock-in noise ε<sup>(G)</sup><sub>·,j</sub> ~ N(0, Σ<sub>G,j</sub>) (white/floor diagonal plus exact 1/f Toeplitz covariance K<sub>pink</sub> scaled by glitch proxy Γ̂<sub>j</sub><sup>2</sup>) and DC current noise ε<sup>(I)</sup><sub>·,j</sub> ~ N(0, σ<sub>I,eff</sub><sup>2</sup>I<sub>Nb</sub>) are independent observations of G<sup>(0)</sup> and 10<sup>−3</sup>T<sub>0</sub>G<sup>(0)</sup>, the exact non-double-counting Gauss–Markov / Wiener estimator is:",
            body_st,
        )
    )
    story.append(_render_equation_flowable(r"\widehat{G}_{\cdot,j} = \left(\Sigma_{G,j}^{-1} + 10^{-6}\mathcal{T}_0^\top \Sigma_{I,j}^{-1} \mathcal{T}_0\right)^{-1}\left(\Sigma_{G,j}^{-1} G_{\cdot,j} + 10^{-3}\mathcal{T}_0^\top \Sigma_{I,j}^{-1} I_{\cdot,j}\right).", "5"))
    story.append(
        _P(
            "In bias-Fourier space, T<sub>0</sub><sup>⊤</sup>Σ<sub>I</sub><sup>−1</sup>T<sub>0</sub> ∝ (σ<sub>I,eff</sub>ω<sub>k</sub>)<sup>−2</sup> suppresses low-frequency 1/f pink drift in dI/dV, while Σ<sub>G,j</sub><sup>−1</sup> preserves sharp high-frequency Kondo spikes without differentiating current noise. Enforcing physical floor σ<sub>I,eff</sub> ≥ 2.5 pA (8.0 pA on real lock-in data) prevents exploiting `_pseudo_set`'s σ<sub>I</sub> = 0 default, with verified fallback when `current=None`. Given nonlinear warp ψ = (V<sub>cnp</sub>, a, b, dE<sub>0</sub>, γ<sub>tip</sub>, s<sub>broad</sub>, σ<sub>ν</sub>), sparse BLAS quadrature S(ν<sub>true</sub>, σ<sub>ν</sub>)A<sub>f,c</sub><sup>(s)</sup> evaluates Stage 1–3, and all ~85 linear/local parameters—column gains {C<sub>j</sub> &gt; 0}, orbital weight r<sub>cf</sub> ∈ [0, 0.65], and 2-mode log-transmission ln τ(V) = α<sub>1</sub>(V/75) + α<sub>2</sub>(V/75)<sup>2</sup>—are projected out analytically, regularized by a heavy-tailed Student-t warp prior (preventing zero-warp overfitting on `noisy-tip`/`warm-broad`), a saturating log-Lorentzian clipping prior, and a glitch-proof Pseudo-Huber setpoint prior.",
            body_st,
        )
    )

    # SECTION III
    story.append(_P("III. ZERO-TEMPLATE AMORTIZED SBI, 126-LATTICE DECISION THEORY &amp; BENCHMARK AUDIT", h1_st))
    story.append(
        _P(
            "To cross-check forward template warping with a distinct paradigm requiring <b>zero template search at inference</b> (~51 ms/spectrum, 1 thread), an equivariant/amortized SBI ensemble (`src/alternative/` v2) was trained on 15,480 disjoint domain-randomized simulations (`seed 2026710000+`, including 2–15 pA current noise, partial-window crops, and `current=None` augmentation), combining pixel-free Mellin log|z| FFT &amp; reset cross-ratio invariants (`strict_inv_rff`), Fisher-whitened low-rank Student-t nuisance-subspace models, and Pre-Norm Residual MLPs. Given calibrated posterior probabilities {p<sub>m</sub>}<sub>m=1..86</sub>, we maximize expected near-hit utility over the full <b>126-point coordinate lattice</b> A<sub>126</sub> = {1.00°..1.10°} × {4..10} × {0.7, 0.8, 0.9}:",
            body_st,
        )
    )
    story.append(_render_equation_flowable(r"q^\star = \arg\max_{q \in \mathcal{A}_{126}} \left[\sum_{m=1}^{86} p_m\,\mathbf{1}(|\theta_q-\theta_m|\leq 0.021^\circ,\,|\varepsilon_q-\varepsilon_m|\leq 1,\,w_q=w_m) + \lambda_{\mathrm{ex}}\sum_{m=1}^{86}p_m\,\mathbf{1}(q=\Theta_m)\right],", "6"))
    story.append(
        _P(
            "which unlocks <b>odd-ε ∈ {5, 7, 9} bridge actions</b> on w<sub>0</sub>/w<sub>1</sub> ∈ {0.7, 0.9} (populated only at even ε ∈ {4, 6, 8, 10}) that simultaneously near-hit ε−1 and ε+1 whenever posterior mass splits across adjacent even dielectrics. Across extreme broadening/truncation stress cliffs (`S2`–`S4`, σ<sub>eff</sub> ≈ 6–9 meV, where |∂<sub>ε</sub>U<sub>1</sub>| = U<sub>1</sub>/ε ∝ ε<sup>−2</sup> compresses ε ∈ {8, 9, 10} shifts below ~3 meV), Eq. (6) lifts near-hit accuracy over MAP by +3.5% to +7.0%. Crucially, we distinguish four distinct evaluation facts: (a) 100% official `dev` accuracy (60/60 exact and near), (b) 100% near-hit accuracy on independent synthetic `val_indep` (288/288 exact and near) and `val_ood` (144/144 near; 98.6% exact for `PhysicsInverter` vs. 100% exact for Voronoi-LP and SBI), (c) 240/240 (100% exact) blind cross-method agreement on hidden `test`, and (d) <b>actual hidden-test accuracy remains unknown</b>. Moreover, these synthetic scores rely explicitly on the discrete 86-point THF+DMFT(IPT) theory grid (θ ∈ [1.00°, 1.10°], ξ = 10 nm, T = 11.6 K, 0% strain, PH-symmetric) and `_pseudoexp.py` forward simulator rather than implying universal experimental parameter recovery.",
            body_st,
        )
    )

    bench_rows = [
        ["Solver Paradigm", "dev (n=60)\nWt-Near / Exact", "val_indep (n=288)\nWt-Near / Exact", "val_ood (n=144)\nWt-Near / Exact", "OOD 2σ\nCov.", "Runtime\n(Wall)", "Blind test (n=240)\nCross-Method Match*"],
        ["Official Baseline (baseline.py)", "0.8333 / 0.7167", "0.8490 / 0.7292", "0.5069 / 0.3056", "—", "7.3 ms (1T)", "0.842 vs. consensus*"],
        ["Physics Wiener Prof.-Lik. (src/physics/)", "1.0000 / 1.0000", "1.0000 / 1.0000", "1.0000 / 0.9861", "0.986", "670 ms (4T)", "240/240 (100% exact)"],
        ["Pure-dI/dV Voronoi-LP (src/inference/ v2)", "1.0000 / 1.0000", "1.0000 / 1.0000", "1.0000 / 1.0000", "1.000", "1180 ms (4T)", "240/240 (100% exact)"],
        ["Zero-Template Amortized SBI (src/alt. v2)", "1.0000 / 1.0000", "1.0000 / 1.0000", "1.0000 / 1.0000", "1.000", "51 ms (1T)", "240/240 (100% exact)"],
        ["Pixel-Free Invariants Only (strict_inv_rff)", "1.0000 / 1.0000", "1.0000 / 1.0000", "1.0000 / 0.9653", "0.979", "57 ms (1T)", "239/240 near"],
    ]
    story.append(Spacer(1, 2))
    story.append(_styled_table(bench_rows, [142, 62, 68, 66, 40, 52, 74], font_size=6.9))
    story.append(
        _P(
            "<b>Table I.</b> Audited leak-free benchmark comparison (`work/verifier/cross_solver_audit.json`; temperatures calibrated strictly on `calib_indep` or disjoint SBI seeds; zero regressions on `noisy-tip`/`warm-broad`; `current=None` retains 60/60 exact on `dev` for `PhysicsInverter` and 492/492 across `dev+val_indep+val_ood` for SBI &amp; `inference` v2). *Hidden `test` ground-truth labels are held privately by the organizers, so <b>actual hidden-test accuracy remains unknown</b>; 240/240 denotes blind cross-method agreement (against which `Baseline` reproduces the README table 89/99%, 80/96%, 57/71%, overall 0.842).",
            cap_st,
        )
    )

    # SECTION IV
    story.append(_P("IV. CT-QMC VS. IPT BIAS, WITNESSED BLIND REAL-STM/μ(ν) FITS &amp; IDENTIFIABILITY HIERARCHY", h1_st))
    story.append(
        _P(
            "<b>1. Microscopic CT-QMC vs. DMFT(IPT) Approximation Bias (`theory/qmc/`).</b> Comparing exact CT-QMC (`cascade_plot_2`: THF at θ = 1.05°, ε = 6.0, w<sub>0</sub>/w<sub>1</sub> = 0.8, T = 11.6 K, 0% strain, symmetric) against bracketing IPT (`th1.04/1.06_xi10_eps6`) demonstrates that single-site IPT underestimates dynamical N<sub>f</sub> = 8 spin-valley Kondo screening: IPT shrinks total Fermi-pinned width by <b>2.13×</b> (2.40–2.60 ν vs. CT-QMC 5.334 ν across [−4, 4]; 40% vs. 68–80% sector duty cycle), detaches pre-integer (|ν<sub>reset</sub>| ≈ 0.85, 1.95, 2.85 vs. CT-QMC 1.18, 2.23, 3.28), and doubles the ν = 0 correlation gap (±27.1 meV, span 54.8 meV vs. CT-QMC +13.0/−14.0 meV, span 27.0 meV). Inverting clean and STM-distorted (n = 12) QMC cascades through IPT forces fits toward weaker U<sub>1</sub>/|γ| via a systematic bias <b>Δθ = −0.033° to −0.050°</b> and <b>Δε = +2.00 to +3.95</b> (Table II), independently confirmed by zero-template SBI on `cascade_plot_2` at (1.001°, ε = 9.93, w<sub>0</sub>/w<sub>1</sub> = 0.71).",
            body_st,
        )
    )

    qmc_rows = [
        ["CT-QMC Reference Cascade", "Physical Regime vs. IPT Grid", "Pinned Width\n(ν ∈ [−4,4])", "Clean IPT Fit\n(θ̂, ε̂, ŵ)", "Distorted n=12 Fit\n(θ̂ ± σ, ε̂ ± σ, ŵ)", "Systematic IPT Bias\n(Δθ, Δε)"],
        ["cascade_plot_2 (THF 11.6 K)", "Exact apples-to-apples solver ref.", "5.33 ν (vs 2.5)", "(1.017°, 9.16, 0.8)", "(1.002°±0.006°, 8.59±0.85, 0.7)", "−0.033..−0.048°, +2.6..+3.2"],
        ["cascade_plot_3 (THF 11.6 K)", "0.15% heterostrain (Δ_strain split)", "3.24 ν", "(1.000°, 8.00, 0.7)", "(1.000°±0.001°, 8.11±0.18, 0.7)", "−0.050°, +2.11"],
        ["cascade_plot_5 (THF 5.8 K)", "Ordered K-IVC (0,±2) & K-IVC+VP (±1)", "3.06 ν ([−2.5,2.5])", "(1.000°, 9.95, 0.8)", "(1.002°±0.003°, 9.43±0.85, 0.8)", "−0.048°, +3.43..+3.95"],
        ["cascade_plot_6 (THF 46.4 K)", "High-T thermal Kondo melting", "2.10 ν", "(1.000°, 8.00, 0.7)", "(1.001°±0.002°, 8.00±0.00, 0.7)", "−0.049°, +2.00"],
        ["cascade_plot_1 (8-band 5.8 K)", "Madrid 8-band model (cross-H)", "4.05 ν (PH-asym)", "(1.001°, 8.00, 0.9)", "(1.002°±0.003°, 7.36±0.86, 0.9)", "Shifts to w0/w1 = 0.9"],
    ]
    story.append(_styled_table(qmc_rows, [98, 108, 60, 74, 96, 68], font_size=6.8))
    story.append(_P("<b>Table II.</b> Factorial CT-QMC-to-IPT inversion bias across missing many-body physics regimes (reference THF point: θ = 1.05°, ε = 6.0, w<sub>0</sub>/w<sub>1</sub> = 0.8, U<sub>1</sub> = 57.95 meV; gate calibration still converges within |δV<sub>cnp</sub>| = 0.15–0.41 V and |δa/a| = 1.7%–6.5%).", cap_st))

    story.append(
        _P(
            "<b>2. Witnessed Blind Real-STM &amp; Convention-Aligned μ(ν) Inversion.</b> All experimental panels were inverted blindly from raw arrays and frozen (`work/physics/real_blind_predictions.json`, `SHA-256: c4226ccf...`, witnessed at `01:32:23Z` prior to unblinding `twist_angle_deg`) without forcing PH symmetry (Table III and Fig. 1): (i) <i>Reconciling Wong 2020 and Oh 2021 device metadata</i>: although the challenge prompt informally mentions `one device (Wong 2020 and Oh 2021)`, `meta.json` records three distinct physical devices—`Wong 2020` Dev. A (`fig1c_low_res` &amp; `high_res`, AA site, θ<sub>pub</sub> = 1.06°, 9.48 V/ν), `Wong 2020` Dev. B (`fig3a` at B<sub>⊥</sub> = 0 T &amp; `fig3b` at B<sub>⊥</sub> = 9 T, AB site, θ<sub>pub</sub> = 1.05°, 0.2% strain, 9.79 V/ν), and `Oh 2021` Dev. A (`fig1c` ±40 mV &amp; `fig1d` ±10 mV, AA site, θ<sub>pub</sub> = 1.13° &gt; 1.10° grid ceiling, 0.4% strain, 12.12 V/ν). On in-grid B<sub>⊥</sub> = 0 T single-carrier / low-asymmetry spectra, blind `PhysicsInverter` gives θ̂ = 1.049° ± 0.020° on `Wong 2020 1c high-res` (θ<sub>pub</sub> = 1.06°; SBI 1.062°) and θ̂ = 1.054° ± 0.011° on `Wong 2020 3a` (θ<sub>pub</sub> = 1.05°; SBI 1.060°), whereas `3b` enters the 9 T Chern/Landau regime (A<sub>PH</sub> = 0.515); (ii) <i>Chemical-potential convention alignment in μ(ν)</i>: `tbg-ipt` `z[\"mu\"]` (`thf.py` L37) stores total chemical potential including the classical q = 0 double-gate Hartree ramp (V(0)/Ω<sub>0</sub>)ν = P[\"V\"]ν (48.33 meV/ν at ε = 6), whereas compressibility experiments subtract geometric gate capacitance. Standard convention alignment μ<sub>int</sub>(ν) = μ<sub>IPT</sub>(ν) − P[\"V\"]ν lowers `Zhang 2026 Fig. 2c` (θ<sub>pub</sub> = 1.06° ± 0.02°) RMSE from 30.19 to <b>3.61 meV</b> at 4.6 K (58.71 to <b>3.42 meV</b> at 11.5 K) at θ̂ = 1.06°, and `Xiao 2026 mu_0p98deg` (θ<sub>pub</sub> = 0.98°, below the 1.00° grid floor) from 44.09 to <b>7.00 meV</b> at (θ̂ = 1.00°, ε̂ = 6.0); `Zhang 2026 Fig. 1b` (1.06° ± 0.02° in text; 1.08° in Fig. 1b caption) gives 1.020° (1.060° with +0.04° QMC offset) while its ±22 mV phonon gap pulls ε̂ → 4.0; (iii) Within-device consistency holds within `Wong 2020` Dev. A (identical ε̂ = 4.0, ŵ = 0.7), `Xiao 2026` QTM (`4a` vs. `4b` Δθ̂ = 0.0019°; sample angle not in `meta.json`), and `Oh 2021` Dev. A (hole-side `1c` vs. `1d` Δθ̂ = 0.0033° with 3× inflated σ<sub>θ</sub> = 0.035° flagging out-of-grid 1.13° &amp; narrow bias).",
            body_st,
        )
    )

    real_rows = [
        ["Dataset / Panel (Site & Modality)", "θ<sub>pub</sub>", "Witnessed Blind Fit (θ̂ ± σ, ε̂, ŵ)", "Gauge / Split / SBI Cross-Check", "A<sub>PH</sub>", "Warp / Struct. Res."],
        ["Wong 2020 1c high-res (AA, ν&lt;0 STM)", "1.06°", "1.049° ± 0.020°, ε=4.04, w=0.7 (0.56σ)", "Indep. SBI: 1.062° ± 0.006°, ε=4.3", "0.370", "2.5% / 68.3% (35.6%)"],
        ["Wong 2020 1c low-res (AA, full STM)", "1.06°", "1.008° ± 0.017°, ε=4.01, w=0.7", "Elec ν&gt;0: 1.035°; matches high-res (ε,w)", "0.344", "0.6% / 78.2% (38.6%)"],
        ["Wong 2020 3a (Dev B, AB, B=0 T STM)", "1.05°", "1.054° ± 0.011°, ε=4.00, w=0.7 (0.35σ)", "a<sub>nom</sub>-bounded SBI: 1.060°, w=0.7", "0.302", "0.6% / 82.6% (34.3%)"],
        ["Wong 2020 3b (Dev B, AB, B<sub>⊥</sub>=9 T)", "1.05°", "1.000° ± 0.016°, ε=9.94, w=0.7", "9 T Chern/Landau fan regime", "0.515", "0.9% / 67.9% (28.9%)"],
        ["Zhang 2026 1b (planar, ±22 mV phonon)", "1.06°", "1.020° ± 0.008°, ε=4.00, w=0.8", "+0.04° QMC bias corr. → 1.060°", "0.206", "0.1% / 75.7% (50.3%)"],
        ["Zhang 2026 2c (thermo μ(ν), 4.6 K)", "1.06°", "Raw μ: 1.025° (RMSE 30.2 meV)", "μ<sub>int</sub> = μ−V(0)ν: 1.060° (3.61 meV)", "—", "q=0 capacitor alignment"],
        ["Xiao 2026 μ(ν) (0.98°); QTM 4a &amp; 4b", "0.98°†", "Raw μ: 1.022° | QTM: 1.014° &amp; 1.012°", "μ<sub>int</sub>: 1.000°, ε=6.0 (7.0 meV) | 4b ν&lt;0: 1.053°", "0.300", "0.8% / 66.5% (29.5%)"],
        ["Choi 2021 4a (AB, WSe<sub>2</sub>, B=0 T)", "1.06°", "1.000° ± 0.007°, ε=9.94, w=0.8", "Elec ν&gt;0: 1.026°; SBI: 1.009°, ε=6.3", "0.338", "0.1% / 70.3% (43.9%)"],
        ["Oh 2021 1c (±40 mV) &amp; 1d (±10 mV)", "1.13°*", "1c: 1.033°±0.035° | 1d: 1.017°±0.025°", "*Dev A &gt;1.10° grid; 1c(ν&lt;0) vs 1d Δθ=0.0033°", "0.216", "0.2% / 72.3% (38.2%)"],
    ]
    story.append(_styled_table(real_rows, [106, 33, 112, 118, 33, 102], font_size=6.6))
    story.append(_P("<b>Table III.</b> Witnessed blind real-device inversions (`SHA-256: c4226ccf...`), standard V(0)ν capacitor-convention-aligned μ<sub>int</sub>(ν) fits, and 5D Jacobian tangent-space residual shares (Warp tangent % / Observed structured residual % of post-fit variance; total residual / signal energy in parentheses; †0.98° applies to `mu_0p98deg`, QTM 4a/4b angle omitted in `meta.json`).", cap_st))

    fig4_path = ROOT / "figures" / "fig4_real_stm_and_qmc.png"
    if fig4_path.exists():
        im4 = Image(str(fig4_path), width=6.70 * inch, height=4.20 * inch)
        story.append(
            KeepTogether(
                [
                    im4,
                    _P(
                        "<b>Figure 1 (Project Fig. 4).</b> (a) Apples-to-apples CT-QMC (`cascade_plot_2`) vs. DMFT-IPT at (1.05°, ε = 6, w<sub>0</sub>/w<sub>1</sub> = 0.8, 11.6 K) showing 2.13× narrower IPT pinned windows and 2.0× larger CNP splitting. (b) Induced systematic IPT parameter-bias vectors (Δθ ≈ −0.04°, Δε ≈ +2.0 to +3.95) across CT-QMC regimes. (c) Witnessed blind real-device fits, V(0)ν-convention-aligned μ<sub>int</sub>(ν) fits, and within-device reproducibility. (d–e) Real STM (`Wong 2020` Dev. A, AA) vs. aligned IPT vs. orthogonal 5D Jacobian tangent-space residual, separating converged calibration warps (&lt;2.9%) from observed structured post-fit residuals (66.5%–82.6%).",
                        cap_st,
                    ),
                ]
            )
        )

    # Final Synthesis Box: Robust vs Confounded
    box_tbl = Table(
        [
            [
                _P(
                    "<b>Observed Residuals vs. Candidate Physics &amp; Identifiability Scope (86-Grid / `_pseudoexp.py`):</b><br/>"
                    "• <b>Observed Structured Residuals vs. Candidate Mechanisms:</b> Post-fit `dI/dV` residuals (66.5%–82.6% structured variance orthogonal to the 5D warp tangent) <b>do not uniquely prove K-IVC or a specific broken-symmetry phase</b>; candidate contributors include single-site IPT dynamical Kondo under-screening, intrinsic PH asymmetry, heterostrain (0.2%–0.4%), probe/phonon matrix elements, and possible correlated symmetry breaking.<br/>"
                    "• <b>Robustly Inferable Within Scope:</b> (1) <i>Dimensionless calibration warps</i> (V<sub>cnp</sub>/a, b/a<sup>2</sup>, dE<sub>0</sub>, γ<sub>tip</sub>/a) via PH-centrosymmetry and Radon shear (&lt;2.9% warp-tangent residual); (2) <i>Model-free PH asymmetry</i> A<sub>PH</sub> and pinned-window duty cycles; (3) <i>Discrete (θ, ε, w<sub>0</sub>/w<sub>1</sub>)</i> when data match the 86-point IPT library and `_pseudoexp.py` simulator; and (4) <i>Within-THF twist estimates</i> on wide-bias in-grid spectra (and V(0)ν-aligned μ<sub>int</sub>(ν)) subject to the ~−0.04° IPT-vs-QMC offset.<br/>"
                    "• <b>Confounded Without Beyond-IPT Physics:</b> (1) <i>Absolute experimental ε</i> (+2.0..+3.95 bias on CT-QMC; bimodal {4, 10} boundary splitting on real devices between screened low-bias gaps and high-bias Hubbard/phonon wings); (2) <i>High-ε ∈ {8, 9, 10} steps</i> once σ<sub>eff</sub> ≥ 6 meV exceeds |∂<sub>ε</sub>U<sub>1</sub>| ∝ ε<sup>−2</sup>; and (3) <i>(θ, w<sub>0</sub>/w<sub>1</sub>)</i> under narrow bias (|V<sub>b</sub>| ≤ 40 mV) or out-of-grid angles (θ<sub>pub</sub> outside [1.00°, 1.10°], e.g., Oh 2021 1.13°).",
                    box_st,
                )
            ]
        ],
        colWidths=[504],
    )
    box_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f1f5f9")),
                ("BOX", (0, 0), (-1, -1), 0.9, colors.HexColor("#1e3a5f")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(box_tbl)

    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    n_pages = len(PdfReader(str(out_pdf)).pages)
    print(f"Built {out_pdf} ({out_pdf.stat().st_size / 1024:.1f} KB, {n_pages} pages)")
    return out_pdf


if __name__ == "__main__":
    build_pdf()
