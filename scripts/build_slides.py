"""Build strictly 4-slide widescreen (16:9) presentation (`docs/presentation_slides.pptx`).

Owned exclusively by @alternative.
Clear, low-jargon scientific slides designed for a crisp 2-minute presentation,
aligned 1-to-1 with `docs/narration_script.md` and embedding `figures/fig1..fig4.png`
at native aspect ratios. Uses DejaVu Sans throughout for clean LibreOffice PDF export.

Usage:
    .venv/bin/python scripts/build_slides.py
    HOME=/tmp libreoffice --headless -env:UserInstallation=file:///tmp/lo_alt \
        --convert-to pdf docs/presentation_slides.pptx --outdir docs/
"""
from __future__ import annotations

from pathlib import Path
from PIL import Image as PILImage
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPO_ROOT = Path(__file__).resolve().parents[1]

# Cohesive scientific palette matching Figures 1-4 & Project Summary
C_NAVY   = RGBColor(0x10, 0x2A, 0x43)
C_STEEL  = RGBColor(0x1F, 0x4E, 0x79)
C_ACCENT = RGBColor(0xC8, 0x4B, 0x31)
C_TEAL   = RGBColor(0x0E, 0x6E, 0x58)
C_PURP   = RGBColor(0x6B, 0x34, 0x82)
C_DARK   = RGBColor(0x1E, 0x24, 0x2B)
C_SLATE  = RGBColor(0x48, 0x65, 0x81)
C_WHITE  = RGBColor(0xFF, 0xFF, 0xFF)
C_BG     = RGBColor(0xFA, 0xFB, 0xFD)
C_CARD   = RGBColor(0xF2, 0xF5, 0xF9)
C_WARM   = RGBColor(0xFF, 0xF5, 0xEE)
C_MINT   = RGBColor(0xED, 0xF8, 0xF3)
C_LILAC  = RGBColor(0xF7, 0xF2, 0xFA)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)

FONT = "DejaVu Sans"


def _set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_header(slide, title: str, subtitle: str, slide_num: int) -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.84))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_NAVY
    bar.line.fill.background()

    trim = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.84), Inches(13.333), Inches(0.045))
    trim.fill.solid()
    trim.fill.fore_color.rgb = C_ACCENT
    trim.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.38), Inches(0.08), Inches(11.9), Inches(0.72))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = title
    r0.font.name = FONT
    r0.font.size = Pt(18.5)
    r0.font.bold = True
    r0.font.color.rgb = C_WHITE

    p1 = tf.add_paragraph()
    p1.space_before = Pt(2)
    r1 = p1.add_run()
    r1.text = subtitle
    r1.font.name = FONT
    r1.font.size = Pt(10.0)
    r1.font.color.rgb = RGBColor(0xD5, 0xE3, 0xF0)

    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(12.35), Inches(0.22), Inches(0.68), Inches(0.38))
    pill.fill.solid()
    pill.fill.fore_color.rgb = C_STEEL
    pill.line.fill.background()
    ptf = pill.text_frame
    ptf.margin_left = ptf.margin_right = ptf.margin_top = ptf.margin_bottom = 0
    ptf.vertical_anchor = MSO_ANCHOR.MIDDLE
    pp = ptf.paragraphs[0]
    pp.alignment = PP_ALIGN.CENTER
    pr = pp.add_run()
    pr.text = f"{slide_num} / 4"
    pr.font.name = FONT
    pr.font.size = Pt(10.5)
    pr.font.bold = True
    pr.font.color.rgb = C_WHITE


def _add_footer(slide, left_note: str) -> None:
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.38), Inches(7.17), Inches(12.57), Inches(0.012))
    line.fill.solid()
    line.fill.fore_color.rgb = C_BORDER
    line.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.38), Inches(7.20), Inches(12.57), Inches(0.25))
    tf = tb.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = left_note
    r.font.name = FONT
    r.font.size = Pt(8.5)
    r.font.color.rgb = C_SLATE


def _add_image_fit(slide, img_path: Path, box_x: float, box_y: float, box_w: float, box_h: float, border: bool = True) -> None:
    """Place image centered inside (box_x, box_y, box_w, box_h) preserving exact native aspect ratio."""
    with PILImage.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    if box_w / box_h > aspect:
        h = box_h
        w = h * aspect
    else:
        w = box_w
        h = w / aspect
    x = box_x + 0.5 * (box_w - w)
    y = box_y + 0.5 * (box_h - h)

    if border:
        frame = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(x - 0.04), Inches(y - 0.04), Inches(w + 0.08), Inches(h + 0.08)
        )
        frame.fill.solid()
        frame.fill.fore_color.rgb = C_WHITE
        frame.line.color.rgb = C_BORDER
        frame.line.width = Pt(0.9)

    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def _add_card(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    heading: str,
    body_lines: list[str],
    accent_color: RGBColor = C_STEEL,
    bg_color: RGBColor = C_CARD,
    head_pt: float = 11.0,
    body_pt: float = 9.5,
) -> None:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    card.adjustments[0] = 0.04
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    card.line.color.rgb = C_BORDER
    card.line.width = Pt(0.8)

    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x + 0.02), Inches(y + 0.06), Inches(0.065), Inches(h - 0.12))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent_color
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(x + 0.16), Inches(y + 0.09), Inches(w - 0.25), Inches(h - 0.16))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = heading
    r0.font.name = FONT
    r0.font.size = Pt(head_pt)
    r0.font.bold = True
    r0.font.color.rgb = accent_color

    for line in body_lines:
        p = tf.add_paragraph()
        p.space_before = Pt(3.2)
        r = p.add_run()
        r.text = line
        r.font.name = FONT
        r.font.size = Pt(body_pt)
        r.font.color.rgb = C_DARK


def build_deck(out_pptx: Path) -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    footer_text = (
        "ML for Microscopy Hackathon 3 — Challenge 2.3 (Cascade Hunters)  |  "
        "Ayush Kumar Pandey, Department of Physics, Indian Institute of Technology Roorkee, India"
    )

    # =========================================================================
    # SLIDE 1: The Calibration Problem & Particle-Hole Symmetry Insight (Fig 1)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1, C_BG)
    _add_header(
        s1,
        "The Calibration Problem & Particle-Hole Symmetry Insight",
        "Ayush Kumar Pandey — Department of Physics, Indian Institute of Technology Roorkee, India  |  Challenge 2.3",
        1,
    )
    _add_image_fit(s1, REPO_ROOT / "figures/fig1_calibration_repair.png", 0.35, 1.02, 12.63, 4.46, border=True)

    cw, gap, cy, ch_ = 4.08, 0.195, 5.62, 1.44
    _add_card(
        s1, 0.35, cy, cw, ch_,
        "Why Nominal Calibration Fails",
        [
            "• Nonlinear gate warps, bias offsets, and tip gating shear the Kondo ridge and shift integer resets.",
            "• All 9/9 baseline dev misses come from axis warps (true theory drops to rank 18/86).",
        ],
        accent_color=C_ACCENT, bg_color=C_WARM,
    )
    _add_card(
        s1, 0.35 + cw + gap, cy, cw, ch_,
        "Exact Symmetry + Shear Repair",
        [
            "• Particle-hole symmetry L(ΔE₀+E, ν) ≡ L(ΔE₀−E, −ν) commutes with odd tip gating −γ_tip·ν.",
            "• Symmetry alignment + Radon deshearing recover axis warps with zero theory templates.",
        ],
        accent_color=C_STEEL, bg_color=C_CARD,
    )
    _add_card(
        s1, 0.35 + 2 * (cw + gap), cy, cw, ch_,
        "Complete Dev Rescue (0 Regressions)",
        [
            "• All 9/9 baseline dev failures jump to Rank 1 exact (r: 0.51–0.75 → 0.94–0.99).",
            "• Zero regressions across all 51 well-calibrated, noisy-tip, and broadened dev spectra.",
        ],
        accent_color=C_TEAL, bg_color=C_MINT,
    )
    _add_footer(s1, footer_text)

    # =========================================================================
    # SLIDE 2: Quantitative Improvement, Method Agreement & Scope (Fig 2)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    _set_bg(s2, C_BG)
    _add_header(
        s2,
        "Quantitative Improvement, Method Agreement & Model Scope",
        "Cross-validating physics profile-likelihood solvers against 50 ms amortized simulation-based inference",
        2,
    )
    lx, lw = 0.35, 3.82
    _add_card(
        s2, lx, 1.04, lw, 1.40,
        "Two Independent Solver Families",
        [
            "• Physics profile-likelihood: joint (I, dI/dV) Wiener fusion & pure-dI/dV linear-program gate snapping (~0.8 s, 4T).",
            "• Amortized inference: template-free invariant features + neural/subspace posteriors (50 ms, 1T).",
        ],
        accent_color=C_STEEL, bg_color=C_CARD, head_pt=10.5, body_pt=9.0,
    )
    _add_card(
        s2, lx, 2.56, lw, 1.56,
        "Synthetic Benchmark Gains (vs. Baseline)",
        [
            "• Dev (n=60): 100% exact & near-hit (vs. 83.3% baseline).",
            "• Independent val_indep (n=288): 100% exact & near-hit.",
            "• OOD stress (n=144): 100% near-hit (98.6% Physics, 100% SBI/Inference exact vs. 50.7% baseline).",
        ],
        accent_color=C_TEAL, bg_color=C_MINT, head_pt=10.5, body_pt=9.0,
    )
    _add_card(
        s2, lx, 4.24, lw, 1.38,
        "Hidden Test: Agreement ≠ Known Score",
        [
            "• All 3 solvers agree on 240/240 hidden test spectra (100% cross-method consistency; valid CSVs).",
            "• Actual hidden-test accuracy remains unknown prior to organizer evaluation.",
        ],
        accent_color=C_PURP, bg_color=C_LILAC, head_pt=10.5, body_pt=9.0,
    )
    _add_card(
        s2, lx, 5.74, lw, 1.30,
        "Transparent Model & Integrity Scope",
        [
            "• Benchmarks apply within the supplied 86-point IPT grid & forward simulator (not universal real-STM claims).",
            "• 492/492 SBI exact without current channel (no zero-noise artifact reliance).",
        ],
        accent_color=C_ACCENT, bg_color=C_WARM, head_pt=10.5, body_pt=9.0,
    )
    _add_image_fit(s2, REPO_ROOT / "figures/fig2_benchmark_comparison.png", 4.32, 1.02, 8.66, 6.02, border=True)
    _add_footer(s2, footer_text)

    # =========================================================================
    # SLIDE 3: Parameter Identifiability & Decision Rule Under Broadening (Fig 3)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    _set_bg(s3, C_BG)
    _add_header(
        s3,
        "Parameter Identifiability & Decision Rule Under Broadening",
        "Calibration accuracy, Bayes near-hit bridges on the sparse dielectric grid, and physical limits",
        3,
    )
    _add_image_fit(s3, REPO_ROOT / "figures/fig3_parameter_identifiability.png", 0.35, 1.04, 12.63, 4.44, border=True)

    _add_card(
        s3, 0.35, cy, cw, ch_,
        "Template-Free Warp Precision",
        [
            "• Cuts gate/bias distortion 20–40× before classification (|ΔV_CNP| = 0.028 V, |ΔE₀| = 0.04 mV).",
            "• Symmetry correlation stays ≥ 0.963 even under severe partial-window cropping.",
        ],
        accent_color=C_STEEL, bg_color=C_CARD,
    )
    _add_card(
        s3, 0.35 + cw + gap, cy, cw, ch_,
        "126-Lattice Bayes Bridge (+4–7%)",
        [
            "• Half the theory grid (w₀/w₁ = 0.7, 0.9) has even ε only; odd ε ∈ {5, 7, 9} bridges cover both ε ± 1.",
            "• Beats MAP by +4.4% to +7.0% near-hit across heavy broadening (6–9 meV) & window cropping.",
        ],
        accent_color=C_ACCENT, bg_color=C_WARM,
    )
    _add_card(
        s3, 0.35 + 2 * (cw + gap), cy, cw, ch_,
        "Physical Identifiability Limits",
        [
            "• High screening (ε ≥ 8) compresses Hubbard shifts (∝ ε⁻²), raising posterior entropy to flag ambiguity.",
            "• Wide bias (|V_b| > 25 mV) carries 47–61% of contrast separating twist angle θ and ratio w₀/w₁.",
        ],
        accent_color=C_PURP, bg_color=C_LILAC,
    )
    _add_footer(s3, footer_text)

    # =========================================================================
    # SLIDE 4: Real STM & QMC Implications: Theory Bias vs. Calibration (Fig 4)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    _set_bg(s4, C_BG)
    _add_header(
        s4,
        "Real STM & QMC Implications: Theory Bias vs. Calibration",
        "Quantifying IPT solver bias, blind experimental checks, and observed residuals vs. candidate physics",
        4,
    )
    _add_card(
        s4, lx, 1.04, lw, 1.40,
        "CT-QMC vs. IPT Solver Bias (Fig 4a–b)",
        [
            "• IPT shrinks Fermi-pinned regions 2.1× and doubles the neutrality gap vs. exact CT-QMC.",
            "• Fitting QMC through IPT biases answers by Δθ ≈ −0.04° and Δε ≈ +2.6..+3.95.",
        ],
        accent_color=C_STEEL, bg_color=C_CARD, head_pt=10.5, body_pt=9.0,
    )
    _add_card(
        s4, lx, 2.56, lw, 1.48,
        "Blind Real-STM & Device Audit (Fig 4c)",
        [
            "• SHA-256 frozen blind fits recover Wong 2020 Dev A (1.06°) & Dev B 0 T (1.05°) within 0.6σ.",
            "• meta.json clarifies Oh 2021 (1.13°, 12.1 V/ν) is a distinct out-of-grid device from Wong 2020 (9.5 V/ν).",
        ],
        accent_color=C_TEAL, bg_color=C_MINT, head_pt=10.5, body_pt=9.0,
    )
    _add_card(
        s4, lx, 4.16, lw, 1.36,
        "Standard Capacitor Convention on μ(ν)",
        [
            "• Subtracting tbg-ipt's classical q=0 gate-capacitor Hartree term V(0)ν matches compressibility convention.",
            "• Cuts Zhang 2026 RMSE 30.2 → 3.61 meV (exact 1.06°) & Xiao 2026 44.1 → 7.00 meV (0 free params).",
        ],
        accent_color=C_PURP, bg_color=C_LILAC, head_pt=10.5, body_pt=9.0,
    )
    _add_card(
        s4, lx, 5.64, lw, 1.40,
        "Observed Residuals vs. Candidate Physics",
        [
            "• Axis warps converge cleanly (<2.5% tangent residual), leaving 29–50% observed structured residuals.",
            "• Candidate explanations (not uniquely proven): IPT under-screening, PH asymmetry, strain, or symmetry breaking.",
        ],
        accent_color=C_ACCENT, bg_color=C_WARM, head_pt=10.5, body_pt=9.0,
    )
    _add_image_fit(s4, REPO_ROOT / "figures/fig4_real_stm_and_qmc.png", 4.32, 1.02, 8.66, 6.02, border=True)
    _add_footer(s4, footer_text)

    out_pptx.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_pptx))
    print(f"[slides] Saved {out_pptx} ({out_pptx.stat().st_size / 1024:.1f} KB, slides={len(prs.slides)})")
    assert len(prs.slides) == 4


if __name__ == "__main__":
    build_deck(REPO_ROOT / "docs/presentation_slides.pptx")
