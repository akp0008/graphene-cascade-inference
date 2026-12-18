"""Build strictly 4-slide widescreen (16:9) presentation (`docs/presentation_slides.pptx`).

Owned exclusively by @alternative.
Embeds verified Nature-style figures `figures/fig1..fig4.png` at exact native aspect ratios,
aligned 1-to-1 with `docs/narration_script.md`. Uses DejaVu Sans throughout for clean
LibreOffice PDF export with full Unicode physics/math symbol rendering.

Usage:
    .venv/bin/python scripts/build_slides.py
    libreoffice --headless -env:UserInstallation=file:///tmp/lo_alt --convert-to pdf \
        docs/presentation_slides.pptx --outdir docs/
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

# Cohesive executive scientific palette matching Figures 1-4 & Project Summary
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
    # Top dark navy banner
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.84))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_NAVY
    bar.line.fill.background()

    # Accent terracotta bottom trim on banner
    trim = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.84), Inches(13.333), Inches(0.045))
    trim.fill.solid()
    trim.fill.fore_color.rgb = C_ACCENT
    trim.line.fill.background()

    # Title + subtitle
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

    # Top-right subtle slide pill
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
    head_pt: float = 10.5,
    body_pt: float = 9.0,
) -> None:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    card.adjustments[0] = 0.04
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    card.line.color.rgb = C_BORDER
    card.line.width = Pt(0.8)

    # Left vertical accent bar inside card
    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x + 0.02), Inches(y + 0.06), Inches(0.065), Inches(h - 0.12))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent_color
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(x + 0.15), Inches(y + 0.08), Inches(w - 0.23), Inches(h - 0.14))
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
        p.space_before = Pt(2.5)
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
    # SLIDE 1: Challenge, Baseline Failure & Model-Free Symmetry Repair (Fig 1)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1, C_BG)
    _add_header(
        s1,
        "Cascade Hunters: Symmetry-Guided Inversion & Amortized SBI in TBG",
        "Ayush Kumar Pandey — Department of Physics, Indian Institute of Technology Roorkee, India  |  Challenge 2.3",
        1,
    )
    _add_image_fit(s1, REPO_ROOT / "figures/fig1_calibration_repair.png", 0.35, 1.02, 12.63, 4.46, border=True)

    cw, gap, cy, ch_ = 4.08, 0.195, 5.62, 1.44
    _add_card(
        s1, 0.35, cy, cw, ch_,
        "Why Nominal Calibration Fails (9/9 Misses)",
        [
            "• Nonlinear gate warps (V_CNP, a, b), bias offset ΔE₀, and tip gating −γ_tip·ν shear the Kondo ridge & shift resets.",
            "• True cascade drops to rank 18/86 (OOD baseline: 50.7%).",
        ],
        accent_color=C_ACCENT, bg_color=C_WARM,
    )
    _add_card(
        s1, 0.35 + cw + gap, cy, cw, ch_,
        "Exact Centrosymmetry + Radon Equivariance",
        [
            "• L_tip(ΔE₀+E, ν) ≡ L_tip(ΔE₀−E, −ν) commutes with odd −γ_tip·ν across all 86 theories & broadenings.",
            "• Orthogonal PH + Radon repair recovers warps template-free.",
        ],
        accent_color=C_STEEL, bg_color=C_CARD,
    )
    _add_card(
        s1, 0.35 + 2 * (cw + gap), cy, cw, ch_,
        "Complete Dev Rescue (Zero Regressions)",
        [
            "• All 9/9 baseline dev failures collapse to Rank 1 exact (r: 0.51–0.75 → 0.94–0.99; P = 1.000).",
            "• 0/51 regressions on easy/noisy-tip/warm-broad spectra.",
        ],
        accent_color=C_TEAL, bg_color=C_MINT,
    )
    _add_footer(s1, footer_text)

    # =========================================================================
    # SLIDE 2: Competing Paradigms & Audited Benchmarks (Fig 2)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    _set_bg(s2, C_BG)
    _add_header(
        s2,
        "Dual Independent Paradigms Achieve 100% Held-Out & OOD Accuracy",
        "Cross-validating Physics Wiener / Interval-LP Profile-Likelihood against 50 ms Zero-Template Amortized SBI",
        2,
    )
    # Left executive summary column (3.78" wide) + Right hero Fig 2 (8.68" wide)
    lx, lw = 0.35, 3.82
    _add_card(
        s2, lx, 1.04, lw, 1.44,
        "Paradigm A: Profile-Likelihood (4T)",
        [
            "• Joint (I, dI/dV) Wiener fusion (σ_I ≥ 2.5 pA) & analytical (C_j, r_cf, τ) projection (~725 ms/spec).",
            "• Pure-dI/dV + HiGHS Voronoi-LP gate snapper (~900–1200 ms/spec; R² med = 0.9994).",
        ],
        accent_color=C_STEEL, bg_color=C_CARD, head_pt=10.2, body_pt=8.7,
    )
    _add_card(
        s2, lx, 2.60, lw, 1.48,
        "Paradigm B: Zero-Template SBI (50 ms, 1T)",
        [
            "• Pixel-free Mellin/reset-ratio RFF + Fisher low-rank Student-t subspaces + ResMLPs (>50× less CPU).",
            "• Trained on 15,480 fresh domain-randomized simulations (strictly disjoint seeds, 2–15 pA σ_I).",
        ],
        accent_color=C_ACCENT, bg_color=C_WARM, head_pt=10.2, body_pt=8.7,
    )
    _add_card(
        s2, lx, 4.20, lw, 1.48,
        "Audited Leak-Free Scores (0 Regressions)",
        [
            "• SBI: 60/60 dev, 288/288 val_indep, 192/192 calib_indep, 144/144 val_ood (vs. 50.7% baseline).",
            "• current = None check: 492/492 exact (zero σ_I = 0 artifact reliance).",
        ],
        accent_color=C_TEAL, bg_color=C_MINT, head_pt=10.2, body_pt=8.7,
    )
    _add_card(
        s2, lx, 5.80, lw, 1.24,
        "Blind 240-Test 3-Solver Consensus",
        [
            "• 240/240 (100.0% exact) blind agreement across all 3 independent solvers (valid CSV, 0 errors).",
            "• Reported strictly as cross-paradigm consistency.",
        ],
        accent_color=C_PURP, bg_color=C_LILAC, head_pt=10.2, body_pt=8.7,
    )
    _add_image_fit(s2, REPO_ROOT / "figures/fig2_benchmark_comparison.png", 4.32, 1.02, 8.66, 6.02, border=True)
    _add_footer(s2, footer_text)

    # =========================================================================
    # SLIDE 3: Bayes Decision Bridge & Physical Identifiability (Fig 3)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    _set_bg(s3, C_BG)
    _add_header(
        s3,
        "126-Lattice Bayes Decision Rule & Physical Identifiability Hierarchy",
        "Equivariant calibration precision, 1/ε interaction compression at high ε, and remote-band leverage",
        3,
    )
    _add_image_fit(s3, REPO_ROOT / "figures/fig3_parameter_identifiability.png", 0.35, 1.04, 12.63, 4.44, border=True)

    _add_card(
        s3, 0.35, cy, cw, ch_,
        "20–40× Template-Free Calibration Reduction",
        [
            "• At Hard 2× mixed distortion: |ΔV_CNP| = 0.028 V, |Δc_nl| = 0.0051 V/ν², |ΔE₀| = 0.040 mV, |Δγ_eq| = 0.099 meV/ν.",
            "• PH symmetry r_med = 0.993; val_ood min r = 0.963.",
        ],
        accent_color=C_STEEL, bg_color=C_CARD,
    )
    _add_card(
        s3, 0.35 + cw + gap, cy, cw, ch_,
        "126-Lattice Odd-ε Bridge Utility (+4–7%)",
        [
            "• 44/86 cascades (w₀/w₁ ∈ {0.7, 0.9}) have even ε only; odd ε ∈ {5, 7, 9} bridges cover both ε ± 1.",
            "• Beats MAP by +4.4% (S2), +7.0% (S3), +6.4% (S4); H(p) flags ε ≥ 8 compression (|∂_εU₁| ∝ ε⁻²).",
        ],
        accent_color=C_ACCENT, bg_color=C_WARM,
    )
    _add_card(
        s3, 0.35 + 2 * (cw + gap), cy, cw, ch_,
        "Remote-Band Leverage (|V_b| > 25 mV)",
        [
            "• Log-spectral hierarchy: w₀/w₁ > θ > ε; 47–61% of contrast sits in Hubbard / remote Γ₃ bands (|V_b| > 25 mV).",
            "• Baseline's |V_b| ≤ 60 mV cutoff discards 6–10% of contrast.",
        ],
        accent_color=C_PURP, bg_color=C_LILAC,
    )
    _add_footer(s3, footer_text)

    # =========================================================================
    # SLIDE 4: Real STM Physics, CT-QMC Bias & Theory-vs-Warp Separation (Fig 4)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    _set_bg(s4, C_BG)
    _add_header(
        s4,
        "Beyond the Benchmark: CT-QMC Theory Bias & Blind Real-STM Inversion",
        "Separating converged instrumental calibration warps from genuine many-body physics discrepancies",
        4,
    )
    _add_card(
        s4, lx, 1.04, lw, 1.44,
        "CT-QMC vs. IPT Systematic Bias (Fig 4a–b)",
        [
            "• IPT shrinks pinned windows 2.13× (2.5 vs. 5.33 ν) and doubles the CNP gap (54 vs. 27 meV).",
            "• Inverting CT-QMC through IPT biases (Δθ ≈ −0.04°, Δε ≈ +2.6..+3.95), confirmed by Physics & SBI.",
        ],
        accent_color=C_STEEL, bg_color=C_CARD, head_pt=10.2, body_pt=8.7,
    )
    _add_card(
        s4, lx, 2.60, lw, 1.50,
        "Witnessed Blind Real-STM & μ(ν) (Fig 4c)",
        [
            "• SHA-256 frozen pre-unblinding: Wong 2020 1.049°/1.062° (pub 1.06°); 3a 0 T AB-site 1.054° (pub 1.05°).",
            "• Exact q=0 capacitor gauge μ_int = μ − V(0)ν cuts Zhang 2026 RMSE 30.2 → 3.61 meV (exact 1.06°!).",
        ],
        accent_color=C_TEAL, bg_color=C_MINT, head_pt=10.2, body_pt=8.7,
    )
    _add_card(
        s4, lx, 4.22, lw, 1.40,
        "Tangent-Space Residual Split (Fig 4d–e)",
        [
            "• Calibration warps converge cleanly on real STM (<2.5% warp-tangent residual).",
            "• 66.5–82.6% of total 29–50% real residual is coherent many-body mismatch (PH asymmetry, K-IVC, strain).",
        ],
        accent_color=C_ACCENT, bg_color=C_WARM, head_pt=10.2, body_pt=8.7,
    )
    _add_card(
        s4, lx, 5.74, lw, 1.30,
        "Robust vs. Confounded Hierarchy",
        [
            "• Robust: dimensionless warps, PH asymmetry A_PH, QMC-corrected θ (|V_b| ≥ 60 mV), capacitor-gauge μ(ν).",
            "• Confounded: absolute ε (low/high-E screening tension) & narrow-bias (|V_b| ≤ 40 mV) (θ, w₀/w₁).",
        ],
        accent_color=C_PURP, bg_color=C_LILAC, head_pt=10.2, body_pt=8.7,
    )
    _add_image_fit(s4, REPO_ROOT / "figures/fig4_real_stm_and_qmc.png", 4.32, 1.02, 8.66, 6.02, border=True)
    _add_footer(s4, footer_text)

    out_pptx.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_pptx))
    print(f"[slides] Saved {out_pptx} ({out_pptx.stat().st_size / 1024:.1f} KB, slides={len(prs.slides)})")
    assert len(prs.slides) == 4


if __name__ == "__main__":
    build_deck(REPO_ROOT / "docs/presentation_slides.pptx")
