"""Build a 15-slide presentation (~17-minute talk) matching the user's template style."""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "results" / "ppt_assets"
VIS = ROOT / "results" / "vis_tless_cases"
OUT_PPT = ROOT / "results" / "PPF_ICP_Improvement_Report.pptx"

NAVY = RGBColor(0x1A, 0x3B, 0x70)
DARK_TEXT = RGBColor(0x1B, 0x2A, 0x4A)
TEAL = RGBColor(0x00, 0x8B, 0x8B)
ICE_BG = RGBColor(0xF4, 0xF7, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
MUTED = RGBColor(0x5C, 0x6B, 0x80)
DASH_BORDER = RGBColor(0x9E, 0xB2, 0xD1)
RED_ACCENT = RGBColor(0xC9, 0x4A, 0x4A)

FONT_TITLE = "Georgia"
FONT_BODY = "Georgia"
TOTAL_SLIDES = 15

NAV_ITEMS = [
    "01  Why ICP Fails",
    "02  Imp2D3D Method",
    "03  Results & Ablation",
    "04  Limits & Next",
]


def set_text(tf, text: str, size: int, bold: bool = False, color: RGBColor = DARK_TEXT,
             align=PP_ALIGN.LEFT, font: str = FONT_BODY):
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    return p


def add_nav_bar(slide, active_idx: int, page_num: int, source_text: str = ""):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.82))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    start_x = 1.5
    slot_w = 2.85
    for i, label in enumerate(NAV_ITEMS):
        x = start_x + i * slot_w
        if i == active_idx:
            pill = slide.shapes.add_shape(
                MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(0.14), Inches(2.65), Inches(0.54)
            )
            pill.fill.solid()
            pill.fill.fore_color.rgb = WHITE
            pill.line.fill.background()
            set_text(pill.text_frame, label, size=14, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
        else:
            tb = slide.shapes.add_textbox(Inches(x), Inches(0.18), Inches(2.65), Inches(0.46))
            set_text(tb.text_frame, label, size=14, bold=False, color=WHITE, align=PP_ALIGN.CENTER)

    if source_text:
        sb = slide.shapes.add_textbox(Inches(0.55), Inches(7.05), Inches(10.5), Inches(0.32))
        p = set_text(sb.text_frame, source_text, size=11, bold=False, color=MUTED)
        p.runs[0].font.italic = True

    pb = slide.shapes.add_textbox(Inches(12.0), Inches(7.05), Inches(0.9), Inches(0.32))
    set_text(pb.text_frame, f"{page_num} / {TOTAL_SLIDES}", size=12, bold=True, color=NAVY, align=PP_ALIGN.RIGHT)


def add_headline(slide, text: str):
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.95), Inches(12.2), Inches(0.62))
    set_text(tb.text_frame, f"➤  {text}", size=24, bold=True, color=NAVY, font=FONT_TITLE)


def add_card(slide, x: float, y: float, w: float, h: float, fill: RGBColor = ICE_BG,
             border: RGBColor = NAVY, dashed: bool = False, badge: str | None = None):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.adjustments[0] = 0.05
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = border
    shape.line.width = Pt(1.5)
    if dashed:
        shape.line.dash_style = MSO_LINE_DASH_STYLE.DASH

    if badge:
        bw = min(w * 0.78, 3.8)
        bh = 0.36
        bx = x + (w - bw) / 2
        by = y - bh / 2
        b = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(bx), Inches(by), Inches(bw), Inches(bh))
        b.adjustments[0] = 0.2
        b.fill.solid()
        b.fill.fore_color.rgb = NAVY
        b.line.fill.background()
        set_text(b.text_frame, badge, size=12, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    return shape


def add_kpi_card(slide, x: float, y: float, w: float, h: float, big: str, sub: str,
                 big_color: RGBColor = NAVY):
    add_card(slide, x, y, w, h, fill=ICE_BG, border=NAVY)
    tb = slide.shapes.add_textbox(Inches(x + 0.18), Inches(y + 0.14), Inches(w - 0.36), Inches(h - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = big
    r0.font.name = FONT_TITLE
    r0.font.size = Pt(28)
    r0.font.bold = True
    r0.font.color.rgb = big_color

    p1 = tf.add_paragraph()
    p1.space_before = Pt(4)
    r1 = p1.add_run()
    r1.text = sub
    r1.font.name = FONT_BODY
    r1.font.size = Pt(15)
    r1.font.color.rgb = DARK_TEXT


def build_deck():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================
    # SLIDE 1: COVER
    # =========================================================
    s1 = prs.slides.add_slide(blank)
    bot = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(3.85), Inches(13.333), Inches(3.65))
    bot.fill.solid()
    bot.fill.fore_color.rgb = NAVY
    bot.line.fill.background()

    tb_t = s1.shapes.add_textbox(Inches(0.65), Inches(1.50), Inches(6.5), Inches(2.1))
    tf_t = tb_t.text_frame
    tf_t.word_wrap = True
    r0 = tf_t.paragraphs[0].add_run()
    r0.text = "3D Object Pose Estimation:\nWhy ICP Fails & How Imp2D3D Fixes It"
    r0.font.name = FONT_TITLE
    r0.font.size = Pt(31)
    r0.font.bold = True
    r0.font.color.rgb = NAVY

    tb_sub = s1.shapes.add_textbox(Inches(0.65), Inches(4.40), Inches(6.2), Inches(1.6))
    tf_s = tb_sub.text_frame
    tf_s.word_wrap = True
    rs = tf_s.paragraphs[0].add_run()
    rs.text = "PPF + Robust 2D/3D Verification on T-LESS\n\nFrom 3-View Hypothesis to 100-Instance Validation"
    rs.font.name = FONT_BODY
    rs.font.size = Pt(19)
    rs.font.bold = True
    rs.font.color.rgb = WHITE

    tb_f = s1.shapes.add_textbox(Inches(0.65), Inches(6.85), Inches(12.0), Inches(0.4))
    set_text(tb_f.text_frame, "T-LESS PrimeSense RGB-D Benchmark  |  December 2026", size=14, color=WHITE)

    frame = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(7.35), Inches(0.65), Inches(5.35), Inches(6.15))
    frame.fill.solid()
    frame.fill.fore_color.rgb = WHITE
    frame.line.color.rgb = DASH_BORDER
    frame.line.width = Pt(1.5)
    s1.shapes.add_picture(str(ASSETS / "hero_3d.png"), Inches(7.50), Inches(0.82), width=Inches(5.05))

    # =========================================================
    # SLIDE 2: CONTENTS
    # =========================================================
    s2 = prs.slides.add_slide(blank)
    left_nav = s2.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(4.0), Inches(7.5))
    left_nav.fill.solid()
    left_nav.fill.fore_color.rgb = NAVY
    left_nav.line.fill.background()

    tb_c = s2.shapes.add_textbox(Inches(0.5), Inches(3.2), Inches(3.0), Inches(1.0))
    set_text(tb_c.text_frame, "CONTENTS", size=34, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

    toc_titles = [
        "Why Baseline ICP Fails",
        "How Imp2D3D Fixes It",
        "Ablation & Visual Results",
        "Limitations & Next Steps",
    ]
    for i, title in enumerate(toc_titles):
        y = 1.35 + i * 1.35
        badge = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(5.5), Inches(y), Inches(0.95), Inches(0.95))
        badge.adjustments[0] = 0.12
        badge.fill.solid()
        badge.fill.fore_color.rgb = NAVY
        badge.line.fill.background()
        badge.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        set_text(badge.text_frame, f"0{i+1}", size=24, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

        tb_i = s2.shapes.add_textbox(Inches(6.75), Inches(y + 0.18), Inches(5.8), Inches(0.6))
        set_text(tb_i.text_frame, title, size=24, bold=True, color=NAVY)

    pb2 = s2.shapes.add_textbox(Inches(12.0), Inches(7.05), Inches(0.9), Inches(0.32))
    set_text(pb2.text_frame, f"2 / {TOTAL_SLIDES}", size=12, bold=True, color=NAVY, align=PP_ALIGN.RIGHT)

    # =========================================================
    # SLIDE 3: 01 BRIDGING FROM LAST WEEK -> OUR 30-INSTANCE BENCHMARK
    # =========================================================
    s3 = prs.slides.add_slide(blank)
    add_nav_bar(s3, 0, 3, "Dataset: T-LESS PrimeSense (models_cad + test_primesense)")
    add_headline(s3, "From 3-View Observation to Systematic 100-Instance Diagnosis")

    add_card(s3, 0.55, 1.90, 5.85, 3.65, fill=ICE_BG, border=NAVY, badge="LAST WEEK (TEAMMATE BASELINE)")
    tb3a = s3.shapes.add_textbox(Inches(0.80), Inches(2.38), Inches(5.35), Inches(2.9))
    tf3a = tb3a.text_frame
    tf3a.word_wrap = True
    r = tf3a.paragraphs[0].add_run()
    r.text = (
        "• Scope: 1 object (Obj 02) × 3 high-vis frames\n\n"
        "• Method: Trimmed Point-to-Point ICP (30%)\n\n"
        "• Finding: ICP worsened 5 / 6 runs;\n"
        "  root causes left as open hypotheses"
    )
    r.font.name = FONT_BODY
    r.font.size = Pt(17)
    r.font.color.rgb = DARK_TEXT

    add_card(s3, 6.93, 1.90, 5.85, 3.65, fill=ICE_BG, border=TEAL, badge="THIS WEEK (OUR CONTRIBUTION)")
    tb3b = s3.shapes.add_textbox(Inches(7.18), Inches(2.38), Inches(5.35), Inches(2.9))
    tf3b = tb3b.text_frame
    tf3b.word_wrap = True
    r = tf3b.paragraphs[0].add_run()
    r.text = (
        "• Scope: 100 instances across 12 scenes\n"
        "  (65 high-vis + 35 occluded)\n\n"
        "• Method: 4-stage Imp2D3D pipeline\n\n"
        "• Proof: Full 5-method ablation + overlays"
    )
    r.font.name = FONT_BODY
    r.font.size = Pt(17)
    r.font.bold = True
    r.font.color.rgb = NAVY

    c3 = add_card(s3, 0.55, 5.85, 12.23, 0.90, fill=NAVY, border=NAVY)
    set_text(c3.text_frame, "Core Question: Why does adding standard ICP fail to improve PPF poses—and how do we fix it?",
             size=18, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

    # =========================================================
    # SLIDE 4: 01 QUANTITATIVE DIAGNOSIS (20/30 STUCK OR WORSE)
    # =========================================================
    s4 = prs.slides.add_slide(blank)
    add_nav_bar(s4, 0, 4, "Evaluated on 100 T-LESS PrimeSense instances (Scenes 1–12; 65 high-vis + 35 occluded)")
    add_headline(s4, "Baseline Point-to-Point ICP Fails on 66 / 100 Instances")

    add_kpi_card(s4, 0.55, 1.85, 4.1, 1.55, "66 / 100 Stuck or Worse",
                 "28 degraded, 38 unchanged;\nonly 34 improved vs PPF Top-1", RED_ACCENT)
    add_kpi_card(s4, 0.55, 3.60, 4.1, 1.55, "14.50 → 16.27 mm",
                 "Mean translation error worsened\nafter adding Baseline ICP", RED_ACCENT)
    add_kpi_card(s4, 0.55, 5.35, 4.1, 1.50, "68.6% → 60.0% Occluded",
                 "Baseline ICP actually DROPPED\nrecall on occluded parts (n=35)", RED_ACCENT)

    add_card(s4, 4.95, 1.85, 7.85, 5.0, fill=WHITE, border=DASH_BORDER, dashed=True)
    s4.shapes.add_picture(str(ASSETS / "chart_base_delta.png"), Inches(5.08), Inches(1.98), width=Inches(7.58))

    # =========================================================
    # SLIDE 5: 01 VISUAL PROOF OF BASELINE ICP FAILURE
    # =========================================================
    s5 = prs.slides.add_slide(blank)
    add_nav_bar(s5, 0, 5, "Visual overlay: Green = Ground Truth, Orange = PPF, Blue = BaseICP, Magenta = Imp2D3D")
    add_headline(s5, "Visual Proof: Backside Pull & Occlusion Traps")

    add_card(s5, 0.55, 1.72, 12.23, 2.15, fill=WHITE, border=DASH_BORDER, dashed=True)
    s5.shapes.add_picture(str(VIS / "case_s01_f001_obj02.png"), Inches(1.45), Inches(1.82), height=Inches(1.95))

    add_card(s5, 0.55, 4.00, 12.23, 2.15, fill=WHITE, border=DASH_BORDER, dashed=True)
    s5.shapes.add_picture(str(VIS / "case_s05_f007_obj27.png"), Inches(1.45), Inches(4.10), height=Inches(1.95))

    c5a = add_card(s5, 0.55, 6.28, 5.95, 0.65, fill=ICE_BG, border=NAVY)
    set_text(c5a.text_frame, "Backside Pull: Full CAD model drags Obj02 off-center (4.39 → 6.32 mm)",
             size=13, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    c5b = add_card(s5, 6.83, 6.28, 5.95, 0.65, fill=ICE_BG, border=NAVY)
    set_text(c5b.text_frame, "Top-1 Local Trap: PPF starts 28.2 mm off on Obj27; BaseICP stays stuck",
             size=13, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

    # =========================================================
    # SLIDE 6: 02 OVERVIEW OF IMP2D3D PIPELINE
    # =========================================================
    s6 = prs.slides.add_slide(blank)
    add_nav_bar(s6, 1, 6, "Inspired by Drost (2010), Chen & Medioni (1992), Rusinkiewicz (2001), Aldoma (2012)")
    add_headline(s6, "Our Solution: 4-Stage Imp2D3D Registration & Verification")

    steps = [
        ("1. Cloud Cleaning", "Erode mask (2 px)\n+ k-NN SOR filter\nDrops flying pixels", ICE_BG, NAVY),
        ("2. Visible Culling", "Keep front-facing\nmodel normals only\nStops backside pull", ICE_BG, NAVY),
        ("3. Hybrid Pt2Plane", "Coarse-to-Fine + Tukey\n+ 0.08 Pt2Pt anchor\nPrevents flat sliding", ICE_BG, NAVY),
        ("4. 2D/3D Re-Score", "Top-8 PPF hypotheses\n2D Mask IoU + Z-buffer\nPenalizes penetration", NAVY, WHITE),
    ]
    for i, (st_title, st_body, bg_c, fg_c) in enumerate(steps):
        x = 0.55 + i * 3.15
        add_card(s6, x, 1.85, 2.85, 2.55, fill=bg_c, border=NAVY)
        tb = s6.shapes.add_textbox(Inches(x + 0.14), Inches(2.02), Inches(2.57), Inches(2.2))
        tf = tb.text_frame
        tf.word_wrap = True
        r0 = tf.paragraphs[0].add_run()
        r0.text = st_title
        r0.font.name = FONT_TITLE
        r0.font.size = Pt(19)
        r0.font.bold = True
        r0.font.color.rgb = fg_c

        p1 = tf.add_paragraph()
        p1.space_before = Pt(12)
        r1 = p1.add_run()
        r1.text = st_body
        r1.font.name = FONT_BODY
        r1.font.size = Pt(15)
        r1.font.color.rgb = fg_c

        if i < 3:
            arr = s6.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.89), Inches(2.96), Inches(0.22), Inches(0.32))
            arr.fill.solid()
            arr.fill.fore_color.rgb = TEAL
            arr.line.fill.background()

    add_card(s6, 0.55, 4.75, 12.23, 2.0, fill=ICE_BG, border=TEAL, badge="DESIGN PRINCIPLE: FIX ONE ROOT CAUSE PER STAGE")
    tb6 = s6.shapes.add_textbox(Inches(0.85), Inches(5.15), Inches(11.6), Inches(1.4))
    tf6 = tb6.text_frame
    tf6.word_wrap = True
    r6 = tf6.paragraphs[0].add_run()
    r6.text = (
        "• Stage 1 & 2 align the observation and model representations (single-view visible geometry only)\n"
        "• Stage 3 replaces fragile L2 Point-to-Point with regularized, outlier-immune Point-to-Plane\n"
        "• Stage 4 breaks PPF local-minimum traps by refining Top-8 candidates and verifying in 2D + 3D"
    )
    r6.font.name = FONT_BODY
    r6.font.size = Pt(16)
    r6.font.color.rgb = DARK_TEXT

    # =========================================================
    # SLIDE 7: 02 STAGE 1 & 2 DEEP DIVE (CLEANING + VISIBLE CULLING)
    # =========================================================
    s7 = prs.slides.add_slide(blank)
    add_nav_bar(s7, 1, 7, "Single-view visibility culling + PrimeSense edge-noise removal")
    add_headline(s7, "Stage 1 & 2: Clean Scene Cloud + Dynamic Visible-Surface Culling")

    add_card(s7, 0.55, 1.80, 8.10, 4.30, fill=WHITE, border=DASH_BORDER, dashed=True)
    s7.shapes.add_picture(str(ASSETS / "fig_visible_culling.png"), Inches(0.66), Inches(1.98), width=Inches(7.88))

    add_card(s7, 8.88, 1.80, 3.90, 2.05, fill=ICE_BG, border=NAVY, badge="1. SCENE CLOUD CLEANING")
    tb7a = s7.shapes.add_textbox(Inches(9.05), Inches(2.22), Inches(3.56), Inches(1.5))
    set_text(tb7a.text_frame, "• Erode mask_visib by 2 px\n• k-NN SOR (k=10, 1.5σ)\n• Removes flying pixels at edges",
             size=15, color=DARK_TEXT)

    add_card(s7, 8.88, 4.05, 3.90, 2.05, fill=ICE_BG, border=TEAL, badge="2. VISIBLE CULLING")
    tb7b = s7.shapes.add_textbox(Inches(9.05), Inches(4.47), Inches(3.56), Inches(1.5))
    set_text(tb7b.text_frame, "• Keep dot(n_cam, −ray) > 0.05\n• Updated at every ICP step\n• Stops backside drift on Obj02",
             size=15, color=DARK_TEXT)

    c7 = add_card(s7, 0.55, 6.26, 12.23, 0.62, fill=ICE_BG, border=NAVY)
    set_text(c7.text_frame, "Key Insight: A depth camera only sees ~45–55% of a 3D CAD object—matching the full model introduces false attraction.",
             size=14, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

    # =========================================================
    # SLIDE 8: 02 STAGE 3 DEEP DIVE (HYBRID PT2PLANE + TUKEY)
    # =========================================================
    s8 = prs.slides.add_slide(blank)
    add_nav_bar(s8, 1, 8, "Chen & Medioni (1992) + Tukey IRLS + Point-to-Point regularization")
    add_headline(s8, "Stage 3: Hybrid Point-to-Plane + Tukey Biweight IRLS")

    add_card(s8, 0.55, 1.80, 8.10, 4.10, fill=WHITE, border=DASH_BORDER, dashed=True)
    s8.shapes.add_picture(str(ASSETS / "fig_tukey_schedule.png"), Inches(0.66), Inches(2.02), width=Inches(7.88))

    add_card(s8, 8.88, 1.80, 3.90, 1.92, fill=ICE_BG, border=NAVY, badge="TUKEY ROBUST KERNEL")
    tb8a = s8.shapes.add_textbox(Inches(9.05), Inches(2.20), Inches(3.56), Inches(1.4))
    set_text(tb8a.text_frame, "• Residuals > k get zero weight\n• Normal filter: cos(n_m, n_s) > 0.35\n• Immune to occlusion clutter",
             size=15, color=DARK_TEXT)

    add_card(s8, 8.88, 3.98, 3.90, 1.92, fill=ICE_BG, border=TEAL, badge="HYBRID ANCHOR (0.08)")
    tb8b = s8.shapes.add_textbox(Inches(9.05), Inches(4.38), Inches(3.56), Inches(1.4))
    set_text(tb8b.text_frame, "• Pure Pt2Plane slides on flats\n• Adding 0.08 Pt2Pt anchors pose\n• Fixed Obj04: 27.3 → 8.6 mm",
             size=15, bold=True, color=NAVY)

    c8 = add_card(s8, 0.55, 6.12, 12.23, 0.72, fill=ICE_BG, border=NAVY)
    set_text(c8.text_frame, "Coarse-to-Fine Schedule: 0.18d (12 iters) → 0.08d (12 iters) → 0.035d (15 iters) recovers large initial PPF errors.",
             size=15, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

    # =========================================================
    # SLIDE 9: 02 STAGE 4 DEEP DIVE (2D SILHOUETTE + Z-BUFFER)
    # =========================================================
    s9 = prs.slides.add_slide(blank)
    add_nav_bar(s9, 1, 9, "Global hypothesis verification inspired by Aldoma et al. (ECCV 2012)")
    add_headline(s9, "Stage 4: Top-K Hypotheses + 2D Silhouette IoU & Z-Buffer Verification")

    add_card(s9, 0.55, 1.85, 5.95, 2.35, fill=ICE_BG, border=NAVY, badge="WHY 3D-ONLY SCORING IS NOT ENOUGH")
    tb9a = s9.shapes.add_textbox(Inches(0.75), Inches(2.28), Inches(5.55), Inches(1.75))
    set_text(tb9a.text_frame,
             "• In symmetric parts (Obj01, Obj04), wrong hypotheses\n  can still match a flat face in 3D\n• Result: 3D-only scoring picked 19–23 mm shifted poses",
             size=16, color=DARK_TEXT)

    add_card(s9, 6.83, 1.85, 5.95, 2.35, fill=ICE_BG, border=TEAL, badge="FAST Z-BUFFER PROJECTION (< 1 MS)")
    tb9b = s9.shapes.add_textbox(Inches(7.03), Inches(2.28), Inches(5.55), Inches(1.75))
    set_text(tb9b.text_frame,
             "• Project CAD points via cam_K + 3×3 dilate\n• Measure 2D Mask IoU & visible coverage\n• Zero OpenGL dependency (pure NumPy + OpenCV)",
             size=16, color=DARK_TEXT)

    add_card(s9, 0.55, 4.55, 12.23, 2.25, fill=NAVY, border=NAVY)
    tb9c = s9.shapes.add_textbox(Inches(0.85), Inches(4.78), Inches(11.6), Inches(1.8))
    tf9c = tb9c.text_frame
    tf9c.word_wrap = True
    r9 = tf9c.paragraphs[0].add_run()
    r9.text = (
        "Occlusion-Aware Physical Depth Rule (dz = z_rendered − z_observed):\n\n"
        "   1.  dz < −tol   (Rendered model floats IN FRONT of observed depth)  →  PENALIZED (Penetration)\n"
        "   2.  |dz| ≤ tol  (Inside visible mask)  →  REWARDED (Depth Inlier)\n"
        "   3.  dz > +tol   (Outside visible mask)  →  ALLOWED (Occluded by front object)"
    )
    r9.font.name = FONT_BODY
    r9.font.size = Pt(16)
    r9.font.bold = True
    r9.font.color.rgb = WHITE

    # =========================================================
    # SLIDE 10: 03 ABLATION RESULTS (5 METHODS)
    # =========================================================
    s10 = prs.slides.add_slide(blank)
    add_nav_bar(s10, 2, 10, "Results on 100 T-LESS instances across Scenes 1–12 (65 high-vis + 35 occluded)")
    add_headline(s10, "Imp2D3D Cuts Mean Translation Error by 38.9% & Hits 94.0% Recall")

    add_kpi_card(s10, 0.55, 1.85, 3.65, 1.55, "9.94 mm  (-38.9%)",
                 "Mean Translation Error\n(vs 16.27 mm BaseICP)", TEAL)
    add_kpi_card(s10, 0.55, 3.60, 3.65, 1.55, "4.94 mm  (-29.1%)",
                 "Median ADD(-S) Error\n(vs 6.97 mm BaseICP)", NAVY)
    add_kpi_card(s10, 0.55, 5.35, 3.65, 1.50, "94.0%  Recall@0.1d",
                 "94 / 100 passed (91.4% occluded)", TEAL)

    add_card(s10, 4.45, 1.85, 8.33, 5.0, fill=WHITE, border=DASH_BORDER, dashed=True)
    s10.shapes.add_picture(str(ASSETS / "chart_ablation.png"), Inches(4.56), Inches(2.05), width=Inches(8.1))

    # =========================================================
    # SLIDE 11: 03 STRATIFIED GAINS & 2D/3D FIXES
    # =========================================================
    s11 = prs.slides.add_slide(blank)
    add_nav_bar(s11, 2, 11, "2D/3D joint verification resolves 3D-only regressions on symmetric parts")
    add_headline(s11, "2D+3D Verification Fixes Symmetric Regressions & Rescues Occlusion")

    add_card(s11, 0.55, 1.78, 8.3, 4.35, fill=WHITE, border=DASH_BORDER, dashed=True)
    s11.shapes.add_picture(str(ASSETS / "chart_2d3d_stratified.png"), Inches(0.66), Inches(1.90), width=Inches(8.08))

    add_card(s11, 9.05, 1.78, 3.73, 4.35, fill=ICE_BG, border=NAVY, badge="KEY IMPROVEMENTS")
    tb11 = s11.shapes.add_textbox(Inches(9.22), Inches(2.22), Inches(3.4), Inches(3.75))
    set_text(tb11.text_frame,
             "• s3 obj18: 11.6 → 6.9 mm\n\n"
             "• s6 obj11: 13.0 → 5.5 mm\n\n"
             "• s1 obj25: 12.9 → 8.8 mm\n\n"
             "• s5 obj09: 10.8 → 7.3 mm\n\n"
             "• Occluded: 60.0% → 91.4%",
             size=16, bold=True, color=NAVY)

    c11 = add_card(s11, 0.55, 6.26, 12.23, 0.62, fill=ICE_BG, border=TEAL)
    set_text(c11.text_frame, "Takeaway: 2D silhouette IoU + depth penetration eliminates off-mask shifts that 3D-only scoring misses.",
             size=14, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

    # =========================================================
    # SLIDE 12: 03 VISUAL CASE STUDY (SUCCESS OVERLAYS)
    # =========================================================
    s12 = prs.slides.add_slide(blank)
    add_nav_bar(s12, 2, 12, "Green = GT, Orange = PPF Top-1, Blue = BaseICP, Magenta = Imp2D3D")
    add_headline(s12, "Visual Case Study: Pixel-Tight Alignment Across Scenes")

    add_card(s12, 0.55, 1.72, 12.23, 2.20, fill=WHITE, border=DASH_BORDER, dashed=True)
    s12.shapes.add_picture(str(VIS / "case_s01_f001_obj02.png"), Inches(1.45), Inches(1.83), height=Inches(1.98))

    add_card(s12, 0.55, 4.06, 12.23, 2.20, fill=WHITE, border=DASH_BORDER, dashed=True)
    s12.shapes.add_picture(str(VIS / "case_s05_f007_obj27.png"), Inches(1.45), Inches(4.17), height=Inches(1.98))

    c12 = add_card(s12, 0.55, 6.38, 12.23, 0.56, fill=ICE_BG, border=TEAL)
    set_text(c12.text_frame, "Top: Obj02 concentric lock (6.32 → 2.52 mm)   |   Bottom: Occluded Obj27 screw-holes & edges aligned (28.21 → 3.90 mm)",
             size=13, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

    # =========================================================
    # SLIDE 13: 03 COMPARISON TABLE (TEMPLATE SLIDE 8 STYLE)
    # =========================================================
    s13 = prs.slides.add_slide(blank)
    add_nav_bar(s13, 2, 13, "Full 100-instance benchmark summary (data: results/tless_ppf_icp_eval.json)")
    add_headline(s13, "Method Comparison: Consistent Gains Over PPF & Baseline ICP")

    rows, cols = 6, 5
    tbl_shape = s13.shapes.add_table(rows, cols, Inches(0.55), Inches(1.85), Inches(12.23), Inches(4.55))
    tbl = tbl_shape.table
    col_widths = [Inches(2.83), Inches(2.35), Inches(2.35), Inches(2.35), Inches(2.35)]
    for idx, w in enumerate(col_widths):
        tbl.columns[idx].width = w

    headers = ["Metric", "PPF Top-1", "BaseICP (Pt2Pt)", "Imp3D (Top-8)", "Imp2D3D (Proposed)"]
    table_data = [
        ["Mean ADD(-S)", "9.56 mm", "9.24 mm", "6.25 mm", "6.08 mm  (-34%)"],
        ["Median ADD(-S)", "7.69 mm", "6.97 mm", "5.35 mm", "4.94 mm  (-29%)"],
        ["Mean Translation", "14.50 mm", "16.27 mm (worse)", "10.40 mm", "9.94 mm  (-39%)"],
        ["Recall @ 0.1d", "78.0%", "80.0%", "90.0%", "94.0%"],
        ["Occluded Recall (n=35)", "68.6%", "60.0% (worse)", "85.7%", "91.4%"],
    ]

    for c, h in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = TEAL if c == 4 else NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        set_text(cell.text_frame, h, size=16, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

    for r_idx, row_vals in enumerate(table_data):
        for c_idx, val in enumerate(row_vals):
            cell = tbl.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            if c_idx == 4:
                cell.fill.fore_color.rgb = RGBColor(0xE6, 0xF4, 0xF4)
            elif r_idx % 2 == 0:
                cell.fill.fore_color.rgb = WHITE
            else:
                cell.fill.fore_color.rgb = ICE_BG
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            txt_c = TEAL if c_idx == 4 else (NAVY if c_idx == 0 else DARK_TEXT)
            set_text(cell.text_frame, val, size=16, bold=(c_idx in (0, 4)), color=txt_c, align=PP_ALIGN.CENTER)

    # =========================================================
    # SLIDE 14: 04 LIMITATIONS & NEXT STEPS
    # =========================================================
    s14 = prs.slides.add_slide(blank)
    add_nav_bar(s14, 3, 14, "Remaining 6 / 100 failures & metric insight from visual inspection")
    add_headline(s14, "Honest Limitations: Depth-Missing Pins, ADD-S Blind Spot & Masks")

    add_card(s14, 0.55, 1.75, 7.2, 2.35, fill=WHITE, border=DASH_BORDER, dashed=True)
    s14.shapes.add_picture(str(VIS / "case_s08_f001_obj22.png"), Inches(0.68), Inches(1.88), width=Inches(6.94))

    add_card(s14, 0.55, 4.30, 7.2, 2.35, fill=WHITE, border=DASH_BORDER, dashed=True)
    s14.shapes.add_picture(str(VIS / "case_s01_f001_obj25.png"), Inches(0.68), Inches(4.43), width=Inches(6.94))

    lim_cards = [
        ("1. Missing Metal Pins (Obj22)", "Shiny pins vanish in PrimeSense depth → 180° flip (47.4 mm). Fix: RGB edge / Colored ICP."),
        ("2. ADD-S Blind Spot (Obj25)", "8.82 mm passes 0.1d, yet visually rotated ~35°. Fix: Report MSSD + 2D IoU alongside ADD-S."),
        ("3. GT Mask & Speed", "Uses ground-truth mask_visib (~19s/inst in Python). Next: YOLO/SAM mask + C++/Open3D."),
    ]
    for i, (lt, lb) in enumerate(lim_cards):
        y = 1.75 + i * 1.68
        add_card(s14, 7.98, y, 4.80, 1.50, fill=ICE_BG, border=NAVY)
        tb = s14.shapes.add_textbox(Inches(8.15), Inches(y + 0.14), Inches(4.46), Inches(1.25))
        tf = tb.text_frame
        tf.word_wrap = True
        r0 = tf.paragraphs[0].add_run()
        r0.text = lt
        r0.font.name = FONT_TITLE
        r0.font.size = Pt(16)
        r0.font.bold = True
        r0.font.color.rgb = NAVY
        p1 = tf.add_paragraph()
        p1.space_before = Pt(4)
        r1 = p1.add_run()
        r1.text = lb
        r1.font.name = FONT_BODY
        r1.font.size = Pt(13)
        r1.font.color.rgb = DARK_TEXT

    # =========================================================
    # SLIDE 15: REFERENCES & THANK YOU
    # =========================================================
    s15 = prs.slides.add_slide(blank)
    top_bar = s15.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.65))
    top_bar.fill.solid()
    top_bar.fill.fore_color.rgb = NAVY
    top_bar.line.fill.background()
    tb_top = s15.shapes.add_textbox(Inches(0.55), Inches(0.15), Inches(10.0), Inches(0.38))
    set_text(tb_top.text_frame, "3D Object Pose Estimation  |  PPF + Imp2D3D on T-LESS", size=14, bold=True, color=WHITE)

    add_card(s15, 0.65, 0.95, 12.03, 2.75, fill=WHITE, border=DASH_BORDER, dashed=True)
    tb_ref = s15.shapes.add_textbox(Inches(0.9), Inches(1.12), Inches(11.5), Inches(2.45))
    tf_r = tb_ref.text_frame
    tf_r.word_wrap = True
    r0 = tf_r.paragraphs[0].add_run()
    r0.text = "➤  References"
    r0.font.name = FONT_TITLE
    r0.font.size = Pt(20)
    r0.font.bold = True
    r0.font.color.rgb = NAVY

    refs = (
        "[1] Drost, B., et al. (2010). Model Globally, Match Locally: Efficient and Robust 3D Object Recognition. CVPR.\n"
        "[2] Chen, Y., & Medioni, G. (1992). Object Modelling by Registration of Multiple Range Images. Image & Vision Computing.\n"
        "[3] Rusinkiewicz, S., & Levoy, M. (2001). Efficient Variants of the ICP Algorithm. 3DIM.\n"
        "[4] Aldoma, A., et al. (2012). A Global Hypotheses Verification Method for 3D Object Recognition. ECCV.\n"
        "[5] Vidal, J., et al. (2018). A Method for 6D Pose Estimation of Free-Form Rigid Objects Using Point Pair Features. Sensors."
    )
    p1 = tf_r.add_paragraph()
    p1.space_before = Pt(8)
    r1 = p1.add_run()
    r1.text = refs
    r1.font.name = FONT_BODY
    r1.font.size = Pt(13)
    r1.font.color.rgb = DARK_TEXT

    bot15 = s15.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(4.0), Inches(13.333), Inches(3.5))
    bot15.fill.solid()
    bot15.fill.fore_color.rgb = NAVY
    bot15.line.fill.background()
    tb_ty = s15.shapes.add_textbox(Inches(1.0), Inches(5.35), Inches(11.333), Inches(0.8))
    set_text(tb_ty.text_frame, "Thank You for Your Attention!", size=36, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

    OUT_PPT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPT))
    print(f"Saved 15-slide PPTX to {OUT_PPT}")


if __name__ == "__main__":
    build_deck()
