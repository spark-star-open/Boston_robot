"""Surgically patch the user-edited PPF_ICP_Improvement_Report.pptx with 100-instance data."""
from __future__ import annotations

import shutil
from pathlib import Path

from pptx import Presentation

ROOT = Path(__file__).resolve().parent.parent
PPT_PATH = ROOT / "PPF_ICP_Improvement_Report.pptx"
BAK_PATH = ROOT / "PPF_ICP_Improvement_Report.bak.pptx"
ASSETS = ROOT / "results" / "ppt_assets"


def replace_text_in_slide(slide, replacements: list[tuple[str, str]]) -> int:
    count = 0
    for sh in slide.shapes:
        if sh.has_text_frame:
            for p in sh.text_frame.paragraphs:
                for run in p.runs:
                    for old, new in replacements:
                        if old in run.text:
                            run.text = run.text.replace(old, new)
                            count += 1
    return count


def replace_picture_blob(slide, new_img_path: Path) -> bool:
    blob = new_img_path.read_bytes()
    for sh in slide.shapes:
        if sh.shape_type == 13:  # PICTURE
            rId = sh._element.blipFill.blip.rEmbed
            img_part = slide.part.related_part(rId)
            img_part._blob = blob
            return True
    return False


def main() -> int:
    if not BAK_PATH.exists():
        shutil.copy2(PPT_PATH, BAK_PATH)
    prs = Presentation(str(BAK_PATH))

    # Slide 3 (index 2)
    replace_text_in_slide(prs.slides[2], [
        ("30-Instance Diagnosis", "100-Instance Diagnosis"),
        ("30 instances across 4 scenes", "100 instances across 12 scenes"),
        ("(symmetric, asymmetric & occluded)", "(65 high-vis + 35 occluded)"),
    ])

    # Slide 4 (index 3)
    replace_text_in_slide(prs.slides[3], [
        ("20 / 30 Instances", "66 / 100 Instances"),
        ("20 / 30 Stuck or Worse", "66 / 100 Stuck or Worse"),
        ("6 degraded, 14 unchanged;\nonly 10 improved vs PPF Top-1", "28 degraded, 38 unchanged;\nonly 34 improved vs PPF Top-1"),
        ("13.25 → 13.66 mm", "14.50 → 16.27 mm"),
        ("33.3% Occluded Recall", "68.6% → 60.0% Occluded"),
        ("Zero recovery on occluded parts\n(visib_fract < 0.85)", "BaseICP actually DROPPED\nrecall on occluded parts (n=35)"),
        ("30 T-LESS PrimeSense instances (Scenes 1, 2, 5, 8)", "100 T-LESS PrimeSense instances (Scenes 1–12; 65 high-vis + 35 occluded)"),
    ])
    replace_picture_blob(prs.slides[3], ASSETS / "chart_base_delta.png")

    # Slide 6 (index 5): minor spacing fix
    replace_text_in_slide(prs.slides[5], [
        ("1.Cloud Cleaning", "1. Cloud Cleaning"),
        ("2.Visible Culling", "2. Visible Culling"),
        ("3.Hybrid Pt2Plane", "3. Hybrid Pt2Plane"),
        ("4.2D/3D Re-Score", "4. 2D/3D Re-Score"),
    ])

    # Slide 10 (index 9)
    replace_text_in_slide(prs.slides[9], [
        ("30 T-LESS instances across Scenes 1, 2, 5, 8", "100 T-LESS instances across Scenes 1–12 (65 high-vis + 35 occluded)"),
        ("36.6% & Hits 93.3% Recall", "38.9% & Hits 94.0% Recall"),
        ("8.66 mm  (-36.6%)", "9.94 mm  (-38.9%)"),
        ("(vs 13.66 mm BaseICP)", "(vs 16.27 mm BaseICP)"),
        ("4.35 mm  (-39.5%)", "4.94 mm  (-29.1%)"),
        ("(vs 7.19 mm BaseICP)", "(vs 6.97 mm BaseICP)"),
        ("93.3%  Recall@0.1d", "94.0%  Recall@0.1d"),
        ("28 / 30 passed (100% occluded)", "94 / 100 passed (91.4% occluded)"),
    ])
    replace_picture_blob(prs.slides[9], ASSETS / "chart_ablation.png")

    # Slide 11 (index 10)
    replace_text_in_slide(prs.slides[10], [
        ("• s1 obj25: 12.9 → 8.8 mm\n\n"
         "• s1 obj29: 13.7 → 12.2 mm\n\n"
         "• s5 obj09: 10.8 → 7.3 mm\n\n"
         "• s5 obj04: 12.9 → 8.6 mm\n\n"
         "• Occluded: 33.3% → 100%",
         "• s3 obj18: 11.6 → 6.9 mm\n\n"
         "• s6 obj11: 13.0 → 5.5 mm\n\n"
         "• s1 obj25: 12.9 → 8.8 mm\n\n"
         "• s5 obj09: 10.8 → 7.3 mm\n\n"
         "• Occluded: 60.0% → 91.4%"),
    ])
    replace_picture_blob(prs.slides[10], ASSETS / "chart_2d3d_stratified.png")

    # Slide 13 (index 12): table + footer
    s13 = prs.slides[12]
    replace_text_in_slide(s13, [
        ("Full 30-instance benchmark summary", "Full 100-instance benchmark summary"),
    ])
    new_table = [
        ["Metric", "PPF Top-1", "BaseICP (Pt2Pt)", "Imp3D (Top-8)", "Imp2D3D (Proposed)"],
        ["Mean ADD(-S)", "9.56 mm", "9.24 mm", "6.25 mm", "6.08 mm  (-34%)"],
        ["Median ADD(-S)", "7.69 mm", "6.97 mm", "5.35 mm", "4.94 mm  (-29%)"],
        ["Mean Translation", "14.50 mm", "16.27 mm (worse)", "10.40 mm", "9.94 mm  (-39%)"],
        ["Recall @ 0.1d", "78.0%", "80.0%", "90.0%", "94.0%"],
        ["Occluded Recall (n=35)", "68.6%", "60.0% (worse)", "85.7%", "91.4%"],
    ]
    for sh in s13.shapes:
        if sh.has_table:
            tbl = sh.table
            for r_idx, row_vals in enumerate(new_table):
                for c_idx, val in enumerate(row_vals):
                    cell = tbl.cell(r_idx, c_idx)
                    if cell.text_frame.paragraphs and cell.text_frame.paragraphs[0].runs:
                        cell.text_frame.paragraphs[0].runs[0].text = val

    # Slide 14 (index 13)
    replace_text_in_slide(prs.slides[13], [
        ("Remaining 2 / 30 failures", "Remaining 6 / 100 failures"),
        ("~35.", "~35°."),
    ])

    prs.save(str(PPT_PATH))
    print(f"Patched {PPT_PATH} successfully (backup at {BAK_PATH})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
