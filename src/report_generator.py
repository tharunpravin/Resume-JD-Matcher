"""
src/report_generator.py
-----------------------
Export match results to CSV or PDF.

CSV: Simple tabular format with score, matched/missing skills, entities.
PDF: Formatted report using fpdf2 (pure Python, no system dependencies).

Public API:
    export_csv(result, bias_result=None)  → bytes  (UTF-8 encoded CSV)
    export_pdf(result, bias_result=None)  → bytes  (PDF binary)
"""

import csv
import io
import logging
from datetime import datetime
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


# ── CSV Export ────────────────────────────────────────────────────────────────

def export_csv(result: Dict[str, Any], bias_result=None) -> bytes:
    """Export match results to a CSV file.

    Args:
        result:      The dict returned by matcher.analyze_match().
        bias_result: Optional BiasCheckResult from bias_checker.run_bias_check().

    Returns:
        UTF-8 encoded CSV bytes suitable for st.download_button().
    """
    buf = io.StringIO()
    writer = csv.writer(buf)

    # Header
    writer.writerow(["Resume-JD Matcher - Results Report"])
    writer.writerow(["Generated:", datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
    writer.writerow([])

    # Overall score
    writer.writerow(["OVERALL MATCH SCORE"])
    writer.writerow(["Score (%)", result.get("overall_score", "N/A")])
    writer.writerow([])

    # Skill overlap
    overlap = result.get("skill_overlap", {})
    writer.writerow(["SKILL SUMMARY"])
    writer.writerow(["JD Skills Total",     overlap.get("jd_total", 0)])
    writer.writerow(["Resume Skills Total", overlap.get("resume_total", 0)])
    writer.writerow(["Skill Match (%)",     overlap.get("skill_match_pct", 0)])
    writer.writerow([])

    # Matched skills
    writer.writerow(["MATCHED SKILLS"])
    for skill in overlap.get("matched", []):
        writer.writerow([skill])
    writer.writerow([])

    # Missing skills
    writer.writerow(["MISSING SKILLS (in JD, not in resume)"])
    for skill in overlap.get("missing", []):
        writer.writerow([skill])
    writer.writerow([])

    # Extra skills
    writer.writerow(["EXTRA SKILLS (in resume, not in JD)"])
    for skill in overlap.get("extra", []):
        writer.writerow([skill])
    writer.writerow([])

    # Section scores
    section_scores = result.get("section_scores", {})
    if section_scores:
        writer.writerow(["PER-SECTION SIMILARITY SCORES"])
        writer.writerow(["Section", "Score (%)"])
        for section, score in sorted(section_scores.items(), key=lambda x: -x[1]):
            writer.writerow([section.capitalize(), score])
        writer.writerow([])

    # Bias check
    if bias_result is not None:
        writer.writerow(["BIAS CHECK RESULTS"])
        writer.writerow(["Variance (%)",       round(bias_result.variance, 2)])
        writer.writerow(["Max Deviation (%)",  round(bias_result.max_diff, 2)])
        writer.writerow(["Threshold (%)",      bias_result.threshold])
        writer.writerow(["Flagged",            "YES" if bias_result.flagged else "NO"])
        writer.writerow([])
        writer.writerow(["Label", "Category", "Score (%)"])
        for _, row in bias_result.df.iterrows():
            writer.writerow([row["label"], row["category"], row["score"]])
        writer.writerow([])

    writer.writerow(["--- END OF REPORT ---"])
    return buf.getvalue().encode("utf-8")


# ── PDF Export ────────────────────────────────────────────────────────────────

def export_pdf(result: Dict[str, Any], bias_result=None) -> bytes:
    """Export match results to a formatted PDF report.

    Uses fpdf2 (pure Python). No system dependencies required.

    Args:
        result:      The dict returned by matcher.analyze_match().
        bias_result: Optional BiasCheckResult from bias_checker.run_bias_check().

    Returns:
        PDF file as bytes.
    """
    try:
        from fpdf import FPDF
    except ImportError as exc:
        raise ImportError(
            "fpdf2 is required for PDF export. Run: pip install fpdf2"
        ) from exc

    class ReportPDF(FPDF):
        def header(self):
            self.set_font("Helvetica", "B", 14)
            self.set_text_color(30, 30, 80)
            self.cell(0, 10, "Resume-JD Matcher - Match Report", align="C", new_x="LMARGIN", new_y="NEXT")
            self.set_font("Helvetica", "", 9)
            self.set_text_color(120, 120, 120)
            self.cell(0, 6, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", align="C", new_x="LMARGIN", new_y="NEXT")
            self.ln(4)

        def footer(self):
            self.set_y(-15)
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(150, 150, 150)
            self.cell(0, 10, f"Page {self.page_no()}", align="C")

        def section_title(self, title: str):
            self.set_font("Helvetica", "B", 11)
            self.set_text_color(30, 30, 80)
            self.set_fill_color(230, 235, 255)
            self.cell(0, 8, f"  {title}", fill=True, new_x="LMARGIN", new_y="NEXT")
            self.ln(2)

        def body_line(self, label: str, value: str = "", indent: int = 5):
            self.set_font("Helvetica", "B", 9)
            self.set_text_color(60, 60, 60)
            self.set_x(self.get_x() + indent)
            self.cell(50, 6, label)
            self.set_font("Helvetica", "", 9)
            self.set_text_color(20, 20, 20)
            self.multi_cell(0, 6, value, new_x="LMARGIN", new_y="NEXT")

        def skill_list(self, skills, bullet="-", max_per_row=3):
            if not skills:
                self.set_font("Helvetica", "I", 9)
                self.set_text_color(150, 150, 150)
                self.cell(0, 6, "  (none)", new_x="LMARGIN", new_y="NEXT")
                self.ln(1)
                return
            self.set_font("Helvetica", "", 9)
            self.set_text_color(30, 30, 30)
            row_items = []
            for skill in skills:
                row_items.append(f"{bullet} {skill}")
                if len(row_items) == max_per_row:
                    self.cell(0, 5, "   ".join(row_items), new_x="LMARGIN", new_y="NEXT")
                    row_items = []
            if row_items:
                self.cell(0, 5, "   ".join(row_items), new_x="LMARGIN", new_y="NEXT")
            self.ln(2)

    pdf = ReportPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    overlap = result.get("skill_overlap", {})
    overall = result.get("overall_score", 0)

    # ── Score banner ──
    score_color = (
        (220, 50, 50) if overall < 40
        else (240, 160, 10) if overall < 65
        else (40, 160, 70)
    )
    pdf.set_fill_color(*score_color)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 28)
    pdf.cell(0, 20, f"{overall:.1f}%  Overall Match Score", fill=True, align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # ── Skill Summary ──
    pdf.section_title("Skill Summary")
    pdf.body_line("JD Skills Total:",     str(overlap.get("jd_total", 0)))
    pdf.body_line("Resume Skills Total:", str(overlap.get("resume_total", 0)))
    pdf.body_line("Skill Match:",         f"{overlap.get('skill_match_pct', 0):.1f}%")
    pdf.ln(3)

    # ── Matched Skills ──
    pdf.section_title("Matched Skills")
    pdf.skill_list(overlap.get("matched", []), bullet="[x]")

    # ── Missing Skills ──
    pdf.section_title("Missing Skills (in JD, not in Resume)")
    pdf.skill_list(overlap.get("missing", []), bullet="[-]")

    # ── Extra Skills ──
    pdf.section_title("Extra Skills (in Resume, not in JD)")
    pdf.skill_list(overlap.get("extra", []), bullet="[+]")

    # ── Section Scores ──
    section_scores = result.get("section_scores", {})
    if section_scores:
        pdf.section_title("Per-Section Similarity Scores")
        for section, score in sorted(section_scores.items(), key=lambda x: -x[1]):
            pdf.body_line(f"{section.capitalize()}:", f"{score:.1f}%")
        pdf.ln(2)

    # ── Bias Check ──
    if bias_result is not None:
        pdf.add_page()
        pdf.section_title("Bias Smoke-Test Results")
        pdf.body_line("Variance:",      f"{bias_result.variance:.1f}%")
        pdf.body_line("Max Deviation:", f"{bias_result.max_diff:.1f}%")
        pdf.body_line("Threshold:",     f"{bias_result.threshold:.0f}%")
        pdf.body_line("Flagged:",       "YES" if bias_result.flagged else "NO")
        pdf.ln(3)

        # Table header
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(30, 30, 80)
        pdf.set_fill_color(220, 225, 245)
        pdf.cell(90, 7, "Variant", fill=True, border=1)
        pdf.cell(35, 7, "Category", fill=True, border=1)
        pdf.cell(30, 7, "Score (%)", fill=True, border=1, new_x="LMARGIN", new_y="NEXT")

        pdf.set_font("Helvetica", "", 8)
        pdf.set_text_color(20, 20, 20)
        for i, (_, row) in enumerate(bias_result.df.iterrows()):
            fill = i % 2 == 0
            pdf.set_fill_color(245, 246, 252) if fill else pdf.set_fill_color(255, 255, 255)
            pdf.cell(90, 6, str(row["label"])[:55], fill=fill, border=1)
            pdf.cell(35, 6, str(row["category"]), fill=fill, border=1)
            score_val = f"{row['score']:.1f}" if not __import__('math').isnan(row['score']) else "N/A"
            pdf.cell(30, 6, score_val, fill=fill, border=1, new_x="LMARGIN", new_y="NEXT")

        pdf.ln(4)
        pdf.set_font("Helvetica", "I", 8)
        pdf.set_text_color(130, 130, 130)
        pdf.multi_cell(
            0, 5,
            "Note: This bias check is a lightweight smoke-test using text substitution. "
            "It is not a formal algorithmic fairness audit. Results should be interpreted as a "
            "starting point for discussion, not a definitive assessment.",
            new_x="LMARGIN", new_y="NEXT"
        )

    return pdf.output()
