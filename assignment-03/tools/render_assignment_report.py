"""Render SUBMISSION_REPORT.md as a styled PDF using ReportLab."""

from __future__ import annotations

import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Preformatted,
    ListFlowable,
    ListItem,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "SUBMISSION_REPORT.md"
OUTPUT = ROOT / "output" / "pdf" / "Assignment_03_Report.pdf"


def inline_markup(text: str) -> str:
    text = html.escape(text, quote=False)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<link href="\2" color="#167c80">\1</link>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`([^`]+)`", r'<font name="Courier" size="8">\1</font>', text)
    return text


def build_story(styles):
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    story = []
    paragraph_lines = []
    list_items = []
    in_code = False
    code_lines = []

    def flush_paragraph():
        nonlocal paragraph_lines
        if paragraph_lines:
            story.append(Paragraph(inline_markup(" ".join(paragraph_lines)), styles["BodyTextCustom"]))
            story.append(Spacer(1, 2.2 * mm))
            paragraph_lines = []

    def flush_list():
        nonlocal list_items
        if list_items:
            story.append(ListFlowable(
                [ListItem(Paragraph(inline_markup(item), styles["BodyTextCustom"]), leftIndent=9)
                 for item in list_items],
                bulletType="bullet", start="circle", leftIndent=15,
                bulletFontName="Helvetica", bulletFontSize=6,
                bulletColor=colors.HexColor("#167c80"),
                spaceAfter=3 * mm,
            ))
            list_items = []

    for raw in lines:
        line = raw.strip()
        if line.startswith("```"):
            flush_paragraph()
            flush_list()
            if in_code:
                story.append(Preformatted("\n".join(code_lines), styles["CodeCustom"]))
                story.append(Spacer(1, 3 * mm))
                code_lines = []
            in_code = not in_code
            continue
        if in_code:
            code_lines.append(raw.rstrip())
            continue
        if not line:
            flush_paragraph()
            flush_list()
            continue
        if line.startswith("# "):
            flush_paragraph()
            flush_list()
            story.append(Paragraph(inline_markup(line[2:]), styles["TitleCustom"]))
            story.append(Spacer(1, 2 * mm))
        elif line.startswith("## "):
            flush_paragraph()
            flush_list()
            story.append(Paragraph(inline_markup(line[3:]), styles["HeadingCustom"]))
        elif line.startswith("### "):
            flush_paragraph()
            flush_list()
            story.append(Paragraph(inline_markup(line[4:]), styles["SubheadingCustom"]))
        elif line.startswith("- [ ] "):
            flush_paragraph()
            list_items.append("□ " + line[6:])
        elif line.startswith("- "):
            flush_paragraph()
            list_items.append(line[2:])
        else:
            paragraph_lines.append(line)

    flush_paragraph()
    flush_list()
    return story


def draw_page(canvas, doc):
    canvas.saveState()
    width, height = A4
    canvas.setStrokeColor(colors.HexColor("#d6e3e5"))
    canvas.setLineWidth(0.6)
    canvas.line(18 * mm, height - 14 * mm, width - 18 * mm, height - 14 * mm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#557077"))
    canvas.drawString(18 * mm, height - 11 * mm, "AI ENGINEERING  |  PRACTICAL ASSIGNMENT 03")
    canvas.drawRightString(width - 18 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    base = getSampleStyleSheet()
    styles = {
        "TitleCustom": ParagraphStyle(
            "TitleCustom", parent=base["Title"], fontName="Helvetica-Bold",
            fontSize=18, leading=22, alignment=TA_CENTER,
            textColor=colors.HexColor("#13364a"), spaceAfter=3 * mm,
        ),
        "HeadingCustom": ParagraphStyle(
            "HeadingCustom", parent=base["Heading2"], fontName="Helvetica-Bold",
            fontSize=11.5, leading=14, textColor=colors.HexColor("#126a78"),
            spaceBefore=2.5 * mm, spaceAfter=1.3 * mm, keepWithNext=True,
        ),
        "SubheadingCustom": ParagraphStyle(
            "SubheadingCustom", parent=base["Heading3"], fontName="Helvetica-Bold",
            fontSize=9.5, leading=12, textColor=colors.HexColor("#244b5e"),
            spaceBefore=2 * mm, spaceAfter=1 * mm, keepWithNext=True,
        ),
        "BodyTextCustom": ParagraphStyle(
            "BodyTextCustom", parent=base["BodyText"], fontName="Helvetica",
            fontSize=8.55, leading=11.3, textColor=colors.HexColor("#22353d"),
            spaceAfter=1.1 * mm, alignment=4,
        ),
        "CodeCustom": ParagraphStyle(
            "CodeCustom", parent=base["Code"], fontName="Courier",
            fontSize=7.3, leading=9.2, leftIndent=5 * mm, rightIndent=4 * mm,
            borderColor=colors.HexColor("#d6e3e5"), borderWidth=0.4,
            borderPadding=2 * mm, backColor=colors.HexColor("#f3f7f8"),
        ),
    }
    doc = SimpleDocTemplate(
        str(OUTPUT), pagesize=A4,
        rightMargin=18 * mm, leftMargin=18 * mm,
        topMargin=19 * mm, bottomMargin=17 * mm,
        title="Assignment 03: Building a Knowledge Assistant Bot",
        author="The Wandering Kettle RAG project",
    )
    doc.build(build_story(styles), onFirstPage=draw_page, onLaterPages=draw_page)
    print(OUTPUT)


if __name__ == "__main__":
    main()
