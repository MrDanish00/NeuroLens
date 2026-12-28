# -*- coding: utf-8 -*-
"""
NeuroLens AI — PDF Report Generator
=====================================
Generates a clean, professional PDF summary for Module A (Brain MRI Classification),
including the uploaded MRI image, model attention overlay (if available),
predicted class & probabilities, interpretation notes, optional AI detailed
analysis, and the mandatory educational/clinical disclaimer.
"""

import io
import re
from datetime import datetime
from typing import Optional
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _array_to_png_buffer(img_array: np.ndarray) -> io.BytesIO:
    """Convert a NumPy RGB/grayscale image array into an in-memory PNG buffer."""
    arr = img_array
    if arr.dtype != np.uint8:
        arr = np.uint8(255 * np.clip(arr, 0.0, 1.0)) if arr.max() <= 1.0 else np.uint8(np.clip(arr, 0, 255))
    pil_img = Image.fromarray(arr).convert("RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def _markdown_to_rl_blocks(md_text: str, styles: dict) -> list:
    """Convert simple Markdown headings, bullets, and bold text into ReportLab flowables."""
    blocks = []
    for raw_line in (md_text or "").splitlines():
        line = raw_line.strip()
        if not line or line == "---":
            continue

        # Escape XML special characters before inserting <b> tags
        safe = escape(line)
        safe = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)

        if safe.startswith("### "):
            blocks.append(Spacer(1, 6))
            blocks.append(Paragraph(safe[4:], styles["subhead"]))
        elif safe.startswith("## "):
            blocks.append(Spacer(1, 8))
            blocks.append(Paragraph(safe[3:], styles["subhead"]))
        elif safe.startswith("- ") or safe.startswith("* "):
            blocks.append(Paragraph(f"&bull;&nbsp;&nbsp;{safe[2:]}", styles["bullet"]))
        else:
            blocks.append(Paragraph(safe, styles["body"]))
    return blocks


def generate_mri_pdf_report(
    scan_name: str,
    label: str,
    confidence: float,
    all_probs: dict,
    explanation: dict,
    orig_rgb: Optional[np.ndarray] = None,
    overlay_rgb: Optional[np.ndarray] = None,
    ai_analysis_text: Optional[str] = None,
) -> bytes:
    """
    Build and return a professional PDF report as raw bytes.
    """
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title=f"NeuroLens AI Report - {scan_name}",
    )

    base_styles = getSampleStyleSheet()
    styles = {
        "title": ParagraphStyle(
            "NLTitle",
            parent=base_styles["Title"],
            fontSize=20,
            leading=24,
            textColor=colors.HexColor("#0F172A"),
            alignment=0,
            spaceAfter=2,
        ),
        "subtitle": ParagraphStyle(
            "NLSubtitle",
            parent=base_styles["Normal"],
            fontSize=9.5,
            leading=13,
            textColor=colors.HexColor("#475569"),
            spaceAfter=10,
        ),
        "section": ParagraphStyle(
            "NLSection",
            parent=base_styles["Heading2"],
            fontSize=12.5,
            leading=16,
            textColor=colors.HexColor("#1E3A8A"),
            spaceBefore=10,
            spaceAfter=6,
        ),
        "subhead": ParagraphStyle(
            "NLSubhead",
            parent=base_styles["Heading3"],
            fontSize=10.5,
            leading=14,
            textColor=colors.HexColor("#0F172A"),
            spaceBefore=4,
            spaceAfter=3,
        ),
        "body": ParagraphStyle(
            "NLBody",
            parent=base_styles["Normal"],
            fontSize=9.5,
            leading=13.5,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=4,
        ),
        "bullet": ParagraphStyle(
            "NLBullet",
            parent=base_styles["Normal"],
            fontSize=9.5,
            leading=13.5,
            leftIndent=12,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=3,
        ),
        "caption": ParagraphStyle(
            "NLCaption",
            parent=base_styles["Normal"],
            fontSize=8.5,
            leading=11,
            alignment=1,
            textColor=colors.HexColor("#475569"),
        ),
        "disclaimer": ParagraphStyle(
            "NLDisclaimer",
            parent=base_styles["Normal"],
            fontSize=8.5,
            leading=12,
            textColor=colors.HexColor("#78350F"),
        ),
    }

    story = []
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    # Header
    # Sanitize any em-dashes / en-dashes to regular hyphens
    ai_analysis_text = (ai_analysis_text or "").replace("—", "-").replace("–", "-")
    story.append(Paragraph("NeuroLens AI - Brain MRI Analysis Report", styles["title"]))
    story.append(
        Paragraph(
            f"University Educational Demonstration &nbsp;|&nbsp; File: <b>{escape(scan_name)}</b> "
            f"&nbsp;|&nbsp; Generated: {timestamp}",
            styles["subtitle"],
        )
    )
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#CBD5E1"), spaceAfter=10))

    # Classification Summary Table
    story.append(Paragraph("Classification Summary", styles["section"]))
    summary_rows = [
        ["Predicted Category", label, "Top Confidence", f"{confidence * 100:.1f}%"],
    ]
    summary_table = Table(summary_rows, colWidths=[1.4 * inch, 2.0 * inch, 1.3 * inch, 1.9 * inch])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                ("TEXTCOLOR", (0, 0), (0, 0), colors.HexColor("#475569")),
                ("TEXTCOLOR", (2, 0), (2, 0), colors.HexColor("#475569")),
                ("FONTNAME", (1, 0), (1, 0), "Helvetica-Bold"),
                ("FONTNAME", (3, 0), (3, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 8))

    # Probability Distribution Table
    prob_rows = [["Class", "Probability"]]
    for cls, prob in sorted(all_probs.items(), key=lambda x: -x[1]):
        prob_rows.append([cls, f"{prob * 100:.1f}%"])
    prob_table = Table(prob_rows, colWidths=[4.6 * inch, 2.0 * inch])
    prob_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("ALIGN", (1, 0), (1, -1), "RIGHT"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#CBD5E1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(prob_table)
    story.append(Spacer(1, 10))

    # Embedded MRI Images (Original + Attention Overlay if available)
    if orig_rgb is not None:
        story.append(Paragraph("MRI Scan & Model Attention", styles["section"]))
        img_size = 2.4 * inch
        orig_buf = _array_to_png_buffer(orig_rgb)
        orig_rl = RLImage(orig_buf, width=img_size, height=img_size, kind="proportional")

        if overlay_rgb is not None:
            over_buf = _array_to_png_buffer(overlay_rgb)
            over_rl = RLImage(over_buf, width=img_size, height=img_size, kind="proportional")
            img_table = Table(
                [
                    [orig_rl, over_rl],
                    [
                        Paragraph("Original MRI Scan", styles["caption"]),
                        Paragraph(f"Model Attention Overlay ({escape(label)})", styles["caption"]),
                    ],
                ],
                colWidths=[3.3 * inch, 3.3 * inch],
            )
        else:
            img_table = Table(
                [[orig_rl], [Paragraph("Original MRI Scan", styles["caption"])]],
                colWidths=[6.6 * inch],
            )

        img_table.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(img_table)
        story.append(Spacer(1, 8))

    # Interpretation Notes
    story.append(Paragraph("Interpretation Notes", styles["section"]))
    label_exp = explanation.get("label_explanation", "").replace("—", "-").replace("–", "-")
    conf_note = explanation.get("confidence_note", "").replace("—", "-").replace("–", "-")
    story.append(Paragraph(escape(label_exp), styles["body"]))
    story.append(Paragraph(escape(conf_note), styles["body"]))

    # Optional AI Detailed Analysis
    if ai_analysis_text and ai_analysis_text.strip():
        story.append(Paragraph("AI Detailed Analysis & Suggested Measures", styles["section"]))
        story.extend(_markdown_to_rl_blocks(ai_analysis_text, styles))

    # Mandatory Disclaimer Box
    story.append(Spacer(1, 10))
    disclaimer_text = escape(
        explanation.get(
            "disclaimer",
            "NeuroLens AI is a university educational project and not a certified medical device. "
            "Always consult a qualified doctor.",
        )
    )
    disc_table = Table(
        [[Paragraph(f"<b>Educational &amp; Clinical Disclaimer:</b> {disclaimer_text}", styles["disclaimer"])]],
        colWidths=[6.6 * inch],
    )
    disc_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEF3C7")),
                ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#F59E0B")),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(disc_table)

    doc.build(story)
    buf.seek(0)
    return buf.getvalue()
