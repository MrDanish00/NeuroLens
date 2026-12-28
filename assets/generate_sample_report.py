# -*- coding: utf-8 -*-
"""
NeuroLens AI — Synthetic Laboratory Report Generator
======================================================
This script generates a synthetic (fake) lab report image for testing
the OCR and report parsing pipeline.

The report is clearly labelled as SYNTHETIC — it does not contain real
patient data and is intended for development and testing only.

Usage:
    python assets/generate_sample_report.py

Output:
    assets/sample_lab_report.png
"""

import os
import sys

OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_lab_report.png")


def generate_synthetic_report():
    """
    Generate a simple synthetic lab report as a PNG image using Pillow.
    The values are entirely fictional and are chosen to test different
    status outcomes (within/below/above range).
    """
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        print("Pillow is required: pip install Pillow")
        return

    # Create a white A4-ish canvas
    width, height = 794, 1123  # roughly A4 at 96 dpi
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Try to use a default font; fall back to PIL's built-in font
    try:
        # Windows: Arial is usually available
        font_header = ImageFont.truetype("arial.ttf", 22)
        font_title  = ImageFont.truetype("arial.ttf", 18)
        font_body   = ImageFont.truetype("arial.ttf", 14)
        font_small  = ImageFont.truetype("arial.ttf", 11)
    except OSError:
        font_header = ImageFont.load_default()
        font_title  = font_header
        font_body   = font_header
        font_small  = font_header

    # --- Header ---
    draw.text((50, 40), "CITY DIAGNOSTIC LABORATORY", fill=(30, 60, 120), font=font_header)
    draw.text((50, 68), "123 Medical Street, Lahore, Pakistan  |  Tel: 042-123456", fill=(90, 90, 90), font=font_small)
    draw.line([(50, 90), (744, 90)], fill=(180, 180, 180), width=1)

    # --- Synthetic label ---
    draw.rectangle([(50, 98), (744, 118)], fill=(255, 230, 150))
    draw.text(
        (60, 100),
        "*** SYNTHETIC REPORT — FOR TESTING PURPOSES ONLY — NOT REAL PATIENT DATA ***",
        fill=(180, 80, 0),
        font=font_small,
    )

    # --- Patient info block ---
    draw.text((50, 130), "Patient: John Sample", fill=(30, 30, 30), font=font_body)
    draw.text((50, 150), "Age / Sex: 35 Years / Male", fill=(30, 30, 30), font=font_body)
    draw.text((50, 170), "Date: 15-Jan-2024", fill=(30, 30, 30), font=font_body)
    draw.text((400, 130), "Ref. No: TEST-2024-001", fill=(30, 30, 30), font=font_body)
    draw.text((400, 150), "Lab No: LAB-00123", fill=(30, 30, 30), font=font_body)

    draw.line([(50, 200), (744, 200)], fill=(180, 180, 180), width=1)

    # --- Report title ---
    draw.text((50, 215), "HAEMATOLOGY REPORT", fill=(30, 60, 120), font=font_title)
    draw.line([(50, 240), (744, 240)], fill=(200, 200, 200), width=1)

    # --- Column headers ---
    draw.text((50,  250), "Test",            fill=(60, 60, 60), font=font_body)
    draw.text((270, 250), "Result",          fill=(60, 60, 60), font=font_body)
    draw.text((370, 250), "Unit",            fill=(60, 60, 60), font=font_body)
    draw.text((460, 250), "Reference Range", fill=(60, 60, 60), font=font_body)
    draw.line([(50, 268), (744, 268)], fill=(200, 200, 200), width=1)

    # --- Test results ---
    # value  |  unit  |  range low-high  — chosen to give varied statuses
    rows = [
        ("Hemoglobin",          "10.8",   "g/dL",     "12.0 - 17.5"),   # Below
        ("WBC Count",           "7.5",    "x10^3/uL", "4.0 - 11.0"),    # Within
        ("RBC Count",           "4.2",    "x10^6/uL", "3.8 - 6.0"),     # Within
        ("Platelet Count",      "420",    "x10^3/uL", "150 - 400"),      # Above
        ("Fasting Blood Glucose","95",   "mg/dL",    "70 - 100"),       # Within
        ("Creatinine",          "0.9",    "mg/dL",    "0.6 - 1.3"),     # Within
        ("Total Bilirubin",     "0.7",    "mg/dL",    "0.1 - 1.2"),     # Within
        ("Sodium",              "138",    "mEq/L",    "135 - 145"),     # Within
        ("Potassium",           "5.3",    "mEq/L",    "3.5 - 5.0"),     # Above
    ]

    y = 275
    for i, (name, val, unit, ref) in enumerate(rows):
        bg = (248, 250, 252) if i % 2 == 0 else (255, 255, 255)
        draw.rectangle([(50, y), (744, y + 22)], fill=bg)
        draw.text((55,  y + 4), name, fill=(30, 30, 30), font=font_body)
        draw.text((270, y + 4), val,  fill=(30, 30, 30), font=font_body)
        draw.text((370, y + 4), unit, fill=(80, 80, 80),  font=font_body)
        draw.text((460, y + 4), ref,  fill=(80, 80, 80),  font=font_body)
        y += 24

    draw.line([(50, y + 2), (744, y + 2)], fill=(180, 180, 180), width=1)

    # --- Footer ---
    footer_y = height - 100
    draw.line([(50, footer_y), (744, footer_y)], fill=(200, 200, 200), width=1)
    draw.text(
        (50, footer_y + 10),
        "This report is for laboratory findings only.",
        fill=(120, 120, 120), font=font_small,
    )
    draw.text(
        (50, footer_y + 26),
        "Interpretation must be done by a qualified healthcare professional.",
        fill=(120, 120, 120), font=font_small,
    )
    draw.text(
        (50, footer_y + 50),
        "*** SYNTHETIC DATA — NOT FOR CLINICAL USE ***",
        fill=(180, 80, 0), font=font_small,
    )

    img.save(OUTPUT_PATH)
    print(f"Synthetic lab report saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    generate_synthetic_report()
