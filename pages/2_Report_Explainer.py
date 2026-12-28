# -*- coding: utf-8 -*-
"""
NeuroLens AI — Medical Report Explainer Page
=============================================
Handles report upload (image or PDF), OCR text extraction, lab value
parsing, reference-range comparison, and plain-language explanations.
"""

import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import PROJECT_ROOT, REPORT_ALLOWED_EXTENSIONS
from modules.explanation_engine import (
    AI_DOCTOR_DISCLAIMER,
    explain_all_lab_results,
    generate_gemini_report_analysis,
    generate_report_summary,
    get_gemini_api_key,
)
from modules.reference_comparison import compare_all_results
from modules.report_ocr import extract_text_from_upload
from modules.report_parser import parse_lab_results
from modules.ui_theme import apply_theme, render_sidebar

st.set_page_config(
    page_title="Report Explainer — NeuroLens AI",
    layout="wide",
)

apply_theme()
render_sidebar("Module B: OCR & Lab Report Explanation")

st.markdown("<h1>Medical Report Explainer</h1>", unsafe_allow_html=True)
st.caption(
    "Upload a laboratory report (JPG, PNG, or PDF) to extract test values, "
    "compare them against reference ranges, and view plain-language explanations."
)
st.divider()

SAMPLE_REPORT_PATH = os.path.join(PROJECT_ROOT, "assets", "sample_lab_report.png")

if "report_bytes" not in st.session_state:
    st.session_state.report_bytes = None
    st.session_state.report_name = None
    st.session_state.report_ext = None
    st.session_state.is_synthetic_sample = False

col_up, col_sample = st.columns([3, 1], gap="medium")
with col_up:
    uploaded_file = st.file_uploader(
        "Select laboratory report (JPG, JPEG, PNG, PDF)",
        type=REPORT_ALLOWED_EXTENSIONS,
    )
with col_sample:
    st.markdown("<div style='height: 26px;'></div>", unsafe_allow_html=True)
    if os.path.isfile(SAMPLE_REPORT_PATH):
        if st.button("Load Synthetic Sample", use_container_width=True):
            with open(SAMPLE_REPORT_PATH, "rb") as f:
                st.session_state.report_bytes = f.read()
            st.session_state.report_name = "sample_lab_report.png (Synthetic)"
            st.session_state.report_ext = "png"
            st.session_state.is_synthetic_sample = True

if uploaded_file is not None:
    st.session_state.report_bytes = uploaded_file.getvalue()
    st.session_state.report_name = uploaded_file.name
    st.session_state.report_ext = uploaded_file.name.rsplit(".", 1)[-1].lower()
    st.session_state.is_synthetic_sample = False

if st.session_state.report_bytes is not None:
    file_bytes = st.session_state.report_bytes
    file_ext = st.session_state.report_ext
    file_name = st.session_state.report_name

    if st.session_state.is_synthetic_sample:
        st.info("Using synthetic test report (`assets/sample_lab_report.png`). Not real patient data.")

    if file_ext in ("jpg", "jpeg", "png"):
        with st.expander(f"Document Preview — {file_name}", expanded=False):
            st.image(file_bytes, use_container_width=True)

    if st.button("Extract and Analyse Report", key="ocr_btn"):
        with st.spinner("Running OCR text extraction..."):
            ocr_result = extract_text_from_upload(file_bytes, file_ext)

        if not ocr_result["success"]:
            st.error(f"OCR failed: {ocr_result['error']}")
            st.stop()

        raw_text = ocr_result["text"]
        ocr_conf = ocr_result.get("confidence")
        if ocr_conf is not None:
            st.caption(f"OCR Confidence: **{ocr_conf:.1f}%**")

        with st.expander("Extracted Raw Text (Verify OCR Accuracy)", expanded=False):
            st.text_area(
                "OCR Output",
                value=raw_text if raw_text.strip() else "(No text detected)",
                height=220,
                disabled=True,
                label_visibility="collapsed",
            )

        if not raw_text.strip():
            st.warning(
                "No text could be extracted from the uploaded file. "
                "The document may be blank or have low scan resolution."
            )
            st.stop()

        parsed_results = parse_lab_results(raw_text)
        if not parsed_results:
            st.warning(
                "No supported laboratory tests were recognised in the extracted text. "
                "Inspect the extracted text above to check for OCR errors."
            )
            st.stop()

        compared_results = compare_all_results(parsed_results)

        st.markdown("<h2>Extracted Laboratory Results</h2>", unsafe_allow_html=True)

        rows = []
        for r in compared_results:
            value_str = str(r["value"]) if r["value"] is not None else "—"
            unit_str = r["unit"] or "—"
            low = r.get("effective_low")
            high = r.get("effective_high")
            range_str = f"{low} – {high}" if low is not None and high is not None else "—"
            if r.get("range_source") == "config_fallback":
                range_str += " *"
            rows.append(
                {
                    "Test": r["display_name"],
                    "Observed Value": value_str,
                    "Unit": unit_str,
                    "Reference Range": range_str,
                    "Status": r.get("status", "Uncertain"),
                }
            )

        df = pd.DataFrame(rows)

        def _colour_status(val: str) -> str:
            colours = {
                "Within Range": "color: #166534; font-weight: 600;",
                "Below Range": "color: #1D4ED8; font-weight: 600;",
                "Above Range": "color: #991B1B; font-weight: 600;",
                "Uncertain": "color: #92400E; font-weight: 600;",
            }
            return colours.get(val, "")

        # pandas >= 2.1 uses Styler.map; older versions use Styler.applymap
        if hasattr(df.style, "map"):
            styled = df.style.map(_colour_status, subset=["Status"])
        else:
            styled = df.style.applymap(_colour_status, subset=["Status"])

        st.dataframe(styled, use_container_width=True, hide_index=True)

        if any(r.get("range_source") == "config_fallback" for r in compared_results):
            st.caption(
                "* Reference range came from `config/reference_ranges.json` because no range was printed on the report."
            )

        st.markdown("<h2>Plain-Language Summary</h2>", unsafe_allow_html=True)
        summary = generate_report_summary(compared_results)
        st.markdown(
            f"<div class='nl-panel'><strong>Overview:</strong> {summary}</div>",
            unsafe_allow_html=True,
        )

        for explanation in explain_all_lab_results(compared_results):
            st.markdown(
                f"<div class='nl-panel' style='padding:14px 18px; margin-bottom:10px;'>"
                f"<p style='margin:0; font-size:0.93rem;'>{explanation}</p>"
                f"</div>",
                unsafe_allow_html=True,
            )

        st.markdown("<h2>AI Detailed Analysis</h2>", unsafe_allow_html=True)
        if get_gemini_api_key():
            with st.spinner("Generating detailed AI analysis..."):
                ai_result = generate_gemini_report_analysis(compared_results)
            if ai_result["success"]:
                st.markdown(ai_result["analysis"])
            else:
                st.warning(f"AI analysis unavailable: {ai_result['error']}")
                st.info("Showing the local rule-based summary above as a fallback.")
        else:
            st.info(
                "Add your Google Gemini API key to `GEMINI_API_KEY` in the `.env` file "
                "in the project root to enable a detailed AI analysis and suggested measures."
            )

        st.markdown(
            f"""
            <div class='nl-notice'>
                <strong>Educational Disclaimer:</strong> Results are derived from automated OCR
                and rule-based parsing, which may contain errors. Reference ranges vary across
                laboratories and patient demographics. {AI_DOCTOR_DISCLAIMER}
            </div>
            """,
            unsafe_allow_html=True,
        )
else:
    st.markdown(
        "<div class='nl-panel' style='opacity:0.8;'>"
        "Upload a report image or PDF above, or click <strong>Load Synthetic Sample</strong> "
        "to test the OCR and explanation pipeline."
        "</div>",
        unsafe_allow_html=True,
    )
