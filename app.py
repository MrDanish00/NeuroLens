# -*- coding: utf-8 -*-
"""
NeuroLens AI — Home Page
========================
Entry point for the Streamlit multi-page application.
Connects Module A (Brain MRI Classification) and Module B
(Medical Report Explanation) in a single workspace.
"""

import logging
import os
import sys

import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

from modules.ui_theme import apply_theme, render_sidebar
from modules.mri_classifier import is_model_available

st.set_page_config(
    page_title="NeuroLens AI",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()
render_sidebar("Select a module from the navigation menu above.")

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown("<h1>NeuroLens AI</h1>", unsafe_allow_html=True)
st.caption("Medical Scan Classification and Laboratory Report Explanation Prototype")
st.divider()

# ---------------------------------------------------------------------------
# System status strip
# ---------------------------------------------------------------------------
model_ready = is_model_available()
status_col1, status_col2, status_col3 = st.columns(3)
with status_col1:
    status_color = "#22C55E" if model_ready else "#F59E0B"
    st.markdown(
        f"<div class='nl-metric'>"
        f"<div class='nl-metric-label'>MRI CNN Model</div>"
        f"<div class='nl-metric-value' style='font-size:1.1rem; color:{status_color};'>"
        f"{'Loaded & Ready' if model_ready else 'Not Trained Yet'}"
        f"</div></div>",
        unsafe_allow_html=True,
    )
with status_col2:
    st.markdown(
        "<div class='nl-metric'>"
        "<div class='nl-metric-label'>MRI Target Classes</div>"
        "<div class='nl-metric-value' style='font-size:1.1rem;'>4 Categories</div>"
        "</div>",
        unsafe_allow_html=True,
    )
with status_col3:
    st.markdown(
        "<div class='nl-metric'>"
        "<div class='nl-metric-label'>Supported Lab Tests</div>"
        "<div class='nl-metric-value' style='font-size:1.1rem;'>9 Common Panels</div>"
        "</div>",
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Two main modules
# ---------------------------------------------------------------------------
col_a, col_b = st.columns(2, gap="large")

with col_a:
    st.markdown(
        """
        <div class='nl-panel nl-panel-accent-blue'>
            <h3 style='margin-top:0;'>Module A: Brain MRI Classification</h3>
            <p style='font-size:0.93rem; line-height:1.55;'>
                Classifies uploaded brain MRI scans into four categories using a
                Convolutional Neural Network trained on public MRI datasets:
                <strong>Glioma</strong>, <strong>Meningioma</strong>,
                <strong>Pituitary</strong>, and <strong>No Tumor</strong>.
            </p>
            <p style='font-size:0.86rem; opacity:0.8; margin-bottom:0;'>
                Outputs include the predicted label, class probability distribution,
                and a plain-language summary of what the category represents.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/1_MRI_Classifier.py", label="Open MRI Classifier", use_container_width=True)

with col_b:
    st.markdown(
        """
        <div class='nl-panel nl-panel-accent-teal'>
            <h3 style='margin-top:0;'>Module B: Medical Report Explanation</h3>
            <p style='font-size:0.93rem; line-height:1.55;'>
                Extracts text from uploaded laboratory report images or PDFs using
                Tesseract OCR, parses recognised test values, and compares them against
                printed or standard reference ranges.
            </p>
            <p style='font-size:0.86rem; opacity:0.8; margin-bottom:0;'>
                Each value is marked as Below Range, Within Range, Above Range, or
                Uncertain when OCR extraction or range matching is unreliable.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/2_Report_Explainer.py", label="Open Report Explainer", use_container_width=True)

# ---------------------------------------------------------------------------
# Workflow summary
# ---------------------------------------------------------------------------
st.markdown("<h2>Workflow Overview</h2>", unsafe_allow_html=True)
st.markdown(
    """
    <div class='nl-panel'>
        <table class='nl-table'>
            <thead>
                <tr>
                    <th>Stage</th>
                    <th>Module A (Brain MRI)</th>
                    <th>Module B (Lab Reports)</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td class='nl-stage'>1. Input</td>
                    <td>JPG, PNG, BMP, or TIFF MRI scan</td>
                    <td>JPG, PNG, or PDF laboratory report</td>
                </tr>
                <tr>
                    <td class='nl-stage'>2. Preprocessing</td>
                    <td>RGB conversion, 224x224 resize, [0, 1] normalization</td>
                    <td>Grayscale, upscaling, Gaussian blur, Otsu thresholding</td>
                </tr>
                <tr>
                    <td class='nl-stage'>3. Analysis</td>
                    <td>4-block Keras CNN inference (Softmax)</td>
                    <td>Tesseract OCR, regex parsing, range comparison</td>
                </tr>
                <tr>
                    <td class='nl-stage'>4. Output</td>
                    <td>Predicted class, confidence score, explanation</td>
                    <td>Structured table, status flags, plain-language notes</td>
                </tr>
            </tbody>
        </table>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Disclaimer
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class='nl-notice'>
        <strong>Educational Disclaimer:</strong> NeuroLens AI is a university Machine Learning
        semester project. It is not a certified medical device, has not undergone clinical
        validation, and must not be used for diagnosis, treatment, or personal health decisions.
        Always consult a qualified healthcare professional.
    </div>
    """,
    unsafe_allow_html=True,
)
