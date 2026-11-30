"""
NeuroLens AI — Brain MRI Classifier Page
========================================
Handles MRI image upload, preprocessing, CNN inference, and explanation.
"""

import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import MRI_ALLOWED_EXTENSIONS
from modules.explanation_engine import explain_mri_prediction
from modules.mri_classifier import classify_mri_image, is_model_available
from modules.ui_theme import apply_theme, render_sidebar

st.set_page_config(
    page_title="MRI Classifier — NeuroLens AI",
    layout="wide",
)

apply_theme()
render_sidebar("Module A: Brain MRI Classification")

st.markdown("<h1>Brain MRI Classifier</h1>", unsafe_allow_html=True)
st.markdown(
    "<p style='color:#475569; margin-top:0;'>"
    "Upload a brain MRI scan to run 4-class CNN classification (Glioma, Meningioma, "
    "No Tumor, Pituitary)."
    "</p>",
    unsafe_allow_html=True,
)
st.divider()

if not is_model_available():
    st.markdown(
        """
        <div class='nl-notice'>
            <strong>Trained Model Not Found</strong><br>
            No saved CNN weights were found at <code>models/neurolens_mri_model.keras</code>.
            Download the Brain Tumor MRI dataset and run the training script first:
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.code(
        "python training/train_model.py --dataset_path /path/to/BrainTumorMRI",
        language="bash",
    )
    st.stop()

# Keep prediction state per uploaded file so UI stays clean on interactions
if "mri_result" not in st.session_state:
    st.session_state.mri_result = None
if "mri_filename" not in st.session_state:
    st.session_state.mri_filename = None

uploaded_file = st.file_uploader(
    label="Select MRI scan (JPG, JPEG, PNG, BMP, TIFF)",
    type=MRI_ALLOWED_EXTENSIONS,
)

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()

    if st.session_state.mri_filename != uploaded_file.name:
        st.session_state.mri_result = None
        st.session_state.mri_filename = uploaded_file.name

    col_left, col_right = st.columns([1, 1.2], gap="large")

    with col_left:
        st.markdown("<h3>Scan Preview</h3>", unsafe_allow_html=True)
        st.image(file_bytes, caption=uploaded_file.name, use_container_width=True)
        run_clicked = st.button("Classify Scan", key="classify_btn", use_container_width=True)
        if run_clicked:
            with st.spinner("Preprocessing and running inference..."):
                st.session_state.mri_result = classify_mri_image(file_bytes)

    with col_right:
        st.markdown("<h3>Classification Output</h3>", unsafe_allow_html=True)
        result = st.session_state.mri_result

        if result is None:
            st.markdown(
                "<div class='nl-panel' style='color:#64748B;'>"
                "Click <strong>Classify Scan</strong> to run the CNN model on this image."
                "</div>",
                unsafe_allow_html=True,
            )
        elif not result["success"]:
            st.error(result["error"])
        else:
            label = result["label"]
            confidence = result["confidence"]
            all_probs = result["all_probs"]

            accent_map = {
                "Glioma": "#991B1B",
                "Meningioma": "#6B21A8",
                "No Tumor": "#166534",
                "Pituitary": "#1B365D",
            }
            accent = accent_map.get(label, "#1B365D")

            st.markdown(
                f"""
                <div class='nl-panel' style='border-top: 3px solid {accent};'>
                    <div style='font-size:0.78rem; color:#64748B; text-transform:uppercase; letter-spacing:0.04em;'>
                        Predicted Category
                    </div>
                    <div style='font-size:1.55rem; font-weight:700; color:{accent}; margin:4px 0;'>
                        {label}
                    </div>
                    <div style='font-size:0.95rem; color:#334155;'>
                        Confidence score: <strong>{confidence * 100:.1f}%</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("<strong>Class Probability Distribution</strong>", unsafe_allow_html=True)
            for cls, prob in sorted(all_probs.items(), key=lambda x: -x[1]):
                pct = prob * 100
                bar_color = accent if cls == label else "#CBD5E1"
                st.markdown(
                    f"""
                    <div style='margin: 8px 0;'>
                        <div style='display:flex; justify-content:space-between; font-size:0.86rem; color:#334155;'>
                            <span>{cls}</span>
                            <span>{pct:.1f}%</span>
                        </div>
                        <div style='background:#E2E8F0; border-radius:3px; height:8px; margin-top:3px;'>
                            <div style='background:{bar_color}; width:{pct:.1f}%; height:100%; border-radius:3px;'></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            explanation = explain_mri_prediction(label, confidence, all_probs)
            st.markdown(
                f"""
                <div class='nl-panel' style='margin-top:16px;'>
                    <h3 style='margin-top:0;'>Interpretation Notes</h3>
                    <p style='font-size:0.92rem; color:#334155; line-height:1.55;'>
                        {explanation['label_explanation']}
                    </p>
                    <p style='font-size:0.88rem; color:#475569; margin-bottom:0; line-height:1.5;'>
                        {explanation['confidence_note']}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                f"<div class='nl-notice'>{explanation['disclaimer']}</div>",
                unsafe_allow_html=True,
            )
else:
    st.markdown(
        "<div class='nl-panel' style='color:#64748B;'>"
        "Upload a brain MRI image above to preview it and run classification."
        "</div>",
        unsafe_allow_html=True,
    )
