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
st.caption(
    "Upload a brain MRI scan to run 4-class CNN classification (Glioma, Meningioma, No Tumor, Pituitary)."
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

# Keep uploaded scans and their prediction results in session state
if "mri_scans" not in st.session_state:
    st.session_state.mri_scans = {}
if "active_scan_key" not in st.session_state:
    st.session_state.active_scan_key = None

uploaded_files = st.file_uploader(
    label="Select MRI scan(s) (JPG, JPEG, PNG, BMP, TIFF)",
    type=MRI_ALLOWED_EXTENSIONS,
    accept_multiple_files=True,
)

# Sync session_state.mri_scans with the current uploader list
current_keys = []
for f in uploaded_files or []:
    key = f"{f.name}_{f.size}"
    current_keys.append(key)
    if key not in st.session_state.mri_scans:
        st.session_state.mri_scans[key] = {
            "name": f.name,
            "bytes": f.getvalue(),
            "result": None,
        }
        st.session_state.active_scan_key = key

# Remove scans that were closed via the 'x' button in the uploader
for key in list(st.session_state.mri_scans.keys()):
    if key not in current_keys:
        del st.session_state.mri_scans[key]

if st.session_state.active_scan_key not in st.session_state.mri_scans:
    st.session_state.active_scan_key = current_keys[0] if current_keys else None

if st.session_state.mri_scans:
    # Let the user switch between any uploaded scans
    if len(st.session_state.mri_scans) > 1:
        st.markdown("**Uploaded Scans** — click a scan to view or classify it:")
        tab_cols = st.columns(len(st.session_state.mri_scans))
        for idx, (key, scan) in enumerate(st.session_state.mri_scans.items()):
            is_active = key == st.session_state.active_scan_key
            btn_type = "primary" if is_active else "secondary"
            if tab_cols[idx].button(
                scan["name"],
                key=f"select_scan_{key}",
                type=btn_type,
                use_container_width=True,
            ):
                st.session_state.active_scan_key = key
                st.rerun()

    active_key = st.session_state.active_scan_key
    active_scan = st.session_state.mri_scans[active_key]
    file_bytes = active_scan["bytes"]

    col_left, col_right = st.columns([1, 1.2], gap="large")

    with col_left:
        st.markdown("<h3>Scan Preview</h3>", unsafe_allow_html=True)
        st.image(file_bytes, caption=active_scan["name"], use_container_width=True)
        run_clicked = st.button("Classify Scan", key=f"classify_btn_{active_key}", use_container_width=True)
        if run_clicked:
            with st.spinner("Preprocessing and running inference..."):
                active_scan["result"] = classify_mri_image(file_bytes)

    with col_right:
        st.markdown("<h3>Classification Output</h3>", unsafe_allow_html=True)
        result = active_scan["result"]

        if result is None:
            st.markdown(
                "<div class='nl-panel' style='opacity:0.8;'>"
                "Click <strong>Classify Scan</strong> to run the CNN model on this image."
                "</div>",
                unsafe_allow_html=True,
            )
        elif not result["success"]:
            st.error(result["error"])
        elif result["confidence"] < 0.50:
            st.warning("⚠️ This image doesn't appear to be a brain MRI scan. Please upload a valid MRI image.")
        else:
            label = result["label"]
            confidence = result["confidence"]
            all_probs = result["all_probs"]

            accent_map = {
                "Glioma": "#EF4444",
                "Meningioma": "#A855F7",
                "No Tumor": "#22C55E",
                "Pituitary": "#3B82F6",
            }
            accent = accent_map.get(label, "#3B82F6")

            st.markdown(
                f"""
                <div class='nl-panel' style='border-top: 3px solid {accent};'>
                    <div style='font-size:0.78rem; opacity:0.75; text-transform:uppercase; letter-spacing:0.04em;'>
                        Predicted Category
                    </div>
                    <div style='font-size:1.55rem; font-weight:700; color:{accent}; margin:4px 0;'>
                        {label}
                    </div>
                    <div style='font-size:0.95rem;'>
                        Confidence score: <strong>{confidence * 100:.1f}%</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("<strong>Class Probability Distribution</strong>", unsafe_allow_html=True)
            for cls, prob in sorted(all_probs.items(), key=lambda x: -x[1]):
                pct = prob * 100
                bar_color = accent if cls == label else "#64748B"
                st.markdown(
                    f"""
                    <div style='margin: 8px 0;'>
                        <div style='display:flex; justify-content:space-between; font-size:0.86rem;'>
                            <span>{cls}</span>
                            <span>{pct:.1f}%</span>
                        </div>
                        <div class='nl-bar-track'>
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
                    <p style='font-size:0.92rem; line-height:1.55;'>
                        {explanation['label_explanation']}
                    </p>
                    <p style='font-size:0.88rem; opacity:0.85; margin-bottom:0; line-height:1.5;'>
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
        "<div class='nl-panel' style='opacity:0.8;'>"
        "Upload a brain MRI image above to preview it and run classification."
        "</div>",
        unsafe_allow_html=True,
    )
