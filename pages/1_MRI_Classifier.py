# -*- coding: utf-8 -*-
"""
NeuroLens AI — Brain MRI Classifier Page
========================================
Handles MRI image upload, preprocessing, CNN inference, and explanation.
"""

import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import MRI_ALLOWED_EXTENSIONS, MRI_CLASSES
from modules.explanation_engine import explain_mri_prediction, get_gemini_api_key
from modules.gradcam import make_gradcam, overlay_heatmap, render_heatmap_rgb
from modules.image_preprocessing import load_image_from_bytes, preprocess_for_inference
from modules.llm_explainer import explain_mri_result
from modules.mri_classifier import _load_model, classify_mri_image, is_model_available
from modules.pdf_report import generate_mri_pdf_report
from modules.ui_theme import apply_theme, render_sidebar

st.set_page_config(
    page_title="MRI Classifier - NeuroLens AI",
    layout="wide",
)

apply_theme()
render_sidebar("Module A: Brain MRI Classification")


def _resolve_gemini_key() -> str:
    """Read Gemini key from st.secrets, .env/env var, or optional sidebar input."""
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
        if secret_key and str(secret_key).strip():
            return str(secret_key).strip()
    except Exception:
        pass

    env_key = get_gemini_api_key()
    if env_key:
        return env_key

    return st.sidebar.text_input(
        "AI API Key (optional)",
        type="password",
        help="Optional: used for AI Explanation if not set in .env or st.secrets.",
    ).strip()


resolved_api_key = _resolve_gemini_key()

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


@st.cache_resource
def get_cached_mri_model():
    """Cache the loaded Keras model in Streamlit resources for inference & Grad-CAM."""
    return _load_model()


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
            "orig_rgb": None,
            "preprocessed": None,
            "heatmaps": {},
            "ai_analysis": None,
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
        st.markdown("**Uploaded Scans** - click a scan to view or classify it:")
        tab_cols = st.columns(len(st.session_state.mri_scans))
        for idx, (key, scan) in enumerate(st.session_state.mri_scans.items()):
            is_active = key == st.session_state.active_scan_key
            btn_type = "primary" if is_active else "secondary"
            if tab_cols[idx].button(
                scan["name"],
                key=f"select_scan_{key}",
                type=btn_type,
                width="stretch",
            ):
                st.session_state.active_scan_key = key
                st.rerun()

    active_key = st.session_state.active_scan_key
    active_scan = st.session_state.mri_scans[active_key]
    file_bytes = active_scan["bytes"]

    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown("<h3>Scan Preview</h3>", unsafe_allow_html=True)
        st.image(file_bytes, caption=active_scan["name"], width="stretch")
        run_clicked = st.button("Classify Scan", key=f"classify_btn_{active_key}", width="stretch")
        if run_clicked:
            with st.spinner("Preprocessing and running inference..."):
                active_scan["result"] = classify_mri_image(file_bytes)
                active_scan["heatmaps"] = {}
                active_scan["ai_analysis"] = None
                try:
                    orig_rgb = load_image_from_bytes(file_bytes)
                    preprocessed = preprocess_for_inference(orig_rgb) if orig_rgb is not None else None
                    active_scan["orig_rgb"] = orig_rgb
                    active_scan["preprocessed"] = preprocessed
                    res = active_scan["result"]
                    if res and res.get("success") and preprocessed is not None:
                        pred_idx = MRI_CLASSES.index(res["label"])
                        model = get_cached_mri_model()
                        heatmap, _ = make_gradcam(model, preprocessed, class_index=pred_idx)
                        if heatmap is not None:
                            active_scan["heatmaps"][pred_idx] = heatmap
                except Exception:
                    pass

    result = active_scan["result"]
    show_full_analysis = False

    with col_right:
        st.markdown("<h3>Classification Output</h3>", unsafe_allow_html=True)

        if result is None:
            st.markdown(
                "<div class='nl-panel' style='opacity:0.8; min-height:260px; display:flex; align-items:center;'>"
                "Click <strong>Classify Scan</strong> to run the CNN model on this image."
                "</div>",
                unsafe_allow_html=True,
            )
        elif not result["success"]:
            st.error(result["error"])
        elif result["confidence"] < 0.50:
            st.warning("⚠️ This image doesn't appear to be a brain MRI scan. Please upload a valid MRI image.")
        else:
            show_full_analysis = True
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
                <div class='nl-panel' style='border-top: 3px solid {accent}; margin-bottom: 14px;'>
                    <div style='font-size:0.78rem; opacity:0.75; text-transform:uppercase; letter-spacing:0.04em;'>
                        Predicted Category
                    </div>
                    <div style='font-size:1.65rem; font-weight:700; color:{accent}; margin:6px 0;'>
                        {label}
                    </div>
                    <div style='font-size:0.95rem;'>
                        Confidence score: <strong>{confidence * 100:.1f}%</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            probs_html = "".join(
                f"""
                <div style='margin: 12px 0;'>
                    <div style='display:flex; justify-content:space-between; font-size:0.88rem; margin-bottom:4px;'>
                        <span>{cls}</span>
                        <span style='font-weight:600;'>{prob * 100:.1f}%</span>
                    </div>
                    <div class='nl-bar-track'>
                        <div style='background:{accent if cls == label else "#64748B"}; width:{prob * 100:.1f}%; height:100%; border-radius:3px;'></div>
                    </div>
                </div>
                """
                for cls, prob in sorted(all_probs.items(), key=lambda x: -x[1])
            )
            st.markdown(
                f"""
                <div class='nl-panel'>
                    <div style='font-weight:600; font-size:0.95rem; margin-bottom:8px;'>
                        Class Probability Distribution
                    </div>
                    {probs_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

    if show_full_analysis:
        explanation = explain_mri_prediction(label, confidence, all_probs)
        label_exp_clean = explanation["label_explanation"].replace("—", "-").replace("–", "-")
        conf_note_clean = explanation["confidence_note"].replace("—", "-").replace("–", "-")
        st.markdown(
            f"<div class='nl-panel' style='margin-top:16px;'>"
            f"<h3 style='margin-top:0;'>Interpretation Notes</h3>"
            f"<p style='font-size:0.94rem; line-height:1.6;'>"
            f"{label_exp_clean}"
            f"</p>"
            f"<p style='font-size:0.90rem; opacity:0.85; margin-bottom:0; line-height:1.55;'>"
            f"{conf_note_clean}"
            f"</p>"
            f"</div>",
            unsafe_allow_html=True,
        )

        # Model Attention Explainability Section
        pred_overlay_for_pdf = None
        try:
            with st.expander("Where did the model look?", expanded=True):
                ctrl_col1, ctrl_col2 = st.columns(2, gap="medium")
                with ctrl_col1:
                    selected_class = st.selectbox(
                        "Explain class:",
                        options=MRI_CLASSES,
                        index=MRI_CLASSES.index(label),
                        key=f"gradcam_cls_{active_key}",
                    )
                with ctrl_col2:
                    alpha = st.slider(
                        "Heatmap opacity",
                        min_value=0.2,
                        max_value=0.8,
                        value=0.4,
                        step=0.05,
                        key=f"gradcam_alpha_{active_key}",
                    )

                selected_idx = MRI_CLASSES.index(selected_class)
                if active_scan.get("orig_rgb") is None:
                    active_scan["orig_rgb"] = load_image_from_bytes(file_bytes)
                if active_scan.get("preprocessed") is None and active_scan["orig_rgb"] is not None:
                    active_scan["preprocessed"] = preprocess_for_inference(active_scan["orig_rgb"])

                heatmaps = active_scan.setdefault("heatmaps", {})
                if selected_idx not in heatmaps and active_scan.get("preprocessed") is not None:
                    model = get_cached_mri_model()
                    hmap, _ = make_gradcam(model, active_scan["preprocessed"], class_index=selected_idx)
                    if hmap is not None:
                        heatmaps[selected_idx] = hmap

                heatmap = heatmaps.get(selected_idx)
                orig_rgb = active_scan.get("orig_rgb")

                if heatmap is not None and orig_rgb is not None:
                    overlay_img = overlay_heatmap(orig_rgb, heatmap, alpha=alpha)
                    pred_idx = MRI_CLASSES.index(label)
                    if pred_idx in heatmaps:
                        pred_overlay_for_pdf = overlay_heatmap(orig_rgb, heatmaps[pred_idx], alpha=alpha)
                    h, w = orig_rgb.shape[:2]
                    heatmap_only = render_heatmap_rgb(heatmap, (w, h))

                    if confidence < 0.60:
                        st.caption("Low confidence: heatmap may be diffuse.")

                    c1, c2, c3 = st.columns(3, gap="medium")
                    with c1:
                        st.image(orig_rgb, caption="Original MRI", width="stretch")
                    with c2:
                        if overlay_img is not None:
                            st.image(
                                overlay_img,
                                caption=f"Attention Overlay ({selected_class})",
                                width="stretch",
                            )
                    with c3:
                        if heatmap_only is not None:
                            st.image(
                                heatmap_only,
                                caption="Heatmap Only",
                                width="stretch",
                            )

                    st.markdown(
                        """
                        <div style='margin: 10px 0 12px 0;'>
                            <div style='height: 10px; border-radius: 5px;
                                background: linear-gradient(90deg, #00008B 0%, #00BFFF 30%, #FFFF00 65%, #FF0000 100%);'>
                            </div>
                            <div style='display:flex; justify-content:space-between; font-size:0.78rem; opacity:0.8; margin-top:4px;'>
                                <span>Lower influence</span>
                                <span>Higher influence</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    st.caption(
                        "Warm colors mark regions that most increased the score for the selected class. "
                        "A heatmap shows model attention, not a diagnosis. If the highlighted area is "
                        "outside the brain or on image borders or text, the prediction should not be trusted."
                    )
                else:
                    st.caption("Attention heatmap could not be generated for this scan.")
        except Exception:
            st.caption("Attention heatmap is unavailable for this scan.")

        # AI Explanation Section (uses AI engine with automatic local fallback)
        ai_text_for_pdf = None
        with st.expander("AI Explanation", expanded=True):
            if active_scan.get("ai_analysis") is None:
                with st.spinner("Generating explanation..."):
                    active_scan["ai_analysis"] = explain_mri_result(
                        predicted_class=label,
                        confidence=confidence,
                        probabilities=all_probs,
                        api_key=resolved_api_key or None,
                    )
            ai_res = active_scan["ai_analysis"]
            ai_text_for_pdf = (ai_res.get("text", "") or "").replace("—", "-").replace("–", "-")
            if ai_res.get("error"):
                st.warning(ai_res["error"])
            st.markdown(ai_text_for_pdf)

        # Download Full Result as PDF
        try:
            pdf_bytes = generate_mri_pdf_report(
                scan_name=active_scan["name"],
                label=label,
                confidence=confidence,
                all_probs=all_probs,
                explanation=explanation,
                orig_rgb=active_scan.get("orig_rgb"),
                overlay_rgb=pred_overlay_for_pdf,
                ai_analysis_text=ai_text_for_pdf,
            )
            base_name = active_scan["name"].rsplit(".", 1)[0]
            st.download_button(
                label="Download Result as PDF",
                data=pdf_bytes,
                file_name=f"{base_name}_neurolens_report.pdf",
                mime="application/pdf",
                width="stretch",
                key=f"download_pdf_{active_key}",
            )
        except Exception as exc:
            st.caption(f"PDF export unavailable: {exc}")

        st.markdown(
            f"""
            <div class='nl-notice' style='margin-top:16px; padding:16px 20px; border-radius:10px; border-left:4px solid #F59E0B;'>
                <div style='font-size:0.95rem; font-weight:700; margin-bottom:6px; letter-spacing:0.01em;'>
                    ⚠️ Educational &amp; Clinical Disclaimer
                </div>
                <div style='font-size:0.88rem; line-height:1.55; opacity:0.92;'>
                    {explanation['disclaimer'].replace('IMPORTANT DISCLAIMER: ', '')}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
else:
    st.markdown(
        "<div class='nl-panel' style='opacity:0.8;'>"
        "Upload a brain MRI image above to preview it and run classification."
        "</div>",
        unsafe_allow_html=True,
    )
