"""
NeuroLens AI — Model Information & About Page
=============================================
Presents dataset details, CNN architecture, evaluation metrics,
and project attribution in a tabbed layout.
"""

import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import (
    CONFUSION_MATRIX_PATH,
    MRI_CLASSES,
    MRI_IMAGE_SIZE,
    TRAINING_CURVES_PATH,
)
from modules.mri_classifier import load_evaluation_metrics
from modules.ui_theme import apply_theme, render_sidebar

st.set_page_config(
    page_title="About — NeuroLens AI",
    layout="wide",
)

apply_theme()
render_sidebar("Model Architecture, Evaluation & Credits")

st.markdown("<h1>Model Information &amp; About</h1>", unsafe_allow_html=True)
st.markdown(
    "<p style='color:#475569; margin-top:0;'>"
    "Technical documentation, CNN architecture, evaluation metrics, and dataset attribution."
    "</p>",
    unsafe_allow_html=True,
)
st.divider()

tab_overview, tab_arch, tab_eval, tab_refs = st.tabs(
    ["Overview & Dataset", "CNN Architecture", "Evaluation Results", "Stack & Credits"]
)

with tab_overview:
    st.markdown(
        """
        <div class='nl-panel'>
            <h3 style='margin-top:0;'>Project Summary</h3>
            <p style='color:#334155; font-size:0.93rem;'>
                NeuroLens AI is a university Machine Learning semester project developed at
                the University of Engineering and Technology (UET). It combines CNN-based
                brain MRI classification with OCR-based laboratory report explanation.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<h3>Brain Tumor MRI Dataset</h3>", unsafe_allow_html=True)
    st.markdown(
        """
        The CNN is trained on the publicly available **Brain Tumor MRI Dataset**
        (compiled by Masoud Nickparvar), combining images from three sources:

        - **Figshare** (Cheng et al., 2015) — Glioma, Meningioma, Pituitary
        - **SARTAJ Dataset** — Supplementary multi-class MRI scans
        - **Br35H Dataset** — Additional No Tumor MRI scans

        Approximate size: **7,023 images** across **4 classes** (Glioma, Meningioma,
        No Tumor, Pituitary), resized to **224 x 224** RGB during preprocessing.
        Duplicate images across splits are filtered using MD5 hashing in
        `training/data_preparation.py`.
        """
    )

with tab_arch:
    st.markdown("<h3>NeuroLens_MRI_CNN Architecture</h3>", unsafe_allow_html=True)
    layers_info = [
        ("Input", f"({MRI_IMAGE_SIZE[0]}, {MRI_IMAGE_SIZE[1]}, 3)"),
        ("Conv2D(32, 3x3) + BatchNorm + ReLU + MaxPool(2x2) + Dropout(0.25)", "Block 1"),
        ("Conv2D(64, 3x3) + BatchNorm + ReLU + MaxPool(2x2) + Dropout(0.25)", "Block 2"),
        ("Conv2D(128, 3x3) + BatchNorm + ReLU + MaxPool(2x2) + Dropout(0.30)", "Block 3"),
        ("Conv2D(256, 3x3) + BatchNorm + ReLU + MaxPool(2x2) + Dropout(0.30)", "Block 4"),
        ("GlobalAveragePooling2D", "Reduces parameter count and overfitting"),
        ("Dense(256, ReLU) + Dropout(0.50)", "Classifier hidden layer 1"),
        ("Dense(128, ReLU) + Dropout(0.30)", "Classifier hidden layer 2"),
        ("Dense(4, Softmax)", "4-class probability output"),
    ]
    for layer_name, note in layers_info:
        st.markdown(
            f"<div class='nl-layer-row'>{layer_name} "
            f"<span class='nl-layer-note'>— {note}</span></div>",
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        **Training Configuration:**
        - Optimizer: Adam (`lr = 1e-4`)
        - Loss: Sparse Categorical Cross-Entropy
        - Batch size: 32 | Max epochs: 25
        - Callbacks: EarlyStopping (`patience=6`), ReduceLROnPlateau (`patience=3`), ModelCheckpoint
        - Augmentation (training split only): horizontal flip, +/-10% rotation, zoom, and contrast
        """
    )

with tab_eval:
    metrics = load_evaluation_metrics()
    if metrics is None:
        st.info(
            "Evaluation metrics have not been generated yet. Run "
            "`python training/evaluate_model.py --dataset_path /path/to/BrainTumorMRI` "
            "after training."
        )
    else:
        c1, c2, c3, c4 = st.columns(4)
        metric_items = [
            ("accuracy", "Test Accuracy"),
            ("precision_weighted", "Precision"),
            ("recall_weighted", "Recall"),
            ("f1_weighted", "F1-Score"),
        ]
        for col, (key, label) in zip([c1, c2, c3, c4], metric_items):
            with col:
                val = metrics.get(key)
                val_str = f"{val * 100:.1f}%" if isinstance(val, float) else "N/A"
                st.markdown(
                    f"<div class='nl-metric'>"
                    f"<div class='nl-metric-label'>{label}</div>"
                    f"<div class='nl-metric-value'>{val_str}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

        st.caption(f"Evaluated on {metrics.get('num_test_samples', '?')} independent test samples.")

        img_c1, img_c2 = st.columns(2, gap="large")
        with img_c1:
            if os.path.isfile(TRAINING_CURVES_PATH):
                st.image(TRAINING_CURVES_PATH, caption="Training & Validation Curves")
        with img_c2:
            if os.path.isfile(CONFUSION_MATRIX_PATH):
                st.image(CONFUSION_MATRIX_PATH, caption="Test Set Confusion Matrix")

        if "per_class_report" in metrics:
            st.markdown("<h3>Per-Class Performance</h3>", unsafe_allow_html=True)
            report = metrics["per_class_report"]
            rows = []
            for cls in MRI_CLASSES:
                if cls in report:
                    r = report[cls]
                    rows.append(
                        {
                            "Class": cls,
                            "Precision": f"{r.get('precision', 0):.3f}",
                            "Recall": f"{r.get('recall', 0):.3f}",
                            "F1-Score": f"{r.get('f1-score', 0):.3f}",
                            "Support": int(r.get("support", 0)),
                        }
                    )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with tab_refs:
    st.markdown(
        """
        ### Technology Stack
        - **Deep Learning:** TensorFlow, Keras
        - **Classical ML & Metrics:** Scikit-learn, NumPy, Pandas
        - **Image Processing:** OpenCV, Pillow
        - **OCR & PDF:** Tesseract OCR (`pytesseract`), `pdf2image`
        - **Visualization:** Matplotlib, Seaborn
        - **Web Interface:** Streamlit

        ### Project Metadata
        - **Project Name:** NeuroLens AI (originally proposed as MediMind AI)
        - **Institution:** University of Engineering and Technology (UET)
        - **Course:** Machine Learning (5th Semester)

        Full dataset citations and library attributions are documented in `REFERENCES.md`.
        """
    )
