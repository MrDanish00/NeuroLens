# NeuroLens AI — Complete Project Master Guide

**University of Engineering and Technology (UET) | Machine Learning — 5th Semester | 2025–2026**  
**System:** An Intelligent Medical Scan (Brain MRI) & Laboratory Report Explanation System  

> **Educational & Clinical Disclaimer:** NeuroLens AI is a university educational project. It is not a certified medical device and has not been validated for clinical use. Never use this tool to make health decisions; always consult a qualified healthcare professional.

---

## 1. What Was Built & Why

Medical imaging and laboratory reports are notoriously difficult for patients and students to interpret without specialist training. **NeuroLens AI** demonstrates how modern machine learning, computer vision, OCR, and large language models can be combined into a single, accessible educational web application (`app.py` in Streamlit):

- **Module A — Brain MRI Classifier (`pages/1_MRI_Classifier.py`):**
  - Classifies brain MRI scans into 4 categories: **Glioma**, **Meningioma**, **No Tumor**, and **Pituitary**.
  - Provides **Grad-CAM** visual attention heatmaps (*"Where did the model look?"*) so users can inspect which image regions drove the prediction.
  - Provides a **Gemini AI Explanation** (with automatic local rule-based fallback) and a **Download Result as PDF** export (`modules/pdf_report.py`) embedding the MRI scan, attention overlay, probabilities, and disclaimers.
- **Module B — Medical Report & PDF Explainer (`pages/2_Report_Explainer.py`):**
  - Accepts **JPG, PNG, and PDF** laboratory reports (both digital/selectable PDFs via `pypdf` and scanned/image-only PDFs via `pdf2image` + **Poppler** + **Tesseract OCR**).
  - Parses 9 supported biomarkers, compares them against printed or fallback reference ranges (`config/reference_ranges.json`), displays word-level **OCR Confidence**, and generates both local rule-based explanations and **Gemini AI Detailed Analysis** with suggested non-prescriptive measures.

---

## 2. Complete Project Timeline (Phases 1–4)

### Phase 1: Diagnosis of Overfitting, Collapse & Data Leakage (`first_implementation_plan.md`)
- **Problem:** The initial 4-block CNN trained from scratch (`32 → 64 → 128 → 256` filters) memorized dataset artifacts and produced overconfident (>90–95%) predictions. When image resolution was raised to `224×224` with `lr=1e-4` and mild augmentation, the from-scratch CNN **collapsed to 25% validation accuracy** (random guessing, predicting *Pituitary* for every scan).
- **Root Causes Identified:** High capacity from scratch, uncalibrated softmax outputs, and exact-MD5-only deduplication.

### Phase 2: Transfer Learning with MobileNetV2 (`second_implementation_plan.md`)
- **Environment & Data:** Created `.venv` (Python 3.13), configured `DATASET_DIR = Data/` in `config/settings.py`, and audited deduplication (`5,410` unique training images after removing `190` duplicates; `1,579` testing images in `Data/Testing`).
- **Model Upgrade:** Replaced the from-scratch CNN with **MobileNetV2 transfer learning** (`weights="imagenet"`, frozen backbone), `GlobalAveragePooling2D`, `Dropout(0.30)`, `Dense(128, relu, l2=1e-4)`, and `Dense(4, softmax)`.
- **Result:** Resolved the 25% collapse, reaching **85.79% training accuracy** and **79.61% test accuracy** (`models/neurolens_mri_model.keras`).

### Phase 3: Explainability, PDF/OCR Pipeline & AI Integration (`third_implementation_plan.md`)
- **Grad-CAM (`modules/gradcam.py`):** Implemented gradient-weighted class activation mapping targeting `mobilenetv2`'s `out_relu` (`7×7×1280`) layer, with `JET` colormap overlays, opacity slider (`0.2`–`0.8`), class selector, and `try/except` safety.
- **PDF & OCR (`modules/report_ocr.py`):** Installed `pypdf`, **Tesseract OCR 5.4.0**, and **Poppler 26.09.0-0**; added word-level OCR confidence (`pytesseract.image_to_data`).
- **AI Explainer (`modules/llm_explainer.py`, `modules/explanation_engine.py`):** Integrated Google Gemini (`gemini-3.1-flash-lite` via `.env`) sending **only structured JSON** (no raw images or personal identifiers), with 8s timeout, `429`/`503` rate-limit handling, and automatic local fallback.
- **PDF Export (`modules/pdf_report.py`):** Added professional A4 PDF report generation with embedded MRI and attention overlay images.

### Phase 4: Fine-Tuning MobileNetV2 (`forth_implementation_plan.md`)
- **Backup:** Protected the working model at `models/neurolens_mri_model_backup.keras`.
- **Fine-Tuning (`--finetune` in `training/train_model.py`):** Unfroze the **last 35 layers** of `MobileNetV2` while keeping all `BatchNormalization` layers **frozen** (`trainable=False`), recompiled with `Adam(learning_rate=5e-5)`, and trained for up to 12 epochs (`EarlyStopping(patience=4)`, `ReduceLROnPlateau(patience=2)`).
- **Result:** Validation accuracy jumped to **96.80%** (epoch 11) and **Test Accuracy jumped from 79.61% → 92.97% (+13.36%)**, with **Glioma recall** rising `61.36% → 79.90%` and **Meningioma recall** rising `59.85% → 93.18%`.
- **Deployment & Recalibration:** Switched `MODEL_PATH` in `config/settings.py` to `models/neurolens_mri_model_finetuned.keras`, re-verified Grad-CAM, and recalibrated **Temperature Scaling** on `X_val` (`n = 812`) to **Optimal `T = 1.41`** (NLL improved from `0.1361` → `0.1246`).

---

## 3. Model Architecture & Key Terminologies

| Term / Component | What It Is & Why We Used It |
|---|---|
| **CNN (Convolutional Neural Network)** | Deep learning architecture that extracts spatial hierarchies of edges, textures, and shapes from images using learned filters. |
| **Transfer Learning (`MobileNetV2`)** | Reusing weights pretrained on 1.4M ImageNet images (`224×224×3`) instead of training from scratch, preventing collapse on ~5,400 MRI scans. |
| **Frozen vs. Fine-Tuned Backbone** | Freezing keeps ImageNet weights fixed; unfreezing the top 35 layers at `lr=5e-5` adapts high-level features specifically to brain MRI anatomy. |
| **`BatchNormalization` in Inference Mode** | Keeping `BatchNorm` layers frozen (`trainable=False`) during fine-tuning prevents unstable batch-statistic shifts on small batches (`batch_size=32`). |
| **`GlobalAveragePooling2D`** | Averages each `7×7` feature map into a single number (`1280`-dim vector), drastically reducing parameters and overfitting vs. `Flatten()`. |
| **`Dropout(0.30)` & `L2(1e-4)`** | Regularization techniques that randomly zero 30% of activations and penalize large weights to improve generalization. |
| **Grad-CAM (`out_relu`)** | Computes gradients of the target class score w.r.t. the final conv feature map (`7×7×1280`) to visualize which brain regions drove the prediction. |
| **Temperature Scaling (`T = 1.41`)** | Post-hoc calibration dividing logits by `T` before softmax so predicted probabilities better reflect true accuracy (lower Negative Log-Likelihood). |
| **OCR (`Tesseract` + `Poppler` + `pypdf`)** | `pypdf` extracts exact text from digital PDFs (`100%` confidence); `Poppler` renders scanned PDFs at `200 DPI` for `Tesseract` (`--psm 6`). |

---

## 4. Complete Evaluation Metrics

### 4.1 MRI Classifier — Before vs. After Fine-Tuning (`Data/Testing`, `n = 1,579`)

| Metric | From-Scratch CNN | Frozen MobileNetV2 | Fine-Tuned MobileNetV2 | Net Gain (Frozen → Fine-Tuned) |
|---|---:|---:|---:|---:|
| **Test Accuracy** | ~25.00% (collapsed) | 79.61% | **92.97%** | **+13.36%** |
| **Weighted Precision** | — | 80.41% | **93.35%** | **+12.94%** |
| **Weighted Recall** | — | 79.61% | **92.97%** | **+13.36%** |
| **Weighted F1-Score** | — | 78.66% | **92.86%** | **+14.20%** |
| **Glioma Recall** | — | 61.36% | **79.90%** | **+18.54%** |
| **Meningioma Recall** | — | 59.85% | **93.18%** | **+33.33%** |
| **No Tumor Recall** | — | 97.25% | **98.75%** | **+1.50%** |
| **Pituitary Recall** | — | 99.00% | **99.50%** | **+0.50%** |

### 4.2 Raw Confusion Matrix — Fine-Tuned Model (`Data/Testing`, `n = 1,579`)
```text
Predicted →    Glioma  Meningioma  No Tumor  Pituitary
Glioma            306          57         9         11
Meningioma          5         369         3         19
No Tumor            1           3       395          1
Pituitary           0           2         0        398
```

### 4.3 Module B & Automated Test Suite
- **`pytest -v`:** **51 / 51 tests passed** (`test_gradcam.py`, `test_llm_explainer.py`, `test_mri_classifier.py`, `test_reference_comparison.py`, `test_report_parser.py`).
- **End-to-End PDF/OCR:** Verified on digital PDFs (`pypdf`), scanned PDFs (`Poppler` + `Tesseract`), and image reports (`PNG`/`JPG`).

---

## 5. Limitations & Future Work

### Key Limitations
1. **Remaining Glioma → Meningioma Confusion:** `57` Glioma test scans were still predicted as Meningioma (`79.90%` Glioma recall).
2. **Dataset Scope:** Trained on 2D slices from a single Kaggle benchmark; not validated on multi-center 3D DICOM volumes.
3. **OCR & Parser Sensitivity:** Low-resolution scans can misread decimals/superscripts, and the regex parser covers 9 predefined lab tests.

### Future Work
- **MRI:** Benchmark `EfficientNetB0/B3`, `ResNet50`, and `DenseNet121`; add perceptual-hash deduplication; apply `MixUp`/`CutMix` and focal loss; integrate out-of-distribution (OOD) detection and 5-fold cross-validation.
- **PDF/Report Explainer:** Add `pdfplumber` layout-aware table parsing, automatic image deskewing, editable extracted values in the UI, and expanded panels (Lipid, LFTs, Thyroid, HbA1c).

<!-- NeuroLens AI -->
