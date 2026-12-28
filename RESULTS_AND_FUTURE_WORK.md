# NeuroLens AI — Results, Evaluation Metrics, Limitations & Future Work

**Project:** NeuroLens AI (An Intelligent Medical Scan and Report Explanation System)  
**Institution:** University of Engineering and Technology (UET) — Machine Learning (5th Semester, 2025–2026)  

> **Disclaimer:** NeuroLens AI is a university educational project. It is not a certified medical device and has not been validated for clinical use.

---

## 1. System Overview & What Was Built

NeuroLens AI is a unified Streamlit web application (`app.py`) consisting of two independent modules:

1. **Module A — Brain MRI Classification (`pages/1_MRI_Classifier.py`, `modules/mri_classifier.py`)**
   - Classifies brain MRI scans into four categories: **Glioma**, **Meningioma**, **No Tumor**, and **Pituitary**.
   - Model artifact: `models/neurolens_mri_model.keras`.
2. **Module B — Medical Report & PDF Explainer (`pages/2_Report_Explainer.py`, `modules/report_ocr.py`, `modules/report_parser.py`, `modules/reference_comparison.py`, `modules/explanation_engine.py`)**
   - Extracts text from uploaded **JPG, PNG, and PDF** laboratory reports (supporting both digital/selectable PDFs via `pypdf` and scanned/image-only PDFs via `pdf2image` + Poppler + Tesseract OCR).
   - Parses 9 supported lab tests, compares values against printed or fallback reference ranges (`config/reference_ranges.json`), and generates plain-language educational explanations.

---

## 2. Module A — Brain MRI Classifier: Training & Architecture

### 2.1 Dataset & Splits
- **Dataset:** Brain Tumor MRI Dataset (Masoud Nickparvar, Kaggle; compiled from Figshare, SARTAJ, and Br35H).
- **Input Dimensions:** `224 × 224 × 3` (RGB), normalized to `[0, 1]` (`float32`).
- **Classes (4):** `Glioma`, `Meningioma`, `No Tumor`, `Pituitary`.
- **Evaluated Sample Counts:**
  - **Training Split Evaluation (`results/training/evaluation_metrics.json`):** `5,410` samples (`Glioma`: 1,400, `Meningioma`: 1,386, `No Tumor`: 1,266, `Pituitary`: 1,358).
  - **Testing Split Evaluation (`results/testing/evaluation_metrics.json`):** `1,579` samples (`Glioma`: 383, `Meningioma`: 396, `No Tumor`: 400, `Pituitary`: 400).

### 2.2 Model Architecture (`training/train_model.py` — `NeuroLens_MRI_MobileNetV2`)
The MRI classifier is a **Convolutional Neural Network (CNN) built with MobileNetV2 transfer learning** in TensorFlow/Keras:
- **Base Backbone:** `keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights="imagenet")` with frozen base weights (`trainable = False`).
- **Input Rescaling:** `layers.Rescaling(scale=2.0, offset=-1.0)` to map `[0, 1]` inputs to MobileNetV2's expected `[-1, 1]` range.
- **Classification Head:**
  1. `GlobalAveragePooling2D()`
  2. `Dropout(0.30)`
  3. `Dense(128, activation="relu", kernel_regularizer=l2(1e-4))`
  4. `Dropout(0.30)`
  5. `Dense(4, activation="softmax")` (4 output classes)
- **Compilation:** `Adam(learning_rate=1e-4)`, loss `sparse_categorical_crossentropy`, metric `accuracy`.

### 2.3 Training Hyperparameters & Augmentation (`config/settings.py`, `training/train_model.py`)
- **Batch Size:** `32`
- **Max Epochs:** `15` (with `EarlyStopping` on `val_loss` plateau and learning-rate reduction)
- **Learning Rate:** `1e-4` (`0.0001`)
- **Validation Split:** `15%` (`0.15`)
- **Test Split:** `15%` (`0.15`)
- **Random Seed:** `42`
- **Data Augmentation (Training Only):** `RandomFlip("horizontal")`, `RandomRotation(0.05)` (±5%), `RandomZoom(0.05)` (±5%), and `RandomContrast(0.05)`, applied via `tf.data.Dataset` pipeline. Validation and test sets are never augmented.

### 2.4 Training & Testing Evaluation Metrics

#### Overall Summary
| Metric | Training Split (`n = 5,410`) | Testing Split (`n = 1,579`) |
|---|---|---|
| **Accuracy** | **85.79%** (`0.8579`) | **79.61%** (`0.7961`) |
| **Weighted Precision** | **86.55%** (`0.8655`) | **80.41%** (`0.8041`) |
| **Weighted Recall** | **85.79%** (`0.8579`) | **79.61%** (`0.7961`) |
| **Weighted F1-Score** | **85.62%** (`0.8562`) | **78.66%** (`0.7866`) |
| **Macro Precision** | 86.68% (`0.8668`) | 80.50% (`0.8050`) |
| **Macro Recall** | 86.02% (`0.8602`) | 79.36% (`0.7936`) |
| **Macro F1-Score** | 85.81% (`0.8581`) | 78.57% (`0.7857`) |

#### Per-Class Performance (Testing Split — `n = 1,579`)
| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| **Glioma** | 91.80% (`0.9180`) | 61.36% (`0.6136`) | 73.55% (`0.7355`) | 383 |
| **Meningioma** | 69.71% (`0.6971`) | 59.85% (`0.5985`) | 64.40% (`0.6440`) | 396 |
| **No Tumor** | 85.49% (`0.8549`) | 97.25% (`0.9725`) | 90.99% (`0.9099`) | 400 |
| **Pituitary** | 75.00% (`0.7500`) | 99.00% (`0.9900`) | 85.34% (`0.8534`) | 400 |

#### Per-Class Performance (Training Split — `n = 5,410`)
| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| **Glioma** | 93.37% (`0.9337`) | 82.50% (`0.8250`) | 87.60% (`0.8760`) | 1,400 |
| **Meningioma** | 80.86% (`0.8086`) | 69.48% (`0.6948`) | 74.74% (`0.7474`) | 1,386 |
| **No Tumor** | 95.79% (`0.9579`) | 93.36% (`0.9336`) | 94.56% (`0.9456`) | 1,266 |
| **Pituitary** | 76.72% (`0.7672`) | 98.75% (`0.9875`) | 86.35% (`0.8635`) | 1,358 |

#### Visual Artifacts
- Training curves: `results/training/training_curves.png`
- Training confusion matrix: `results/training/confusion_matrix.png`
- Testing confusion matrix: `results/testing/confusion_matrix.png`

---

## 3. Module B — Medical Report & PDF Explainer: Pipeline & Results

### 3.1 Pipeline Architecture
1. **PDF & Image Ingestion (`modules/report_ocr.py`, `modules/image_preprocessing.py`):**
   - **Digital/Selectable PDFs:** Extracted directly via `pypdf` (`100.0%` text extraction accuracy, no OCR needed).
   - **Scanned/Image-only PDFs:** Rendered to images at `200 DPI` via `pdf2image` + **Poppler (`v26.09.0-0`)**, then preprocessed and passed to Tesseract.
   - **Image Preprocessing:** Grayscale conversion → `3×3` Gaussian blur → Otsu's binarization → **Tesseract OCR (`v5.4.0`)** with `--psm 6`.
   - **OCR Confidence:** Word-level confidence (`0`–`100%`) is computed via `pytesseract.image_to_data` and displayed in the Streamlit UI (`OCR Confidence: XX.X%`).
2. **Lab Value Parsing (`modules/report_parser.py`):**
   - Regex-based alias matching across 9 supported tests: *Hemoglobin, WBC Count, RBC Count, Platelet Count, Fasting Blood Glucose, Creatinine, Total Bilirubin, Sodium, Potassium*.
   - Extracts numeric value, unit, and printed reference range; marks unparseable values as **Uncertain**.
3. **Reference Range Comparison (`modules/reference_comparison.py`):**
   - Prefers the range printed on the report; falls back to `config/reference_ranges.json` when absent.
   - Classifies results as **Within Range**, **Below Range**, **Above Range**, or **Uncertain**.
4. **Explanation Engine (`modules/explanation_engine.py`):**
   - Generates 100% local, rule-based plain-language educational explanations (no external API keys required).

### 3.2 Automated Test & End-to-End Results
- **Unit & Integration Test Suite (`results/pdf_explainer/pytest_results.txt`):**
  - **44 / 44 tests passed** (`4.18s`), covering `test_mri_classifier.py`, `test_report_parser.py`, and `test_reference_comparison.py`.
- **End-to-End OCR & PDF Pipeline (`results/pdf_explainer/e2e_test_results.json`):**
  - **Image OCR (PNG):** `ocr_success: true`, parsed and compared lab results (`Hemoglobin`, `Fasting Blood Glucose`).
  - **Scanned PDF (Poppler + Tesseract):** `ocr_success: true`, `pages: 1`, parsed and compared all 3 synthetic test entries (`Hemoglobin`, `WBC Count`, `Fasting Blood Glucose`).

---

## 4. What Failed & Observed Issues

1. **MRI Classifier — Class Confusion & Generalization Gap:**
   - **Overfitting Gap:** Accuracy drops from `85.79%` on training to `79.61%` on testing (`-6.18%`).
   - **Meningioma & Glioma Underperformance:** `Meningioma` achieved only `59.85%` recall and `64.40%` F1-score on the test set; `Glioma` achieved `61.36%` recall. Visual similarity between Meningioma and Glioma slices, combined with a frozen `MobileNetV2` backbone and `15` max epochs, limited feature specialization.
2. **PDF / OCR Pipeline — Environment & Parsing Edge Cases:**
   - **Missing Dependencies Initially:** `pypdf` was missing from `.venv`, and **Tesseract OCR** + **Poppler** were not installed on the system, causing initial scanned PDF and image OCR runs to fail until installed.
   - **Low-Resolution OCR Misreads:** On synthetic low-resolution PIL-rendered text, Tesseract misread decimal points in reference ranges (e.g., `12.0 - 16.0` → `120 - 160` and `4.0 - 11.0` → `40 - 110`) and superscripts (`x10^9/L` → `x1049/L`), which caused `WBC Count` (`7.6`) to be flagged as `Below Range` instead of `Within Range`.
   - **Missed Line in Image OCR:** In the synthetic PNG test, `WBC Count` was not parsed (`2/3` tests extracted), whereas the scanned PDF extracted `3/3` tests.

---

## 5. Limitations

1. **MRI Classifier Generalization & Class Confusion:**
   - Test accuracy (`79.61%`) is lower than training accuracy (`85.79%`), indicating moderate overfitting.
   - **Meningioma** (`64.40%` F1) and **Glioma** (`61.36%` recall) show the highest confusion, likely due to visual similarity in certain MRI slices and limited training epochs (`15`).
   - Trained only on 2D slices from a single Kaggle benchmark; not validated on multi-center clinical DICOM volumes.
2. **OCR & Regex Parser Sensitivity:**
   - Low-resolution scans, skewed/rotated photos, handwritten notes, or multi-column lab tables can reduce Tesseract accuracy (e.g., `12.0 - 16.0` misread as `120 - 160` on low-res synthetic fonts).
   - Currently limited to **9 predefined lab tests**; tests outside this list are ignored.
3. **Rule-Based Explanations:**
   - Explanations in `explanation_engine.py` are static templates and cannot answer follow-up questions or synthesize relationships across multiple abnormal biomarkers simultaneously.

---

## 6. Future Work

### 6.1 MRI Classifier Improvements
1. **Fine-Tune the MobileNetV2 Backbone:**
   - Currently, the `MobileNetV2` backbone is frozen (`trainable=False`), relying on ImageNet features designed for natural images. Unfreeze the top 30–40 layers and retrain at a low learning rate (~`5e-5`), keeping `BatchNormalization` layers in inference mode. Train beyond `15` epochs to address the `Meningioma` (`64.4%` F1) and `Glioma` (`61.4%` recall) confusion.
2. **Benchmark Stronger Pretrained Backbones:**
   - Compare `EfficientNetB0/B3`, `ResNet50`, `DenseNet121`, and `ConvNeXt-Tiny` against `MobileNetV2` using the same splits and random seed (`42`), reporting accuracy, per-class recall, parameter count, and inference time.
3. **Address Class Confusion Directly:**
   - Apply class-weighted loss or focal loss to boost `Meningioma` and `Glioma` recall, and inspect confused pairs (e.g., `Glioma` predicted as `Meningioma`, and `Meningioma` predicted as `Pituitary`).
4. **Better, More Realistic Augmentation:**
   - Expand beyond mild augmentation (`±5%` rotation, zoom, contrast, horizontal flip) by adding brightness jitter, small translations, Gaussian noise, random cropping, simulated scanner variation (gamma/intensity shifts), and `MixUp`/`CutMix` regularization.
5. **Fix the Generalization Gap & Test for Dataset Shift:**
   - Address the `6.18%` train-to-test drop (`85.79%` → `79.61%`) and larger drop on external internet images by collecting an external test set from independent sources and reporting its accuracy separately.
6. **Stricter Data Leakage Prevention:**
   - Upgrade exact MD5 deduplication to perceptual hashing (`average hash` / `difference hash`) to catch near-duplicates (adjacent slices, recompressed JPEGs) and document deduplication versions across dataset splits.
7. **Confidence Calibration:**
   - Fit temperature scaling on the validation set, add label smoothing (`0.1`), and report Expected Calibration Error (ECE), reliability diagrams, and mean confidence for correct vs. incorrect predictions.
8. **Uncertainty Handling in the App:**
   - Add an `"Uncertain, needs review"` state when calibrated confidence is low or entropy is high, optionally using Monte Carlo Dropout for prediction variance.
9. **Out-of-Distribution (OOD) Detection:**
   - Reject non-MRI uploads using an energy score, max-softmax threshold, or a dedicated MRI vs. non-MRI classifier.
10. **Explainability with Grad-CAM:**
    - Overlay `Grad-CAM` (and optionally `Grad-CAM++` / `Score-CAM`) heatmaps on uploaded MRIs to verify the model focuses on brain tissue rather than borders or text artifacts.
11. **Cross-Validation & Statistical Rigor:**
    - Use stratified 5-fold cross-validation across multiple random seeds, reporting mean ± standard deviation, per-class ROC/AUC, and precision-recall curves.
12. **Ensembling:**
    - Average predictions from 2–3 distinct backbones to improve accuracy and calibration.
13. **Hyperparameter Search:**
    - Systematically tune learning rate, dropout, dense layer size, batch size, and fine-tuning depth using `Keras Tuner` or `Optuna`.
14. **Better Preprocessing:**
    - Add brain-region cropping (removing black borders), per-image intensity normalization, and optional skull-stripping consistently across training and inference.
15. **Move Toward Clinical Realism:**
    - Support DICOM (`.dcm`) uploads, multi-slice/3D volumes, and multi-center validation (long-term, outside semester scope).
16. **App & Deployment Improvements:**
    - Add sample images per class, exportable PDF result reports, batch results tables, model versioning/model cards, and `ONNX`/`TFLite` export for faster inference.

### 6.2 PDF / Lab Report Explainer Improvements
1. **LLM Integration (Gemini & OpenRouter):**
   - Keep the local `pypdf` + Tesseract + regex pipeline as the structured extraction layer, then pass only the structured JSON (test name, value, unit, range, status) to **Google Gemini** (e.g., `gemini-2.5-flash`) or **OpenRouter** via environment variables, `st.secrets`, or a sidebar API key input.
   - Generate patient-friendly summaries that connect related biomarkers (e.g., `Hemoglobin`, `RBC`, and `WBC` together) and suggest non-diagnostic questions to ask a doctor, while keeping `explanation_engine.py` as an automatic offline fallback.
2. **Prompt Safety & Guardrails:**
   - Instruct the LLM never to diagnose or recommend medications/doses, enforce validated structured JSON output, add timeouts/retries/clear error messages, and never hard-code or commit API keys.
3. **Privacy:**
   - Strip personal identifiers (names, IDs, dates of birth, addresses) before sending data to an external API, with a clear user notice and opt-in toggle.
4. **Reducing LLM Hallucination:**
   - Pass parsed values and ranges as the sole source of facts, forbid inventing values, and display extracted values alongside generated text for verification.
5. **Better OCR Quality:**
   - Add automatic deskewing, rotation correction, DPI normalization, upscaling for low-resolution scans, and adaptive thresholding; benchmark Tesseract against `PaddleOCR` or `EasyOCR` to eliminate decimal/superscript misreads (`12.0 - 16.0` → `120 - 160`, `x10^9/L` → `x1049/L`).
6. **Sanity Checks on Parsed Values:**
   - Flag physiologically impossible values (e.g., `Hemoglobin 120 g/dL`) as `Uncertain` and prompt the user for confirmation when a decimal point appears to be lost.
7. **Layout-Aware Table Parsing:**
   - Use `pdfplumber` or table-detection heuristics for multi-column and tabular lab reports.
8. **Editable Results:**
   - Allow users to edit extracted values in the UI before comparison and explanation run.
9. **Expanded Biomarker Coverage:**
   - Extend beyond the current 9 tests to Lipid Panel, Liver Function Tests (`ALT`, `AST`, `ALP`), Thyroid Panel (`TSH`, `T3`, `T4`), `HbA1c`, urea, uric acid, calcium, vitamin D/B12, and urinalysis, with expanded alias lists.
10. **Age- and Sex-Aware Ranges:**
    - Allow optional age/sex input and store structured range rules in `config/reference_ranges.json` while still preferring printed report ranges.
11. **Unit Conversion:**
    - Safely convert compatible units (e.g., `mg/dL` ↔ `mmol/L`) and refuse comparison across incompatible units.
12. **Multi-Language & Handwritten Support:**
    - Add Urdu and additional language OCR packs; keep handwritten reports documented as a known limitation unless a dedicated handwriting model is added.
13. **Trends Over Time:**
    - Support uploading multiple dated reports to plot biomarker trends with out-of-range values highlighted.
14. **Evaluation of the Pipeline:**
    - Build a small labeled benchmark of real (anonymized/consented) reports to measure field-level extraction accuracy and verify LLM summary alignment with ground-truth statuses.
15. **Export & Sharing:**
    - Enable downloading a clean PDF summary of results and explanations for doctor visits.

### 6.3 Shared Project-Level Work
1. **Automated Tests & CI:** Add unit tests for Grad-CAM, calibration, and LLM modules, plus GitHub Actions CI running `pytest` on every push.
2. **Reproducibility:** Pin dependency versions, log experiments (seed, config, metrics), and save a model card with each trained model.
3. **Packaging:** Add a `Dockerfile` bundling Tesseract OCR and Poppler so the app runs without manual system installs.
4. **Ethics & Safety:** Keep the *"not a medical device"* disclaimer visible on every page and document known failure cases.

<!-- NeuroLens AI -->
