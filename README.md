# NeuroLens

## An Intelligent Medical Scan and Report Explanation System

> **Important Disclaimer:** NeuroLens is an educational machine learning project.
> It is not a certified medical device and has not been validated for clinical use.
> Never use this tool to make health decisions.
> Always consult a qualified healthcare professional.

---

## Table of Contents

1. [Project Introduction](#project-introduction)
2. [Problem Statement](#problem-statement)
3. [Project Objectives](#project-objectives)
4. [System Architecture](#system-architecture)
5. [Module A — Brain MRI Classification](#module-a--brain-mri-classification)
6. [Module B — Medical Report Explanation](#module-b--medical-report-explanation)
7. [Dataset Details](#dataset-details)
8. [CNN Architecture](#cnn-architecture)
9. [Model Training Methodology](#model-training-methodology)
10. [Evaluation Methodology](#evaluation-methodology)
11. [OCR and Report Processing Methodology](#ocr-and-report-processing-methodology)
12. [Technology Stack](#technology-stack)
13. [Installation](#installation)
14. [Running the Application](#running-the-application)
15. [Running Tests](#running-tests)
16. [Limitations](#limitations)
17. [Future Improvements](#future-improvements)
18. [References](#references)

---

## Project Introduction

NeuroLens is a machine learning application for automated medical scan and laboratory report analysis.
The original proposal was submitted under the name MediMind; the final project name is **NeuroLens**.

The system contains two unified modules:

- **Module A — Brain MRI Validator & Tumor Classifier:**
  - **NeuroLens MRI Guard:** A binary `MobileNetV2` input validator (`99.95%` test accuracy, `0.12%` FAR, `0.00%` FRR) that checks whether an uploaded image is a valid Brain MRI before running tumor classification.
  - **4-CNN Suite & Stacking Ensemble:** Classifies brain MRI images into four categories (`Glioma`, `Meningioma`, `No Tumor`, `Pituitary`) using `ResNet50`, `DenseNet121`, `MobileNetV2`, and `EfficientNetB0` combined via a `LogisticRegression` **Stacking Ensemble** (`88.42%` test accuracy on `data/Data_Clean/Testing`).
  - **Explainability & Export:** Includes **Grad-CAM** visual attention heatmaps, **Gemini AI** plain-language explanations (with automatic local fallback), and **PDF Report Export**.
- **Module B — Medical Report & PDF Explainer:**
  - Reads medical laboratory reports (JPG, PNG, digital PDFs via `pypdf`, and scanned PDFs via `pdf2image` + Poppler + Tesseract OCR), extracts test values, compares them against reference ranges, and provides both local rule-based and **Gemini AI** explanations.

The two modules are connected through a single Streamlit web interface.

---

## Problem Statement

Medical imaging reports and laboratory test results are often difficult for patients and
students to interpret without specialist training.  While clinical interpretation must
always be done by qualified professionals, there is educational value in building systems
that can demonstrate how AI approaches these problems.

This project addresses two specific challenges:

1. **Brain MRI classification** — manually identifying tumor types in MRI scans requires
   expert radiology training.  CNNs have demonstrated promising performance on this task
   in research settings.
2. **Lab report reading** — laboratory reports contain numerical values and reference
   ranges that patients often cannot interpret.  An automated system that extracts values
   and compares them against ranges could be a useful educational aid.

---

## Project Objectives

1. Train a CNN to classify brain MRI images into four classes.
2. Implement a complete OCR-based pipeline for medical report processing.
3. Provide plain-language, educational explanations for all outputs.
4. Build a professional Streamlit interface connecting both modules.
5. Document the system honestly, including its limitations.
6. Maintain academic integrity throughout development.

---

## System Architecture

```
NeuroLens-AI/
│
├── app.py                      # Main Streamlit entry point (Home page)
│
├── pages/
│   ├── 1_MRI_Classifier.py    # Module A interface
│   ├── 2_Report_Explainer.py  # Module B interface
│   └── 3_About.py             # Model info, evaluation, credits
│
├── modules/
│   ├── __init__.py
│   ├── image_preprocessing.py  # Image loading, resizing, normalization, OCR prep
│   ├── mri_classifier.py       # Model loading, inference
│   ├── report_ocr.py           # Tesseract OCR for images and PDFs
│   ├── report_parser.py        # Lab value extraction using regex
│   ├── reference_comparison.py # Range comparison engine
│   └── explanation_engine.py   # Plain-language explanation generation
│
├── training/
│   ├── data_preparation.py     # Dataset loading and train/val/test splitting
│   ├── train_model.py          # CNN training script
│   └── evaluate_model.py       # Evaluation script (metrics + confusion matrix)
│
├── config/
│   ├── settings.py             # Central configuration (paths, hyper-parameters)
│   └── reference_ranges.json   # Fallback lab reference ranges
│
├── models/
│   ├── README.md
│   └── neurolens_mri_model.keras  # Generated by training (not committed to Git)
│
├── results/
│   ├── evaluation_metrics.json    # Generated by evaluate_model.py
│   ├── confusion_matrix.png       # Generated by evaluate_model.py
│   └── training_curves.png        # Generated by train_model.py
│
├── tests/
│   ├── test_mri_classifier.py
│   ├── test_report_parser.py
│   └── test_reference_comparison.py
│
├── requirements.txt
├── README.md
├── REFERENCES.md
└── .gitignore
```

---

## Module A — Brain MRI Classification

### How It Works

1. The user uploads a brain MRI image (JPG, PNG, BMP, or TIFF).
2. The image is loaded, converted to RGB, resized to 224×224 pixels, and normalized.
3. The preprocessed image is passed through the trained CNN.
4. The model returns a probability vector for the four classes.
5. The class with the highest probability is reported as the prediction.
6. The confidence score and a plain-language explanation are displayed.

### Classes

| Class | Description |
|---|---|
| Glioma | Tumor originating in the glial cells |
| Meningioma | Tumor growing from the brain's surrounding membranes |
| No Tumor | No tumor-related characteristics detected |
| Pituitary | Tumor on the pituitary gland |

---

## Module B — Medical Report Explanation

### How It Works

1. The user uploads a lab report (JPG, PNG, or PDF).
2. The image is preprocessed (grayscale, denoised, thresholded).
3. Tesseract OCR extracts the raw text.
4. The parser scans the text for recognised laboratory test names and their values.
5. Extracted values are compared against the reference ranges printed on the report.
   If no printed range is found, a fallback from `config/reference_ranges.json` is used.
6. Each result is classified as Within Range, Below Range, Above Range, or Uncertain.
7. Plain-language explanations are generated for every result.

### Supported Tests

Hemoglobin, WBC Count, RBC Count, Platelet Count, Fasting Blood Glucose,
Creatinine, Total Bilirubin, Sodium, Potassium.

---

## Dataset Details

### Brain MRI Classification Datasets (`data/Data_Clean/`, `7,515` unique images)

| Dataset | Source / Author | Classes / Categories |
|---|---|---|
| **Brain Tumor MRI Dataset** (Figshare / Cheng et al., 2015; SARTAJ; Br35H) | Masoud Nickparvar (Kaggle), Cheng (2015), Bhuvaji et al. (2020), Hamada (2020) | Glioma, Meningioma, No Tumor, Pituitary |
| **BRISC 2025** (`brisc2025/classification_task`) | Public Benchmark | Glioma, Meningioma, No Tumor, Pituitary |
| **Epic and CSCR Hospital Dataset** | Clinical Hospital Scans | Glioma, Meningioma, No Tumor, Pituitary |
| **Brain Cancer MRI Dataset** | Public Dataset | Glioma, Healthy (No Tumor), Meningioma, Pituitary Macroadenoma |
| **Brain_Dataset (4-Client Federated Split)** | Public Dataset | Glioma, Meningioma, No Tumor, Pituitary |
| **Brain_Tumor_MRI_Dataset_Final** | Public Dataset | Glioma, Meningioma, No Tumor, Pituitary |

### NeuroLens MRI Guard Datasets (`data/Data_Guard/`, `12,775` unique images)

| Dataset | Role | Classes / Categories |
|---|---|---|
| **Merged Brain MRI (`data/Data_Clean/`)** | Positive Class (`1 = Brain MRI`, `7,276` images) | Glioma, Meningioma, No Tumor, Pituitary |
| **Intel Image Classification Dataset** | Negative Class (`0 = Not Brain MRI`, `5,500` sampled) | Buildings, Forest, Glacier, Mountain, Sea, Street |
| **Generalized Medical Image Modality Dataset** | Negative Class (`0 = Not Brain MRI`, `1,500` sampled) | CT, X-ray, Ultrasound (`MRI` folder excluded) |

The datasets are not included in this repository due to their size.

---

## CNN Architecture

```
Input (224, 224, 3)
  → Conv2D(32) + BatchNorm + ReLU + MaxPool + Dropout(25%)
  → Conv2D(64) + BatchNorm + ReLU + MaxPool + Dropout(25%)
  → Conv2D(128) + BatchNorm + ReLU + MaxPool + Dropout(30%)
  → Conv2D(256) + BatchNorm + ReLU + MaxPool + Dropout(30%)
  → GlobalAveragePooling2D
  → Dense(256) + ReLU + Dropout(50%)
  → Dense(128) + ReLU + Dropout(30%)
  → Dense(4) + Softmax
```

**Why this architecture?**
- Four convolutional blocks provide enough depth to learn meaningful MRI features.
- Batch normalization stabilizes training and improves convergence.
- Global Average Pooling significantly reduces the parameter count compared to Flatten.
- Heavy dropout in the dense layers prevents overfitting on the training set.
- The architecture is intentionally explainable and modest in size.

---

## Model Training Methodology

```bash
python training/train_model.py --dataset_path /path/to/BrainTumorMRI
```

**Key decisions:**
- Optimizer: Adam (lr = 0.0001) — adaptive and generally reliable.
- Loss: Sparse Categorical Cross-Entropy — standard for multi-class classification.
- EarlyStopping (patience=6) on validation loss — prevents overfitting.
- ReduceLROnPlateau (patience=3) — allows finer tuning when progress slows.
- ModelCheckpoint — saves the best model (by validation accuracy).
- Data augmentation: horizontal flip, rotation (±10%), zoom (±10%), contrast (±10%).
- Stratified train/validation split to maintain class balance.

---

## Evaluation Methodology

```bash
python training/evaluate_model.py --dataset_path /path/to/BrainTumorMRI
```

Metrics generated:
- Overall accuracy, weighted precision, recall, and F1-score.
- Per-class precision, recall, and F1-score.
- Confusion matrix (saved as PNG).
- Training and validation curves (saved as PNG by train_model.py).

All metrics are computed on an **independent test set** that was never used during training.

---

## OCR and Report Processing Methodology

**OCR engine:** Tesseract 5.x (via pytesseract)

**Image preprocessing pipeline:**
1. Convert to grayscale.
2. Apply Gaussian blur (3×3 kernel) to reduce noise.
3. Apply Otsu's thresholding for binarization.
4. Pass to Tesseract with PSM 6 (uniform block of text).

**Parsing approach:**
- Each known test has a list of name aliases.
- The parser scans each OCR line for alias matches.
- When a match is found, the surrounding context (up to 3 lines) is searched
  for a numeric value, unit, and reference range.
- If a value cannot be reliably parsed, it is marked as Uncertain.

**Reference range comparison:**
- The range printed on the uploaded report is preferred over our fallback values.
- If no range is printed, the fallback from `config/reference_ranges.json` is used
  and this is clearly indicated to the user.
- Values are never compared across incompatible units.

---

## Technology Stack

| Category | Tool / Library |
|---|---|
| Deep Learning | TensorFlow 2.x, Keras |
| Classical ML | Scikit-learn |
| Image Processing | OpenCV, Pillow |
| OCR | Tesseract 5.x, pytesseract |
| PDF Processing | pdf2image + Poppler |
| Data | NumPy, Pandas |
| Visualisation | Matplotlib, Seaborn |
| Web Interface | Streamlit |
| Testing | pytest |
| Language | Python 3.10+ |

---

## Installation

### Prerequisites

- Python 3.10 or higher
- Tesseract OCR installed and accessible in PATH
- Poppler utilities (required by pdf2image for PDF support)

### Tesseract Installation

**Windows:** Download the installer from https://github.com/UB-Mannheim/tesseract/wiki  
After installation, add the Tesseract directory to your system PATH.

**Linux:**
```bash
sudo apt-get install tesseract-ocr
```

**macOS:**
```bash
brew install tesseract
```

### Poppler Installation (for PDF support)

**Windows:** Download from https://github.com/oschwartz10612/poppler-windows and add `bin/` to PATH.  
**Linux:** `sudo apt-get install poppler-utils`  
**macOS:** `brew install poppler`

### Python Dependencies

```bash
# Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # Linux / macOS

# Install dependencies
pip install -r requirements.txt
```

### Download Dataset

Download the Brain Tumor MRI Dataset from Kaggle:
https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

Extract it so the directory structure is:
```
BrainTumorMRI/
  Training/
    glioma/
    meningioma/
    notumor/
    pituitary/
  Testing/
    glioma/
    meningioma/
    notumor/
    pituitary/
```

### Train the Model

```bash
python training/train_model.py --dataset_path /path/to/BrainTumorMRI
```

### Evaluate the Model

```bash
python training/evaluate_model.py --dataset_path /path/to/BrainTumorMRI
```

---

## Running the Application

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`.

Navigate between pages using the sidebar:
- **Home** — Project introduction and module overview
- **MRI Classifier** — Upload a brain MRI image for classification
- **Report Explainer** — Upload a lab report for OCR and analysis
- **About** — Model information, evaluation metrics, and credits

---

## Running Tests

```bash
pytest tests/ -v
```

The tests do not require a trained model or Tesseract to be installed —
they test the pure Python processing logic using synthetic inputs.

---

## Limitations

1. **OCR accuracy depends on report quality.** Low-resolution, hand-written, or
   heavily formatted reports may produce poor OCR output.

2. **The CNN was trained on one specific dataset.** It may not generalise well
   to MRI scans from different scanners, protocols, or populations.

3. **This is not a medical device.** The model has not been clinically validated
   and must not be used for actual medical decisions.

4. **Reference ranges vary.** The fallback ranges in `reference_ranges.json` are
   approximate adult values. Actual ranges differ by laboratory, age, sex, and
   clinical context.

5. **PDF support requires Poppler.** If Poppler is not installed, PDF uploads will
   not work. Image uploads will still function.

6. **The parser supports a limited set of tests.** Tests not in the alias list
   will not be recognised.

---

## Future Improvements

1. Add transfer learning using a pre-trained base (e.g., EfficientNetB0) to improve MRI classification accuracy.
2. Increase MRI dataset size to finetune the cnn models on a larger data
---

## References

See `REFERENCES.md` for the complete list of dataset sources, libraries,
and academic references used in this project.

## Dataset Retrieval and Project Usage

**Dataset download:**  
The Brain Tumor MRI dataset can be downloaded from Kaggle:

https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

After downloading, extract the archive so that the folder structure matches:

```
BrainTumorMRI/
  Training/
    glioma/
    meningioma/
    notumor/
    pituitary/
  Testing/
    glioma/
    meningioma/
    notumor/
    pituitary/
```

Place the `BrainTumorMRI` directory at the project root or update `config/settings.py` with the correct path.

**Running the project**

```bash
# Setup virtual environment
python -m venv venv
.\venv\Scripts\activate   # Windows
pip install -r requirements.txt

# Download dataset (see above) and ensure the folder structure

# Train (optional)
python training/train_model.py --dataset_path BrainTumorMRI

# Evaluate
python training/evaluate_model.py --dataset_path BrainTumorMRI

# Launch the Streamlit UI
streamlit run app.py
```

The UI includes a theme selector (Light/Dark) in the sidebar. Use the **MRI Classifier** page to upload an image and get predictions, and the **Report Explainer** page for lab report analysis.
