# Second Implementation Plan — Summary of Work, Fixes & Evaluation Results

This document explains everything done so far in simple terms: what problems we ran into, what changes we made to fix them, and the final training and testing results.

---

## 1. Environment & Project Setup
- **Problem**: Running `python` in the terminal pointed to another tool's virtual environment (`hermes-agent`) that had no `pip`, while `pip` pointed to a different Python version (3.13).
- **Fix**:
  - Created a dedicated virtual environment (`.venv`) in the project root using Python 3.13 (`py -m venv .venv`).
  - Installed all libraries from `requirements.txt` (TensorFlow, Keras, Streamlit, OpenCV, scikit-learn, etc.) into `.venv`.
  - Updated `.gitignore` to ignore `Data/` (large dataset files) while keeping `implementation/` tracked in Git.

---

## 2. Dataset Path Configuration (`Data/` Folder)
- **Problem**: Running `training/data_preparation.py`, `training/train_model.py`, or `training/evaluate_model.py` without `--dataset_path` failed because `--dataset_path` was required on the command line.
- **Fix**:
  - Added `DATASET_DIR = os.path.join(PROJECT_ROOT, "Data")` in `config/settings.py`.
  - Updated `data_preparation.py`, `train_model.py`, and `evaluate_model.py` so `--dataset_path` defaults to `Data/` automatically.
  - Verified that `Data/Training` (5,410 unique images after removing 190 duplicates) and `Data/Testing` (1,468 unique images after removing 132 leaked duplicates) load cleanly.

---

## 3. Solving Overfitting, Underfitting & Model Collapse
- **Problem 1 (Initial Overfitting)**: The original model gave overly confident (>90–95%) answers on almost any uploaded MRI.
- **Problem 2 (Underfitting & 25% Collapse)**:
  - After increasing image size to `224×224`, lowering learning rate to `0.0001`, and reducing data augmentation (`RandomRotation`, `RandomZoom`, `RandomContrast` from `0.10` to `0.05`), the from-scratch 4-block CNN got stuck at **25% validation accuracy** (random guessing) and predicted **Pituitary** for every image.
  - Why: A 4-block CNN trained from scratch with `BatchNormalization`, heavy `Dropout`, and a small learning rate (`1e-4`) for 15 epochs could not converge on 224×224 MRI scans.
- **Fix**:
  - Replaced the from-scratch CNN in `training/train_model.py` (`build_cnn_model()`) with **MobileNetV2 transfer learning** (`weights="imagenet"`, frozen base + `GlobalAveragePooling2D` + `Dropout(0.30)` + `Dense(128, relu, l2=1e-4)` + `Dropout(0.30)` + `Dense(4, softmax)`).
  - Added `layers.Rescaling(scale=2.0, offset=-1.0)` inside the model so existing `[0, 1]` preprocessing works without changes.

---

## 4. Web Interface (Streamlit) Fixes (`pages/1_MRI_Classifier.py` & `modules/mri_classifier.py`)
- **Problem 1 (Stale Cached Model)**: After retraining `models/neurolens_mri_model.keras`, the web app kept showing old predictions because `_load_model()` used `@lru_cache(maxsize=1)` with no arguments.
  - **Fix**: Updated `_load_model()` in `modules/mri_classifier.py` to cache by file modification time (`os.path.getmtime(MODEL_PATH)`), so any newly trained model is loaded automatically without restarting Streamlit.
- **Problem 2 (Single Image Upload Only)**: Users could only upload and view one MRI at a time.
  - **Fix**: Enabled `accept_multiple_files=True` in `pages/1_MRI_Classifier.py`, stored per-scan results in `st.session_state.mri_scans`, and added clickable scan buttons so users can upload multiple scans, switch between them, and remove any scan using the `×` button.
- **Problem 3 (Non-MRI / Low-Confidence Images)**: Uploading non-MRI or ambiguous images still showed a tumor prediction.
  - **Fix**: Added a confidence check in `pages/1_MRI_Classifier.py`: if the top class confidence is **below 50%**, the app hides the classification result and probability bars and displays:
    > `⚠️ This image doesn't appear to be a brain MRI scan. Please upload a valid MRI image.`

---

## 5. Organizing `results/` & Fixing `evaluate_model.py`
- **Problem 1**: Training and testing outputs were mixed in `results/`.
  - **Fix**: Split `results/` into `results/training/` (`training_curves.png`, `evaluation_metrics.json`, `confusion_matrix.png`) and `results/testing/` (`evaluation_metrics.json`, `confusion_matrix.png`), and updated `config/settings.py`, `train_model.py`, and `evaluate_model.py`.
- **Problem 2**: Running `evaluate_model.py` loaded all 5,410 `Data/Training` images first before evaluating `Data/Testing`.
  - **Fix**: Updated `evaluate_model.py` to load `Data/Testing` (or `Data/Training` with `--split training`) directly, and added `--split training | testing` so both splits can be evaluated independently.

---

## 6. Final Evaluation Metrics (Training vs. Testing)

### Training Set (`results/training/evaluation_metrics.json` — 5,410 images)
- **Overall Accuracy**: **85.79%**
- **Weighted Precision**: **86.55%** | **Weighted Recall**: **85.79%** | **Weighted F1**: **85.62%**
- **Per-Class Performance**:
  - **Glioma** (1,400 images): Precision `93.37%` | Recall `82.50%` | F1 `87.60%`
  - **Meningioma** (1,386 images): Precision `80.86%` | Recall `69.48%` | F1 `74.74%`
  - **No Tumor** (1,266 images): Precision `95.79%` | Recall `93.36%` | F1 `94.56%`
  - **Pituitary** (1,358 images): Precision `76.72%` | Recall `98.75%` | F1 `86.35%`

### Testing Set (`results/testing/evaluation_metrics.json` — 1,579 unseen images)
- **Overall Accuracy**: **79.61%**
- **Weighted Precision**: **80.41%** | **Weighted Recall**: **79.61%** | **Weighted F1**: **78.66%**
- **Per-Class Performance**:
  - **Glioma** (383 images): Precision `91.80%` | Recall `61.36%` | F1 `73.55%`
  - **Meningioma** (396 images): Precision `69.71%` | Recall `59.85%` | F1 `64.40%`
  - **No Tumor** (400 images): Precision `85.49%` | Recall `97.25%` | F1 `90.99%`
  - **Pituitary** (400 images): Precision `75.00%` | Recall `99.00%` | F1 `85.34%`

### Key Takeaway
- The gap between training accuracy (**85.79%**) and unseen testing accuracy (**79.61%**) is **~6.2%**, which shows the model is generalizing well without severe overfitting.
- **No Tumor** (90.99% test F1) and **Pituitary** (85.34% test F1) are strong; **Meningioma** (64.40% test F1) is the main area for future improvement (e.g., fine-tuning the top layers of `MobileNetV2`).

<!-- NeuroLens AI -->
