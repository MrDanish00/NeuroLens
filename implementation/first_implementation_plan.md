# First Implementation Plan — Solving Overfitting, Calibration, and Originality

## 1. Problem Statement
- The current brain MRI classification model (`NeuroLens_MRI_CNN` in `training/train_model.py`) exhibits **overfitting** and **overconfident predictions** (returning >90–95% confidence on uploaded MRI images, including yes/no tumor vs. no-tumor cases).
- All code, documentation, and implementation details must have **zero plagiarism**—every module, docstring, and pipeline step must be original and cleanly authored for this project.

---

## 2. Root-Cause Diagnosis (Based on Current Codebase)
1. **High Model Capacity Trained From Scratch**
   - `build_cnn_model()` in `training/train_model.py` stacks 4 convolutional blocks (32 → 64 → 128 → 256 filters) plus two dense layers (256 → 128) trained from scratch. On typical Kaggle brain MRI datasets (a few thousand images), this capacity easily memorizes dataset-specific artifacts (scanner contrast, background borders, watermark/label noise) rather than generalizable tumor features.
2. **Overconfident Softmax Outputs (No Calibration / Regularization)**
   - Standard `sparse_categorical_crossentropy` without label smoothing pushes logits toward $\pm\infty$, producing >90–95% softmax probabilities even on ambiguous or out-of-distribution inputs.
   - No L2 weight decay (`kernel_regularizer`) on Conv2D/Dense layers.
   - No post-hoc probability calibration (e.g., Temperature Scaling on the validation set).
3. **Near-Duplicate / Patient-Level Data Leakage**
   - `load_images_from_directory()` in `training/data_preparation.py` deduplicates using `hashlib.md5(img_resized.tobytes())`, which only catches exact pixel-identical files. Near-identical slices (e.g., adjacent MRI slices, slight JPEG recompression, or augmented copies present in both `Training/` and `Testing/`) can still leak across splits, inflating validation/test accuracy.
4. **Evaluation Gaps**
   - `training/evaluate_model.py` reports accuracy, weighted precision/recall/F1, and a confusion matrix, but does not measure:
     - Train vs. Validation vs. Test generalization gap.
     - Confidence calibration (e.g., Expected Calibration Error / reliability diagram, mean confidence on correct vs. incorrect predictions).

---

## 3. Implementation Plan

### Phase 1: Data Integrity & Leakage Prevention (`training/data_preparation.py`)
1. **Perceptual / Near-Duplicate Deduplication**:
   - Add perceptual hashing (e.g., average hash / difference hash on grayscale thumbnails) alongside exact MD5 hashing to detect and remove near-duplicate images across `Training/`, `Validation/`, and `Testing/` splits.
2. **Class Distribution & Balance Audit**:
   - Log per-class counts in train/val/test splits.
   - Compute and pass `class_weight` to `model.fit()` if class imbalance exists.
3. **Consistent Preprocessing**:
   - Ensure identical normalization and optional center-cropping/brain-region standardization between training (`data_preparation.py`) and inference (`modules/`).

### Phase 2: Architecture & Regularization (`training/train_model.py`)
1. **Reduce Overfitting Capacity & Add Weight Regularization**:
   - Either:
     - **Option A (Recommended)**: Use a lightweight pretrained backbone (e.g., `MobileNetV2` or `EfficientNetB0` with frozen base + fine-tuned top blocks, or a compact custom 3-block CNN with `kernel_regularizer=keras.regularizers.l2(1e-4)`).
     - **Option B**: Slim down the custom CNN (e.g., 32 → 64 → 128 filters, single Dense(64) head) with L2 regularization and spatial dropout.
2. **Label Smoothing**:
   - Replace hard one-hot/sparse targets with **label smoothing** (e.g., `label_smoothing=0.1` using `CategoricalCrossentropy(label_smoothing=0.1)`) so the model is penalized for extreme >95% overconfidence.
3. **Stronger, Realistic Data Augmentation**:
   - Keep augmentation strictly on the training set: random horizontal flip, small rotation ($\pm 8\%$), zoom ($\pm 10\%$), and slight contrast/brightness jitter (`RandomContrast`, `RandomBrightness`) to prevent memorizing scanner-specific intensity profiles.
4. **Training Controls**:
   - Use `EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)` and `ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)`.

### Phase 3: Confidence Calibration & Inference Safety (`training/evaluate_model.py` & `modules/`)
1. **Temperature Scaling**:
   - Fit a single scalar temperature $T > 0$ on the validation set logits to minimize Negative Log-Likelihood (NLL), then apply $\text{softmax}(\text{logits} / T)$ at inference time so predicted probabilities reflect true empirical accuracy.
2. **Expanded Evaluation Metrics**:
   - Log train vs. val vs. test accuracy and loss side-by-side to verify the generalization gap is small.
   - Compute **Expected Calibration Error (ECE)** and mean confidence for correct vs. incorrect predictions.
   - Save updated `results/evaluation_metrics.json`, `results/confusion_matrix.png`, and `results/training_curves.png`.
3. **Uncertainty / Low-Confidence Handling in App**:
   - Surface a clear "Uncertain / Needs Clinical Review" state when calibrated top-class confidence is below a threshold or entropy is high, rather than presenting overconfident binary-style outputs.

### Phase 4: Zero-Plagiarism Verification
1. Ensure all newly written or refactored code, comments, docstrings, and documentation are 100% original.
2. Attribute any standard external datasets (e.g., Kaggle Brain Tumor MRI Dataset) and standard libraries properly in `REFERENCES.md`.
3. Keep `implementation/` and `Data/` excluded from git via `.gitignore`.

---

## 4. Success Criteria
- **Generalization**: Validation and test accuracy are realistic and closely aligned with training accuracy (no large train–val gap).
- **Calibrated Confidence**: Model no longer outputs blanket 90–95%+ confidence on every uploaded image; ECE is reduced and incorrect/ambiguous predictions show appropriately lower confidence.
- **Reproducibility**: Full training and evaluation pipeline runs cleanly via `.venv` with documented metrics in `results/`.
- **Originality**: Zero plagiarized code or text.

<!-- NeuroLens AI -->
