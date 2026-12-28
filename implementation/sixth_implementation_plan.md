# Sixth Implementation Plan — Multi-Architecture CNN Comparison Pipeline

**Goal:** Build a clean, modular training and evaluation pipeline for **three additional pretrained CNN architectures**—`EfficientNetB0`, `ResNet50`, and `DenseNet121`—to benchmark against the existing `MobileNetV2` model using the exact same dataset splits, seed (`42`), and evaluation metrics.

> **Constraint:** `MobileNetV2` (`models/neurolens_mri_model.keras`, `models/neurolens_mri_model_finetuned.keras`, and `training/train_model.py` default behavior) will **not** be modified or overwritten.

---

## Step 1: Dedicated Multi-Model Training Script (`training/train_cnn_suite.py`)
Create a separate script `training/train_cnn_suite.py` that supports `--arch` (`efficientnetb0`, `resnet50`, `densenet121`, or `all`), `--dataset_path` (default `Data/`), and `--finetune` (optional):

1. **Shared Data & Splits:**
   - Reuse `training.data_preparation.prepare_splits(dataset_path)` with `RANDOM_SEED = 42` so all 4 architectures train and validate on the **exact same splits**.
   - Reuse the same `tf.data.Dataset` pipeline and augmentation (`RandomFlip`, `RandomRotation(0.05)`, `RandomZoom(0.05)`, `RandomContrast(0.05)`).

2. **Architecture-Specific Input Preprocessing:**
   Because `data_preparation.py` outputs `[0, 1]` `float32` images, each backbone will include its own built-in Keras preprocessing layer inside the model graph:
   - **`EfficientNetB0`:** `Rescaling(255.0)` (EfficientNet expects `[0, 255]` and applies its own internal normalization).
   - **`ResNet50`:** `Rescaling(255.0)` followed by `keras.applications.resnet50.preprocess_input` (Caffe-style BGR zero-centering).
   - **`DenseNet121`:** `Rescaling(255.0)` followed by `keras.applications.densenet.preprocess_input` (ImageNet channel-wise normalization).

3. **Uniform Classification Head:**
   All 3 models will share the same classification head as `MobileNetV2` for a fair comparison:
   - Frozen ImageNet backbone (`include_top=False`, `weights="imagenet"`, `trainable=False`)
   - `GlobalAveragePooling2D()`
   - `Dropout(0.30)`
   - `Dense(128, activation="relu", kernel_regularizer=l2(1e-4))`
   - `Dropout(0.30)`
   - `Dense(4, activation="softmax")`
   - Compiled with `Adam(learning_rate=1e-4)`, `sparse_categorical_crossentropy`, and `accuracy`.

4. **Isolated Model & Curve Outputs:**
   - Models saved to:
     - `models/neurolens_mri_efficientnetb0.keras`
     - `models/neurolens_mri_resnet50.keras`
     - `models/neurolens_mri_densenet121.keras`
   - Training curves saved to:
     - `results/training/training_curves_efficientnetb0.png`
     - `results/training/training_curves_resnet50.png`
     - `results/training/training_curves_densenet121.png`

---

## Step 2: Dedicated Multi-Model Evaluation & Comparison (`training/evaluate_cnn_suite.py`)
Create `training/evaluate_cnn_suite.py` to evaluate each saved model on the same `Testing` set and save:
- Per-model metrics JSON: `results/testing/evaluation_metrics_<arch>.json` (accuracy, weighted & macro precision/recall/F1, per-class report, parameter count, and inference time per image).
- Per-model confusion matrix: `results/testing/confusion_matrix_<arch>.png`.
- Combined comparison table: `results/testing/cnn_comparison_summary.csv` comparing `MobileNetV2` (frozen & fine-tuned), `EfficientNetB0`, `ResNet50`, and `DenseNet121` side by side.

---

## Step 3: Verification (No Training/Testing Run Yet)
- Run `py_compile` on `training/train_cnn_suite.py` and `training/evaluate_cnn_suite.py`.
- Verify that `build_model(arch)` instantiates all 3 architectures cleanly without errors.
- Do **not** run training or testing until you explicitly command it.

<!-- NeuroLens AI -->
