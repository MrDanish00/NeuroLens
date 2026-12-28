# -*- coding: utf-8 -*-
"""
NeuroLens AI — Application Settings
=====================================
Central configuration for the entire project.
Keeping settings here (rather than scattered through code) means
we only have to change one file when paths or parameters change.
"""

import os

# ---------------------------------------------------------------------------
# Project root — every other path is derived from this so the project
# runs correctly regardless of where on disk it is placed.
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(PROJECT_ROOT, "Data_Clean")

# ---------------------------------------------------------------------------
# Module A — Brain MRI Classification
# ---------------------------------------------------------------------------

# Input image dimensions expected by the CNN.
# 128x128 balances spatial detail and CPU training efficiency.
MRI_IMAGE_SIZE = (224, 224)

# Colour channels: 3 means RGB.  The dataset images are colour scans.
MRI_CHANNELS = 3

# The four classes the model was trained to predict.
MRI_CLASSES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]

# Path to the saved Keras model file produced by training/train_model.py.
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "neurolens_mri_model_finetuned.keras")

# ---------------------------------------------------------------------------
# Module B — Medical Report OCR
# ---------------------------------------------------------------------------

# Supported upload file types for each module.
MRI_ALLOWED_EXTENSIONS = ["jpg", "jpeg", "png", "bmp", "tiff"]
REPORT_ALLOWED_EXTENSIONS = ["jpg", "jpeg", "png", "pdf"]

# Tesseract page segmentation mode.
# Mode 6 treats the page as a single uniform block of text — works well
# for structured lab reports.
TESSERACT_PSM = 6

# ---------------------------------------------------------------------------
# Training hyper-parameters (read by training/train_model.py)
# ---------------------------------------------------------------------------

TRAIN_BATCH_SIZE = 32
TRAIN_EPOCHS = 15          # Early stopping will stop if val_loss plateaus
TRAIN_LEARNING_RATE = 1e-4
TRAIN_VALIDATION_SPLIT = 0.15   # Fraction of training data used for validation
TRAIN_TEST_SPLIT = 0.15         # Fraction of *total* data held out for testing
RANDOM_SEED = 42                # Keeps results reproducible

# ---------------------------------------------------------------------------
# Results output paths
# ---------------------------------------------------------------------------

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
RESULTS_TRAINING_DIR = os.path.join(RESULTS_DIR, "training")
RESULTS_TESTING_DIR = os.path.join(RESULTS_DIR, "testing")
CONFUSION_MATRIX_PATH = os.path.join(RESULTS_TESTING_DIR, "confusion_matrix.png")
TRAINING_CURVES_PATH = os.path.join(RESULTS_TRAINING_DIR, "training_curves.png")
METRICS_PATH = os.path.join(RESULTS_TESTING_DIR, "evaluation_metrics.json")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

LOG_LEVEL = "INFO"
