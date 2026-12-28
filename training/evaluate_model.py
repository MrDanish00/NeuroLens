# -*- coding: utf-8 -*-
"""
NeuroLens AI — Model Evaluation Script
========================================
Loads the trained model and an independent test set, then computes and
saves a full set of evaluation metrics.

Usage:
  python training/evaluate_model.py --dataset_path /path/to/dataset

Outputs (saved to results/):
  evaluation_metrics.json  — accuracy, precision, recall, F1, per-class report
  confusion_matrix.png     — visual confusion matrix
"""

import argparse
import json
import logging
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import (
    DATASET_DIR,
    MRI_CLASSES,
    MODEL_PATH,
    RESULTS_DIR,
    RESULTS_TESTING_DIR,
    RESULTS_TRAINING_DIR,
    TRAIN_BATCH_SIZE,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def evaluate_model(dataset_path: str, split: str = "testing", model_path: str = MODEL_PATH):
    """
    Load the trained model and evaluate it on either the Testing or Training
    split, saving metrics and confusion matrix to results/<split>/.
    """
    from tensorflow import keras
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    from training.data_preparation import load_images_from_directory, prepare_splits

    # --- Load evaluation data ---
    split_dir_name = "Training" if split == "training" else "Testing"
    split_dir = os.path.join(dataset_path, split_dir_name)
    if os.path.isdir(split_dir):
        logger.info("Loading %s data directly from: %s", split, split_dir)
        X_eval, y_eval, _, _ = load_images_from_directory(split_dir)
    else:
        logger.info("Loading test split from: %s", dataset_path)
        splits = prepare_splits(dataset_path)
        X_eval, y_eval = splits["X_test"], splits["y_test"]
    logger.info("Evaluation samples (%s): %d", split, len(X_eval))

    # --- Load model ---
    if not os.path.isfile(model_path):
        logger.error("Model not found at '%s'.  Run train_model.py first.", model_path)
        sys.exit(1)

    logger.info("Loading model from: %s", model_path)
    model = keras.models.load_model(model_path)

    # --- Predict ---
    logger.info("Running predictions on %s set...", split)
    predictions = model.predict(X_eval, batch_size=TRAIN_BATCH_SIZE, verbose=1)
    y_pred = np.argmax(predictions, axis=1)

    # --- Compute metrics ---
    accuracy = accuracy_score(y_eval, y_pred)
    precision = precision_score(y_eval, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_eval, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_eval, y_pred, average="weighted", zero_division=0)

    report = classification_report(
        y_eval, y_pred, target_names=MRI_CLASSES, output_dict=True, zero_division=0
    )

    logger.info("Test Accuracy : %.4f", accuracy)
    logger.info("Precision     : %.4f", precision)
    logger.info("Recall        : %.4f", recall)
    logger.info("F1-Score      : %.4f", f1)

    # --- Save metrics JSON ---
    out_dir = RESULTS_TRAINING_DIR if split == "training" else RESULTS_TESTING_DIR
    os.makedirs(out_dir, exist_ok=True)
    is_custom_model = os.path.abspath(model_path) != os.path.abspath(MODEL_PATH)
    suffix = "_finetuned" if is_custom_model else ""
    metrics_path = os.path.join(out_dir, f"evaluation_metrics{suffix}.json")
    cm_path = os.path.join(out_dir, f"confusion_matrix{suffix}.png")

    metrics = {
        "split": split,
        "accuracy": round(accuracy, 4),
        "precision_weighted": round(precision, 4),
        "recall_weighted": round(recall, 4),
        "f1_weighted": round(f1, 4),
        "num_samples": int(len(X_eval)),
        "per_class_report": report,
        "class_names": MRI_CLASSES,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Metrics saved to: %s", metrics_path)

    # --- Save confusion matrix ---
    cm = confusion_matrix(y_eval, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=MRI_CLASSES,
        yticklabels=MRI_CLASSES,
        ax=ax,
    )
    ax.set_title(f"NeuroLens AI — Confusion Matrix ({split.title()} Set)", fontsize=13)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=120)
    plt.close()
    logger.info("Confusion matrix saved to: %s", cm_path)

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroLens AI — Model Evaluation")
    parser.add_argument("--dataset_path", default=DATASET_DIR)
    parser.add_argument(
        "--split",
        choices=["testing", "training"],
        default="testing",
        help="Which dataset split to evaluate (default: testing).",
    )
    parser.add_argument(
        "--model_path",
        default=MODEL_PATH,
        help="Path to the Keras model file to evaluate (default: config MODEL_PATH).",
    )
    args = parser.parse_args()
    evaluate_model(args.dataset_path, split=args.split, model_path=args.model_path)
