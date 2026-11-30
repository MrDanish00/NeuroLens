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
    MRI_CLASSES,
    MODEL_PATH,
    RESULTS_DIR,
    CONFUSION_MATRIX_PATH,
    METRICS_PATH,
    TRAIN_BATCH_SIZE,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def evaluate_model(dataset_path: str):
    """
    Load the trained model and test set, compute all evaluation metrics,
    and save them to the results directory.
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

    from training.data_preparation import prepare_splits

    # --- Load test data ---
    logger.info("Loading test data from: %s", dataset_path)
    splits = prepare_splits(dataset_path)
    X_test, y_test = splits["X_test"], splits["y_test"]
    logger.info("Test samples: %d", len(X_test))

    # --- Load model ---
    if not os.path.isfile(MODEL_PATH):
        logger.error("Model not found at '%s'.  Run train_model.py first.", MODEL_PATH)
        sys.exit(1)

    logger.info("Loading model from: %s", MODEL_PATH)
    model = keras.models.load_model(MODEL_PATH)

    # --- Predict ---
    logger.info("Running predictions on test set...")
    predictions = model.predict(X_test, batch_size=TRAIN_BATCH_SIZE, verbose=1)
    y_pred = np.argmax(predictions, axis=1)

    # --- Compute metrics ---
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    report = classification_report(
        y_test, y_pred, target_names=MRI_CLASSES, output_dict=True, zero_division=0
    )

    logger.info("Test Accuracy : %.4f", accuracy)
    logger.info("Precision     : %.4f", precision)
    logger.info("Recall        : %.4f", recall)
    logger.info("F1-Score      : %.4f", f1)

    # --- Save metrics JSON ---
    os.makedirs(RESULTS_DIR, exist_ok=True)
    metrics = {
        "accuracy": round(accuracy, 4),
        "precision_weighted": round(precision, 4),
        "recall_weighted": round(recall, 4),
        "f1_weighted": round(f1, 4),
        "num_test_samples": int(len(X_test)),
        "per_class_report": report,
        "class_names": MRI_CLASSES,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Metrics saved to: %s", METRICS_PATH)

    # --- Save confusion matrix ---
    cm = confusion_matrix(y_test, y_pred)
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
    ax.set_title("NeuroLens AI — Confusion Matrix (Test Set)", fontsize=13)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=120)
    plt.close()
    logger.info("Confusion matrix saved to: %s", CONFUSION_MATRIX_PATH)

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroLens AI — Model Evaluation")
    parser.add_argument("--dataset_path", required=True)
    args = parser.parse_args()
    evaluate_model(args.dataset_path)
