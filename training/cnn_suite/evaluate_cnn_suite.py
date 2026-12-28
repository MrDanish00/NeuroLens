# -*- coding: utf-8 -*-
"""
NeuroLens AI — Multi-Architecture CNN Evaluation & Comparison Suite
===================================================================
Evaluates EfficientNetB0, ResNet50, and DenseNet121 on the Testing split,
saves per-model JSON metrics and confusion matrices, and compiles a combined
comparison CSV (`results/testing/cnn_comparison_summary.csv`).

Usage:
  python training/cnn_suite/evaluate_cnn_suite.py --arch efficientnetb0
  python training/cnn_suite/evaluate_cnn_suite.py --arch all
"""

import argparse
import csv
import json
import logging
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config.settings import (
    DATASET_DIR,
    MRI_CLASSES,
    PROJECT_ROOT,
    RESULTS_TESTING_DIR,
    TRAIN_BATCH_SIZE,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

SUPPORTED_ARCHS = ("mobilenetv2", "efficientnetb0", "resnet50", "densenet121")


def evaluate_architecture(arch: str, dataset_path: str) -> dict:
    """Evaluate a saved `neurolens_mri_<arch>.keras` model on Testing data."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )
    from tensorflow import keras
    from tensorflow.keras import layers
    import tensorflow as tf
    from config.settings import MRI_IMAGE_SIZE

    model_path = os.path.join(PROJECT_ROOT, "models", f"neurolens_mri_{arch}.keras")
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model not found at '{model_path}'. Train it first.")

    test_dir = os.path.join(dataset_path, "Testing")
    if not os.path.isdir(test_dir):
        test_dir = dataset_path

    test_raw = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="int",
        shuffle=False,
        image_size=MRI_IMAGE_SIZE,
        batch_size=TRAIN_BATCH_SIZE,
    )
    rescale = layers.Rescaling(1.0 / 255.0)
    test_ds = test_raw.map(lambda x, y: (rescale(x), y), num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    y_test = np.concatenate([y.numpy() for _, y in test_raw], axis=0)

    model = keras.models.load_model(model_path)
    t0 = time.perf_counter()
    preds = model.predict(test_ds, verbose=1)
    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(y_test))
    y_pred = np.argmax(preds, axis=1)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    report = classification_report(y_test, y_pred, target_names=MRI_CLASSES, output_dict=True, zero_division=0)

    os.makedirs(RESULTS_TESTING_DIR, exist_ok=True)
    metrics_path = os.path.join(RESULTS_TESTING_DIR, f"evaluation_metrics_{arch}.json")
    cm_path = os.path.join(RESULTS_TESTING_DIR, f"confusion_matrix_{arch}.png")

    metrics = {
        "architecture": arch,
        "split": "testing",
        "accuracy": round(acc, 4),
        "precision_weighted": round(prec, 4),
        "recall_weighted": round(rec, 4),
        "f1_weighted": round(f1, 4),
        "num_samples": int(len(y_test)),
        "total_params": int(model.count_params()),
        "ms_per_image": round(elapsed_ms, 2),
        "per_class_report": report,
        "class_names": MRI_CLASSES,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=MRI_CLASSES, yticklabels=MRI_CLASSES, ax=ax)
    ax.set_title(f"NeuroLens AI - Confusion Matrix ({arch})")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=120)
    plt.close()

    logger.info("Saved %s metrics -> %s", arch, metrics_path)
    return metrics


def build_comparison_csv() -> str:
    """Combine available evaluation_metrics_*.json files into cnn_comparison_summary.csv."""
    candidates = [
        ("MobileNetV2 (Suite)", os.path.join(RESULTS_TESTING_DIR, "evaluation_metrics_mobilenetv2.json")),
        ("MobileNetV2 (Frozen)", os.path.join(RESULTS_TESTING_DIR, "evaluation_metrics.json")),
        ("MobileNetV2 (Fine-Tuned)", os.path.join(RESULTS_TESTING_DIR, "evaluation_metrics_finetuned.json")),
        ("EfficientNetB0", os.path.join(RESULTS_TESTING_DIR, "evaluation_metrics_efficientnetb0.json")),
        ("ResNet50", os.path.join(RESULTS_TESTING_DIR, "evaluation_metrics_resnet50.json")),
        ("DenseNet121", os.path.join(RESULTS_TESTING_DIR, "evaluation_metrics_densenet121.json")),
    ]
    out_csv = os.path.join(RESULTS_TESTING_DIR, "cnn_comparison_summary.csv")
    fields = [
        "model",
        "accuracy",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
        "glioma_recall",
        "meningioma_recall",
        "notumor_recall",
        "pituitary_recall",
        "total_params",
        "ms_per_image",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for label, path in candidates:
            if not os.path.isfile(path):
                continue
            with open(path, "r", encoding="utf-8") as jf:
                m = json.load(jf)
            pcr = m.get("per_class_report", {})
            writer.writerow(
                {
                    "model": label,
                    "accuracy": m.get("accuracy"),
                    "precision_weighted": m.get("precision_weighted"),
                    "recall_weighted": m.get("recall_weighted"),
                    "f1_weighted": m.get("f1_weighted"),
                    "glioma_recall": round(pcr.get("Glioma", {}).get("recall", 0.0), 4),
                    "meningioma_recall": round(pcr.get("Meningioma", {}).get("recall", 0.0), 4),
                    "notumor_recall": round(pcr.get("No Tumor", {}).get("recall", 0.0), 4),
                    "pituitary_recall": round(pcr.get("Pituitary", {}).get("recall", 0.0), 4),
                    "total_params": m.get("total_params", ""),
                    "ms_per_image": m.get("ms_per_image", ""),
                }
            )
    logger.info("Comparison CSV saved to: %s", out_csv)
    return out_csv


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroLens AI — Multi-CNN Evaluation Suite")
    parser.add_argument("--arch", choices=[*SUPPORTED_ARCHS, "all"], required=True)
    parser.add_argument("--dataset_path", default=DATASET_DIR)
    args = parser.parse_args()

    targets = SUPPORTED_ARCHS if args.arch == "all" else (args.arch,)
    for target_arch in targets:
        evaluate_architecture(target_arch, args.dataset_path)
    build_comparison_csv()
