
import argparse
import json
import logging
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config.settings import MRI_IMAGE_SIZE, PROJECT_ROOT, TRAIN_BATCH_SIZE

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

GUARD_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "Data_Guard")
GUARD_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "mri_guard_mobilenetv2.keras")
GUARD_CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "mri_guard_config.json")
GUARD_RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "mri_guard")


def _predict_split(split_name: str, data_dir: str) -> tuple[np.ndarray, np.ndarray]:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    if not os.path.isfile(GUARD_MODEL_PATH):
        raise FileNotFoundError(f"MRI Guard model not found at '{GUARD_MODEL_PATH}'. Train it first.")

    split_dir = os.path.join(data_dir, split_name)
    raw_ds = tf.keras.utils.image_dataset_from_directory(
        split_dir,
        labels="inferred",
        label_mode="int",
        class_names=["not_brain_mri", "brain_mri"],
        shuffle=False,
        image_size=MRI_IMAGE_SIZE,
        batch_size=TRAIN_BATCH_SIZE,
    )
    rescale = layers.Rescaling(1.0 / 255.0)
    ds = raw_ds.map(lambda x, y: (rescale(x), y), num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    y_true = np.concatenate([y.numpy() for _, y in raw_ds], axis=0)

    model = keras.models.load_model(GUARD_MODEL_PATH)
    probs = model.predict(ds, verbose=1).reshape(-1)
    return y_true, probs


def _compute_far_frr(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
                                           
    neg_mask = y_true == 0
    pos_mask = y_true == 1
    far = float(np.mean(y_pred[neg_mask] == 1)) if np.any(neg_mask) else 0.0
                                                   
    frr = float(np.mean(y_pred[pos_mask] == 0)) if np.any(pos_mask) else 0.0
    return far, frr


def run_validation_calibration(data_dir: str = GUARD_DATA_DIR):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import f1_score

    y_val, probs = _predict_split("Validation", data_dir)
    thresholds = np.round(np.linspace(0.30, 0.90, 61), 2)
    fars, frrs, f1s = [], [], []

    best_t = 0.50
    best_score = -1.0
    for t in thresholds:
        yp = (probs >= t).astype(int)
        far, frr = _compute_far_frr(y_val, yp)
        f1 = float(f1_score(y_val, yp, zero_division=0))
        fars.append(far)
        frrs.append(frr)
        f1s.append(f1)
                                                  
        score = f1 - 0.5 * far
        if score > best_score:
            best_score = score
            best_t = float(t)

    os.makedirs(GUARD_RESULTS_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(thresholds, [f * 100 for f in fars], label="False Acceptance Rate (FAR %)", color="#EF4444")
    ax.plot(thresholds, [f * 100 for f in frrs], label="False Rejection Rate (FRR %)", color="#3B82F6")
    ax.axvline(best_t, color="#10B981", linestyle="--", label=f"Selected Threshold = {best_t:.2f}")
    ax.set_title("MRI Guard - Validation Threshold Sweep", fontweight="bold")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Error Rate (%)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(GUARD_RESULTS_DIR, "threshold_sweep_guard.png"), dpi=120)
    plt.close()

    cfg = {
        "accept_threshold": best_t,
        "uncertain_low": round(max(0.20, best_t - 0.15), 2),
        "model_path": "models/mri_guard_mobilenetv2.keras",
    }
    with open(GUARD_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    logger.info("Calibrated threshold: %.2f | Saved config -> %s", best_t, GUARD_CONFIG_PATH)


def run_test_evaluation(data_dir: str = GUARD_DATA_DIR):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

    threshold = 0.50
    if os.path.isfile(GUARD_CONFIG_PATH):
        with open(GUARD_CONFIG_PATH, "r", encoding="utf-8") as f:
            threshold = float(json.load(f).get("accept_threshold", 0.50))

    y_test, probs = _predict_split("Testing", data_dir)
    y_pred = (probs >= threshold).astype(int)

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    far, frr = _compute_far_frr(y_test, y_pred)

    os.makedirs(GUARD_RESULTS_DIR, exist_ok=True)
    metrics = {
        "threshold": threshold,
        "num_samples": int(len(y_test)),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "false_acceptance_rate": round(far, 4),
        "false_rejection_rate": round(frr, 4),
    }
    metrics_path = os.path.join(GUARD_RESULTS_DIR, "evaluation_metrics_guard.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Not Brain MRI", "Brain MRI"],
        yticklabels=["Not Brain MRI", "Brain MRI"],
        ax=ax,
    )
    ax.set_title(f"NeuroLens MRI Guard - Test Confusion Matrix (t={threshold:.2f})")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(GUARD_RESULTS_DIR, "confusion_matrix_guard.png"), dpi=120)
    plt.close()

    logger.info("Test Accuracy: %.4f | F1: %.4f | FAR: %.4f | FRR: %.4f", acc, f1, far, frr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate NeuroLens MRI Guard")
    parser.add_argument("--mode", choices=["validate", "test"], required=True)
    parser.add_argument("--data_dir", default=GUARD_DATA_DIR)
    args = parser.parse_args()

    if args.mode == "validate":
        run_validation_calibration(args.data_dir)
    else:
        run_test_evaluation(args.data_dir)
