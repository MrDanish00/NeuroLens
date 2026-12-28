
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
    MRI_IMAGE_SIZE,
    PROJECT_ROOT,
    RESULTS_TESTING_DIR,
    TRAIN_BATCH_SIZE,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

ENSEMBLE_MODELS = [
    ("resnet50", 0.8749),
    ("densenet121", 0.8337),
    ("mobilenetv2", 0.8230),
    ("efficientnetb0", 0.8097),
]


def _save_eval_outputs(name: str, suffix: str, y_true: np.ndarray, probs: np.ndarray, ms_per_img: float) -> dict:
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

    y_pred = np.argmax(probs, axis=1)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    report = classification_report(y_true, y_pred, target_names=MRI_CLASSES, output_dict=True, zero_division=0)

    os.makedirs(RESULTS_TESTING_DIR, exist_ok=True)
    metrics_path = os.path.join(RESULTS_TESTING_DIR, f"evaluation_metrics_{suffix}.json")
    cm_path = os.path.join(RESULTS_TESTING_DIR, f"confusion_matrix_{suffix}.png")

    metrics = {
        "architecture": name,
        "split": "testing",
        "accuracy": round(acc, 4),
        "precision_weighted": round(prec, 4),
        "recall_weighted": round(rec, 4),
        "f1_weighted": round(f1, 4),
        "num_samples": int(len(y_true)),
        "ms_per_image": round(ms_per_img, 2),
        "per_class_report": report,
        "class_names": MRI_CLASSES,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=MRI_CLASSES, yticklabels=MRI_CLASSES, ax=ax)
    ax.set_title(f"NeuroLens AI - {name} Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=120)
    plt.close()

    logger.info("%s -> Accuracy: %.4f | Weighted F1: %.4f", name, acc, f1)
    return metrics


def evaluate_soft_voting(dataset_path: str):
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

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

    all_preds = []
    raw_weights = []
    total_t0 = time.perf_counter()

    for arch, acc_weight in ENSEMBLE_MODELS:
        model_path = os.path.join(PROJECT_ROOT, "models", f"neurolens_mri_{arch}.keras")
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Missing model: {model_path}")
        logger.info("Predicting with %s...", arch)
        model = keras.models.load_model(model_path)
        all_preds.append(model.predict(test_ds, verbose=0))
        raw_weights.append(acc_weight)

    total_ms = ((time.perf_counter() - total_t0) * 1000.0) / max(1, len(y_test))

                                 
    equal_probs = np.mean(all_preds, axis=0)
    m_equal = _save_eval_outputs("Soft Voting (Equal)", "ensemble_equal", y_test, equal_probs, total_ms)

                                      
    norm_w = np.array(raw_weights, dtype=np.float32)
    norm_w /= norm_w.sum()
    weighted_probs = np.tensordot(norm_w, np.stack(all_preds, axis=0), axes=(0, 0))
    m_weighted = _save_eval_outputs("Soft Voting (Weighted)", "ensemble_weighted", y_test, weighted_probs, total_ms)

                                                                 
    csv_path = os.path.join(RESULTS_TESTING_DIR, "cnn_comparison_summary.csv")
    existing_rows = []
    fields = [
        "model", "accuracy", "precision_weighted", "recall_weighted", "f1_weighted",
        "glioma_recall", "meningioma_recall", "notumor_recall", "pituitary_recall",
        "total_params", "ms_per_image",
    ]
    if os.path.isfile(csv_path):
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            existing_rows = [
                r for r in reader
                if r.get("model") not in ("Soft Voting (Equal)", "Soft Voting (Weighted)")
            ]

    for label, m in [("Soft Voting (Equal)", m_equal), ("Soft Voting (Weighted)", m_weighted)]:
        pcr = m["per_class_report"]
        existing_rows.append({
            "model": label,
            "accuracy": m["accuracy"],
            "precision_weighted": m["precision_weighted"],
            "recall_weighted": m["recall_weighted"],
            "f1_weighted": m["f1_weighted"],
            "glioma_recall": round(pcr["Glioma"]["recall"], 4),
            "meningioma_recall": round(pcr["Meningioma"]["recall"], 4),
            "notumor_recall": round(pcr["No Tumor"]["recall"], 4),
            "pituitary_recall": round(pcr["Pituitary"]["recall"], 4),
            "total_params": "37656243 (4 models)",
            "ms_per_image": m["ms_per_image"],
        })

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(existing_rows)

    logger.info("Updated comparison CSV: %s", csv_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroLens AI - Soft-Voting Ensemble Evaluation")
    parser.add_argument("--dataset_path", default=DATASET_DIR)
    args = parser.parse_args()
    evaluate_soft_voting(args.dataset_path)
