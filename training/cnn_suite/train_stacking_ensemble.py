
import argparse
import csv
import json
import logging
import os
import sys
import time

import joblib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config.settings import (
    DATASET_DIR,
    MRI_CLASSES,
    MRI_IMAGE_SIZE,
    PROJECT_ROOT,
    RANDOM_SEED,
    RESULTS_TESTING_DIR,
    TRAIN_BATCH_SIZE,
    TRAIN_VALIDATION_SPLIT,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

STACKING_ARCHS = ("resnet50", "densenet121", "mobilenetv2", "efficientnetb0")
META_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "neurolens_mri_stacking_meta.joblib")


def _extract_meta_features(ds_raw, cache_in_memory: bool = False) -> tuple[np.ndarray, np.ndarray]:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    rescale = layers.Rescaling(1.0 / 255.0)
    ds = ds_raw.map(lambda x, y: (rescale(x), y), num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)

    if cache_in_memory:
                                                                                          
        batches = [(x.numpy(), y.numpy()) for x, y in ds]
        X_in = np.concatenate([b[0] for b in batches], axis=0)
        y_true = np.concatenate([b[1] for b in batches], axis=0)
        predict_input = X_in
    else:
        y_true = np.concatenate([y.numpy() for _, y in ds_raw], axis=0)
        predict_input = ds

    prob_blocks = []
    for arch in STACKING_ARCHS:
        model_path = os.path.join(PROJECT_ROOT, "models", f"neurolens_mri_{arch}.keras")
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Missing model: {model_path}")
        logger.info("Extracting probabilities with %s...", arch)
        model = keras.models.load_model(model_path)
        if cache_in_memory:
            prob_blocks.append(model.predict(predict_input, batch_size=TRAIN_BATCH_SIZE, verbose=0))
        else:
            prob_blocks.append(model.predict(predict_input, verbose=0))

    X_meta = np.hstack(prob_blocks)                  
    return X_meta, y_true


def train_stacking_meta(dataset_path: str):
    import tensorflow as tf
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedKFold

    train_dir = os.path.join(dataset_path, "Training")
    if not os.path.isdir(train_dir):
        train_dir = dataset_path

    val_raw = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="int",
        validation_split=TRAIN_VALIDATION_SPLIT,
        subset="validation",
        seed=RANDOM_SEED,
        shuffle=True,
        image_size=MRI_IMAGE_SIZE,
        batch_size=TRAIN_BATCH_SIZE,
    )

    X_val, y_val = _extract_meta_features(val_raw, cache_in_memory=True)
    logger.info("Extracted validation meta-features: %s", X_val.shape)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    grid = GridSearchCV(
        LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
        param_grid={"C": [0.1, 1.0, 10.0]},
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
    )
    grid.fit(X_val, y_val)
    best_meta = grid.best_estimator_
    logger.info("Best C=%.2f | 5-fold CV Val Accuracy: %.4f", grid.best_params_["C"], grid.best_score_)

    os.makedirs(os.path.dirname(META_MODEL_PATH), exist_ok=True)
    joblib.dump(best_meta, META_MODEL_PATH)
    logger.info("Saved stacking meta-learner to: %s", META_MODEL_PATH)


def evaluate_stacking_meta(dataset_path: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    import tensorflow as tf
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    if not os.path.isfile(META_MODEL_PATH):
        raise FileNotFoundError(f"Meta-learner not found at '{META_MODEL_PATH}'. Run --mode train first.")

    meta_model = joblib.load(META_MODEL_PATH)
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

    t0 = time.perf_counter()
    X_test, y_test = _extract_meta_features(test_raw)
    y_pred = meta_model.predict(X_test)
    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(y_test))

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    report = classification_report(y_test, y_pred, target_names=MRI_CLASSES, output_dict=True, zero_division=0)

    os.makedirs(RESULTS_TESTING_DIR, exist_ok=True)
    metrics_path = os.path.join(RESULTS_TESTING_DIR, "evaluation_metrics_ensemble_stacking.json")
    cm_path = os.path.join(RESULTS_TESTING_DIR, "confusion_matrix_ensemble_stacking.png")

    metrics = {
        "architecture": "Stacking Ensemble (LogReg)",
        "split": "testing",
        "accuracy": round(acc, 4),
        "precision_weighted": round(prec, 4),
        "recall_weighted": round(rec, 4),
        "f1_weighted": round(f1, 4),
        "num_samples": int(len(y_test)),
        "ms_per_image": round(elapsed_ms, 2),
        "per_class_report": report,
        "class_names": MRI_CLASSES,
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=MRI_CLASSES, yticklabels=MRI_CLASSES, ax=ax)
    ax.set_title("NeuroLens AI - Stacking Ensemble (LogReg) Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=120)
    plt.close()

    csv_path = os.path.join(RESULTS_TESTING_DIR, "cnn_comparison_summary.csv")
    fields = [
        "model", "accuracy", "precision_weighted", "recall_weighted", "f1_weighted",
        "glioma_recall", "meningioma_recall", "notumor_recall", "pituitary_recall",
        "total_params", "ms_per_image",
    ]
    existing_rows = []
    if os.path.isfile(csv_path):
        with open(csv_path, "r", encoding="utf-8") as f:
            existing_rows = [r for r in csv.DictReader(f) if r.get("model") != "Stacking Ensemble (LogReg)"]

    existing_rows.append({
        "model": "Stacking Ensemble (LogReg)",
        "accuracy": metrics["accuracy"],
        "precision_weighted": metrics["precision_weighted"],
        "recall_weighted": metrics["recall_weighted"],
        "f1_weighted": metrics["f1_weighted"],
        "glioma_recall": round(report["Glioma"]["recall"], 4),
        "meningioma_recall": round(report["Meningioma"]["recall"], 4),
        "notumor_recall": round(report["No Tumor"]["recall"], 4),
        "pituitary_recall": round(report["Pituitary"]["recall"], 4),
        "total_params": "37656243 (4 models + LogReg)",
        "ms_per_image": metrics["ms_per_image"],
    })
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(existing_rows)

    logger.info("Stacking Ensemble -> Accuracy: %.4f | Weighted F1: %.4f", acc, f1)
    logger.info("Saved metrics -> %s", metrics_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroLens AI - Stacking Ensemble")
    parser.add_argument("--mode", choices=["train", "test"], required=True)
    parser.add_argument("--dataset_path", default=DATASET_DIR)
    args = parser.parse_args()

    if args.mode == "train":
        train_stacking_meta(args.dataset_path)
    else:
        evaluate_stacking_meta(args.dataset_path)
