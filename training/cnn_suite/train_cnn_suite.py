# -*- coding: utf-8 -*-
"""
NeuroLens AI — Multi-Architecture CNN Training Suite
====================================================
Builds and trains EfficientNetB0, ResNet50, and DenseNet121 on the exact same
splits, augmentation, and classification head as MobileNetV2, without touching
the existing MobileNetV2 pipeline or saved models.

Usage:
  python training/cnn_suite/train_cnn_suite.py --arch efficientnetb0
  python training/cnn_suite/train_cnn_suite.py --arch all
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config.settings import (
    DATASET_DIR,
    MRI_CHANNELS,
    MRI_CLASSES,
    MRI_IMAGE_SIZE,
    PROJECT_ROOT,
    RANDOM_SEED,
    RESULTS_TRAINING_DIR,
    TRAIN_BATCH_SIZE,
    TRAIN_EPOCHS,
    TRAIN_LEARNING_RATE,
    TRAIN_VALIDATION_SPLIT,
)
from training.train_model import create_data_augmentation

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

SUPPORTED_ARCHS = ("mobilenetv2", "efficientnetb0", "resnet50", "densenet121")


def build_cnn_architecture(arch: str, input_shape: tuple, num_classes: int):
    """
    Build a compiled Keras transfer-learning model for `arch`:
    'efficientnetb0', 'resnet50', or 'densenet121'.
    """
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    tf.random.set_seed(RANDOM_SEED)
    arch_key = arch.lower()

    inputs = keras.Input(shape=input_shape)

    if arch_key == "mobilenetv2":
        # data_preparation.py normalizes pixels to [0, 1]; MobileNetV2 expects [-1, 1]
        x = layers.Rescaling(scale=2.0, offset=-1.0)(inputs)
        base_model = keras.applications.MobileNetV2(
            input_shape=input_shape, include_top=False, weights="imagenet"
        )
        model_name = "NeuroLens_MRI_MobileNetV2"
    elif arch_key == "efficientnetb0":
        # data_preparation.py normalizes pixels to [0, 1]; scale back to [0, 255]
        x = layers.Rescaling(scale=255.0)(inputs)
        base_model = keras.applications.EfficientNetB0(
            input_shape=input_shape, include_top=False, weights="imagenet"
        )
        model_name = "NeuroLens_MRI_EfficientNetB0"
    elif arch_key == "resnet50":
        x = layers.Rescaling(scale=255.0)(inputs)
        x = keras.applications.resnet50.preprocess_input(x)
        base_model = keras.applications.ResNet50(
            input_shape=input_shape, include_top=False, weights="imagenet"
        )
        model_name = "NeuroLens_MRI_ResNet50"
    elif arch_key == "densenet121":
        x = layers.Rescaling(scale=255.0)(inputs)
        x = keras.applications.densenet.preprocess_input(x)
        base_model = keras.applications.DenseNet121(
            input_shape=input_shape, include_top=False, weights="imagenet"
        )
        model_name = "NeuroLens_MRI_DenseNet121"
    else:
        raise ValueError(f"Unsupported architecture '{arch}'. Choose from {SUPPORTED_ARCHS}.")

    base_model.trainable = False
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.30)(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.30)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name=model_name)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=TRAIN_LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _save_curves(history, curves_path: str, title: str):
    """Save training/validation accuracy and loss curves."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(title, fontsize=14)

    axes[0].plot(history.history["accuracy"], label="Training Accuracy")
    axes[0].plot(history.history["val_accuracy"], label="Validation Accuracy")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="Training Loss")
    axes[1].plot(history.history["val_loss"], label="Validation Loss")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(curves_path, dpi=120)
    plt.close()
    logger.info("Training curves saved to: %s", curves_path)


def train_architecture(arch: str, dataset_path: str, epochs: int = TRAIN_EPOCHS):
    """Train a single CNN architecture using streaming tf.data batches (low RAM)."""
    import tensorflow as tf
    from tensorflow.keras import callbacks, layers

    train_dir = os.path.join(dataset_path, "Training")
    if not os.path.isdir(train_dir):
        train_dir = dataset_path

    # Stream images from disk in batches instead of loading all arrays into RAM
    train_raw = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="int",
        validation_split=TRAIN_VALIDATION_SPLIT,
        subset="training",
        seed=RANDOM_SEED,
        image_size=MRI_IMAGE_SIZE,
        batch_size=TRAIN_BATCH_SIZE,
    )
    val_raw = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="int",
        validation_split=TRAIN_VALIDATION_SPLIT,
        subset="validation",
        seed=RANDOM_SEED,
        image_size=MRI_IMAGE_SIZE,
        batch_size=TRAIN_BATCH_SIZE,
    )

    rescale = layers.Rescaling(1.0 / 255.0)
    augmentation = create_data_augmentation()

    train_ds = (
        train_raw.map(lambda x, y: (augmentation(rescale(x), training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        val_raw.map(lambda x, y: (rescale(x), y), num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )

    input_shape = MRI_IMAGE_SIZE + (MRI_CHANNELS,)
    model = build_cnn_architecture(arch, input_shape, num_classes=len(MRI_CLASSES))

    model_out = os.path.join(PROJECT_ROOT, "models", f"neurolens_mri_{arch}.keras")
    curves_out = os.path.join(RESULTS_TRAINING_DIR, f"training_curves_{arch}.png")
    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    os.makedirs(os.path.dirname(curves_out), exist_ok=True)

    cb_list = [
        callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1),
        callbacks.ModelCheckpoint(filepath=model_out, monitor="val_accuracy", save_best_only=True, verbose=1),
    ]

    logger.info("Training %s for up to %d epochs...", arch, epochs)
    history = model.fit(train_ds, epochs=epochs, validation_data=val_ds, callbacks=cb_list)
    _save_curves(history, curves_out, f"NeuroLens AI - {arch} Training Curves")
    logger.info("Saved %s model to: %s", arch, model_out)
    return model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroLens AI — Multi-CNN Training Suite")
    parser.add_argument(
        "--arch",
        choices=[*SUPPORTED_ARCHS, "all"],
        required=True,
        help="Architecture to train (or 'all' to train all 3 sequentially).",
    )
    parser.add_argument("--dataset_path", default=DATASET_DIR, help="Path to dataset root.")
    parser.add_argument("--epochs", type=int, default=TRAIN_EPOCHS, help="Max training epochs.")
    args = parser.parse_args()

    targets = SUPPORTED_ARCHS if args.arch == "all" else (args.arch,)
    for target_arch in targets:
        train_architecture(target_arch, args.dataset_path, epochs=args.epochs)
