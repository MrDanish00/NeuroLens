# -*- coding: utf-8 -*-
"""
NeuroLens AI — CNN Model Training Script
==========================================
Builds, trains, and saves the brain MRI classification model.

Architecture overview:
  - Three convolutional blocks, each with Conv2D → ReLU → MaxPool.
  - Dropout after each block to reduce overfitting.
  - Global Average Pooling instead of Flatten — this reduces the
    parameter count substantially and helps the model generalise.
  - Two Dense layers with ReLU, followed by a 4-class Softmax output.

The architecture is intentionally moderate in depth — deep enough to
learn meaningful MRI features, but simple enough to train on a CPU or
a free Colab GPU in a reasonable time.

Usage:
  python training/train_model.py --dataset_path /path/to/dataset

Outputs:
  models/neurolens_mri_model.keras   — the trained model
  results/training_curves.png        — accuracy and loss curves
"""

import argparse
import logging
import os
import sys

import numpy as np

# Allow imports from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import (
    DATASET_DIR,
    MRI_CLASSES,
    MRI_IMAGE_SIZE,
    MRI_CHANNELS,
    MODEL_PATH,
    RANDOM_SEED,
    RESULTS_DIR,
    TRAIN_BATCH_SIZE,
    TRAIN_EPOCHS,
    TRAIN_LEARNING_RATE,
    TRAINING_CURVES_PATH,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Fix random seed for reproducibility
np.random.seed(RANDOM_SEED)


def build_cnn_model(input_shape: tuple, num_classes: int):
    """
    Build the NeuroLens MRI classification model using MobileNetV2 transfer learning.

    Parameters
    ----------
    input_shape : (H, W, C)  — matches MRI_IMAGE_SIZE + MRI_CHANNELS
    num_classes : number of output classes (4 for this project)

    Returns
    -------
    A compiled Keras Model.
    """
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    tf.random.set_seed(RANDOM_SEED)

    base_model = keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = keras.Input(shape=input_shape)
    # Data pipeline scales pixels to [0, 1]; MobileNetV2 expects [-1, 1].
    x = layers.Rescaling(scale=2.0, offset=-1.0)(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.30)(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.30)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="NeuroLens_MRI_MobileNetV2")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=TRAIN_LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def create_data_augmentation():
    """
    Create a Keras data augmentation pipeline for training images.

    Augmentation artificially increases dataset diversity by applying
    random transformations.  This helps the model generalise to MRI
    scans that are slightly rotated, flipped, or differently zoomed.

    We only augment training images; validation and test images are
    never augmented to ensure fair evaluation.
    """
    from tensorflow.keras import layers, Sequential

    return Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.05),   # ±5% rotation
            layers.RandomZoom(0.05),       # ±5% zoom
            layers.RandomContrast(0.05),   # slight contrast variation
        ],
        name="data_augmentation",
    )


def prepare_finetune_model(base_model_path: str = MODEL_PATH, unfreeze_last_n: int = 35):
    """
    Load an existing saved model, unfreeze the last `unfreeze_last_n` layers
    of its nested MobileNetV2 backbone (keeping all BatchNormalization layers
    frozen in inference mode), and recompile with a low learning rate (5e-5).
    """
    from tensorflow import keras

    if not os.path.isfile(base_model_path):
        raise FileNotFoundError(
            f"Base model not found at '{base_model_path}'. Train the base model first."
        )

    model = keras.models.load_model(base_model_path)
    backbone = None
    for layer in model.layers:
        if layer.name.lower().startswith("mobilenetv2"):
            backbone = layer
            break

    if backbone is None:
        raise ValueError("Could not locate nested MobileNetV2 backbone in saved model.")

    backbone.trainable = True
    split_idx = max(0, len(backbone.layers) - unfreeze_last_n)
    for layer in backbone.layers[:split_idx]:
        layer.trainable = False
    for layer in backbone.layers[split_idx:]:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=5e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_model(dataset_path: str, finetune: bool = False):
    """
    Main training function.

    Loads data, builds (or loads for fine-tuning) the model, trains it with
    early stopping and learning-rate reduction, and saves the result.
    """
    import tensorflow as tf
    from tensorflow.keras import callbacks

    from training.data_preparation import prepare_splits

    # --- Load and split data ---
    logger.info("Preparing dataset from: %s", dataset_path)
    splits = prepare_splits(dataset_path)
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]

    logger.info(
        "Training samples: %d | Validation samples: %d",
        len(X_train),
        len(X_val),
    )

    # --- Create TensorFlow datasets ---
    # Using tf.data for efficiency — it pipelines loading, augmentation,
    # and GPU transfer so the GPU is never waiting for data.
    augmentation = create_data_augmentation()

    def augment(x, y):
        """Apply augmentation during training."""
        x = augmentation(x, training=True)
        return x, y

    train_ds = (
        tf.data.Dataset.from_tensor_slices((X_train, y_train))
        .shuffle(buffer_size=len(X_train), seed=RANDOM_SEED)
        .batch(TRAIN_BATCH_SIZE)
        .map(augment, num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )

    val_ds = (
        tf.data.Dataset.from_tensor_slices((X_val, y_val))
        .batch(TRAIN_BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )

    # --- Build or load model ---
    if finetune:
        logger.info("Fine-tuning mode: loading base model from %s", MODEL_PATH)
        model = prepare_finetune_model(MODEL_PATH, unfreeze_last_n=35)
        output_model_path = os.path.join(
            os.path.dirname(MODEL_PATH), "neurolens_mri_model_finetuned.keras"
        )
        curves_path = os.path.join(
            os.path.dirname(TRAINING_CURVES_PATH), "training_curves_finetuned.png"
        )
        epochs = 12
    else:
        input_shape = MRI_IMAGE_SIZE + (MRI_CHANNELS,)
        model = build_cnn_model(input_shape, num_classes=len(MRI_CLASSES))
        output_model_path = MODEL_PATH
        curves_path = TRAINING_CURVES_PATH
        epochs = TRAIN_EPOCHS

    model.summary(print_fn=lambda line: logger.info("%s", line))

    # --- Callbacks ---
    os.makedirs(os.path.dirname(curves_path), exist_ok=True)
    os.makedirs(os.path.dirname(output_model_path), exist_ok=True)

    callback_list = [
        # EarlyStopping monitors validation loss and stops training when
        # it stops improving, preventing overfitting.
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        # ReduceLROnPlateau halves the learning rate when validation loss
        # plateaus, allowing finer optimisation.
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1,
        ),
        # Save the best model checkpoint automatically.
        callbacks.ModelCheckpoint(
            filepath=output_model_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    # --- Train ---
    logger.info("Starting %s for up to %d epochs.", "fine-tuning" if finetune else "training", epochs)
    history = model.fit(
        train_ds,
        epochs=epochs,
        validation_data=val_ds,
        callbacks=callback_list,
    )

    logger.info("Training complete.  Best model saved to: %s", output_model_path)

    # --- Save training curves ---
    _save_training_curves(history, curves_path=curves_path)

    return model, history


def _save_training_curves(history, curves_path: str = TRAINING_CURVES_PATH):
    """
    Save accuracy and loss curves to `curves_path`.
    """
    import matplotlib
    matplotlib.use("Agg")  # Use non-interactive backend for saving files
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("NeuroLens AI — Training Curves", fontsize=14)

    # Accuracy plot
    axes[0].plot(history.history["accuracy"], label="Training Accuracy")
    axes[0].plot(history.history["val_accuracy"], label="Validation Accuracy")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    # Loss plot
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroLens AI — Model Training")
    parser.add_argument(
        "--dataset_path",
        default=DATASET_DIR,
        help="Path to the root of the Brain Tumor MRI Dataset (default: Data/).",
    )
    parser.add_argument(
        "--finetune",
        action="store_true",
        help="Fine-tune the top 35 layers of MobileNetV2 from the saved model.",
    )
    args = parser.parse_args()

    train_model(args.dataset_path, finetune=args.finetune)
