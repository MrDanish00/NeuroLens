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
    Build the NeuroLens CNN architecture.

    Parameters
    ----------
    input_shape : (H, W, C)  — matches MRI_IMAGE_SIZE + MRI_CHANNELS
    num_classes : number of output classes (4 for this project)

    Returns
    -------
    A compiled Keras Sequential model.
    """
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    tf.random.set_seed(RANDOM_SEED)

    model = keras.Sequential(
        [
            keras.Input(shape=input_shape),

            # --- Convolutional Block 1 ---
            # 32 filters detect low-level features (edges, textures).
            layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # --- Convolutional Block 2 ---
            # 64 filters detect higher-level combinations of features.
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # --- Convolutional Block 3 ---
            # 128 filters for more abstract features.
            layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.30),

            # --- Convolutional Block 4 ---
            layers.Conv2D(256, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.30),

            # Global Average Pooling is more parameter-efficient than Flatten
            # and also acts as a regulariser by itself.
            layers.GlobalAveragePooling2D(),

            # --- Dense Classifier ---
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.50),  # Higher dropout here to prevent overfitting
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.30),

            # Output: one probability per class, summing to 1.0 (softmax).
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="NeuroLens_MRI_CNN",
    )

    # Adam is an adaptive learning-rate optimiser that generally works well
    # without extensive tuning.  Categorical crossentropy is the standard
    # loss for multi-class classification.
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
            layers.RandomRotation(0.10),   # ±10% rotation
            layers.RandomZoom(0.10),       # ±10% zoom
            layers.RandomContrast(0.10),   # slight contrast variation
        ],
        name="data_augmentation",
    )


def train_model(dataset_path: str):
    """
    Main training function.

    Loads data, builds the model, trains it with early stopping and
    learning-rate reduction, and saves the result.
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

    # --- Build model ---
    input_shape = MRI_IMAGE_SIZE + (MRI_CHANNELS,)
    model = build_cnn_model(input_shape, num_classes=len(MRI_CLASSES))
    model.summary(print_fn=lambda line: logger.info("%s", line))

    # --- Callbacks ---
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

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
            filepath=MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    # --- Train ---
    logger.info("Starting training for up to %d epochs.", TRAIN_EPOCHS)
    history = model.fit(
        train_ds,
        epochs=TRAIN_EPOCHS,
        validation_data=val_ds,
        callbacks=callback_list,
    )

    logger.info("Training complete.  Best model saved to: %s", MODEL_PATH)

    # --- Save training curves ---
    _save_training_curves(history)

    return model, history


def _save_training_curves(history):
    """
    Save accuracy and loss curves to results/training_curves.png.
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
    plt.savefig(TRAINING_CURVES_PATH, dpi=120)
    plt.close()
    logger.info("Training curves saved to: %s", TRAINING_CURVES_PATH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroLens AI — Model Training")
    parser.add_argument(
        "--dataset_path",
        required=True,
        help="Path to the root of the Brain Tumor MRI Dataset.",
    )
    args = parser.parse_args()

    train_model(args.dataset_path)
