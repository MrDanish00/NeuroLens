
import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config.settings import (
    MRI_CHANNELS,
    MRI_IMAGE_SIZE,
    PROJECT_ROOT,
    RANDOM_SEED,
    TRAIN_BATCH_SIZE,
    TRAIN_EPOCHS,
    TRAIN_LEARNING_RATE,
)
from training.train_model import create_data_augmentation

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

GUARD_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "Data_Guard")
GUARD_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "mri_guard_mobilenetv2.keras")
GUARD_RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "mri_guard")


def build_mri_guard_model(input_shape: tuple):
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
    x = layers.Rescaling(scale=2.0, offset=-1.0)(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.30)(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.30)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs, outputs, name="MRIGuardModel")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=TRAIN_LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def _save_guard_curves(history, out_path: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("NeuroLens MRI Guard - Training Curves", fontsize=14)

    axes[0].plot(history.history["accuracy"], label="Train Accuracy")
    axes[0].plot(history.history["val_accuracy"], label="Val Accuracy")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="Train Loss")
    axes[1].plot(history.history["val_loss"], label="Val Loss")
    axes[1].set_title("Binary Crossentropy Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    logger.info("Saved training curves -> %s", out_path)


def train_guard(data_dir: str = GUARD_DATA_DIR, epochs: int = TRAIN_EPOCHS):
    import tensorflow as tf
    from tensorflow.keras import callbacks, layers

    train_dir = os.path.join(data_dir, "Training")
    val_dir = os.path.join(data_dir, "Validation")

    class_names = ["not_brain_mri", "brain_mri"]                                    

    train_raw = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="int",
        class_names=class_names,
        seed=RANDOM_SEED,
        image_size=MRI_IMAGE_SIZE,
        batch_size=TRAIN_BATCH_SIZE,
    )
    val_raw = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="int",
        class_names=class_names,
        shuffle=False,
        image_size=MRI_IMAGE_SIZE,
        batch_size=TRAIN_BATCH_SIZE,
    )

    n_neg = len(os.listdir(os.path.join(train_dir, "not_brain_mri")))
    n_pos = len(os.listdir(os.path.join(train_dir, "brain_mri")))
    total = n_neg + n_pos
    class_weight = {0: total / (2.0 * n_neg), 1: total / (2.0 * n_pos)}
    logger.info("Class weights -> 0 (not_brain_mri): %.3f | 1 (brain_mri): %.3f", class_weight[0], class_weight[1])

    rescale = layers.Rescaling(1.0 / 255.0)
    augmentation = create_data_augmentation()

    train_ds = (
        train_raw.map(lambda x, y: (augmentation(rescale(x), training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = val_raw.map(lambda x, y: (rescale(x), y), num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)

    model = build_mri_guard_model(MRI_IMAGE_SIZE + (MRI_CHANNELS,))
    os.makedirs(os.path.dirname(GUARD_MODEL_PATH), exist_ok=True)
    os.makedirs(GUARD_RESULTS_DIR, exist_ok=True)

    cb_list = [
        callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1),
        callbacks.ModelCheckpoint(filepath=GUARD_MODEL_PATH, monitor="val_accuracy", save_best_only=True, verbose=1),
    ]

    history = model.fit(
        train_ds,
        epochs=epochs,
        validation_data=val_ds,
        class_weight=class_weight,
        callbacks=cb_list,
    )
    _save_guard_curves(history, os.path.join(GUARD_RESULTS_DIR, "training_curves_guard.png"))
    logger.info("MRI Guard model saved -> %s", GUARD_MODEL_PATH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train NeuroLens MRI Guard")
    parser.add_argument("--data_dir", default=GUARD_DATA_DIR)
    parser.add_argument("--epochs", type=int, default=TRAIN_EPOCHS)
    args = parser.parse_args()
    train_guard(args.data_dir, epochs=args.epochs)
