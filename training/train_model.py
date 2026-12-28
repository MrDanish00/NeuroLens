
import argparse
import logging
import os
import sys

import numpy as np

                                 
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

                                     
np.random.seed(RANDOM_SEED)


def build_cnn_model(input_shape: tuple, num_classes: int):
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
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="NeuroLens_MRI_MobileNetV2")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=TRAIN_LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def create_data_augmentation():
    from tensorflow.keras import layers, Sequential

    return Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.05),                 
            layers.RandomZoom(0.05),                 
            layers.RandomContrast(0.05),                              
        ],
        name="data_augmentation",
    )


def prepare_finetune_model(base_model_path: str = MODEL_PATH, unfreeze_last_n: int = 35):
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
    import tensorflow as tf
    from tensorflow.keras import callbacks

    from training.data_preparation import prepare_splits

                                 
    logger.info("Preparing dataset from: %s", dataset_path)
    splits = prepare_splits(dataset_path)
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]

    logger.info(
        "Training samples: %d | Validation samples: %d",
        len(X_train),
        len(X_val),
    )

                                        
    augmentation = create_data_augmentation()

    def augment(x, y):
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

                       
    os.makedirs(os.path.dirname(curves_path), exist_ok=True)
    os.makedirs(os.path.dirname(output_model_path), exist_ok=True)

    callback_list = [
                                                                        
                                                     
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
                                                                         
                                                
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1,
        ),
                                                       
        callbacks.ModelCheckpoint(
            filepath=output_model_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

                   
    logger.info("Starting %s for up to %d epochs.", "fine-tuning" if finetune else "training", epochs)
    history = model.fit(
        train_ds,
        epochs=epochs,
        validation_data=val_ds,
        callbacks=callback_list,
    )

    logger.info("Training complete.  Best model saved to: %s", output_model_path)

                                  
    _save_training_curves(history, curves_path=curves_path)

    return model, history


def _save_training_curves(history, curves_path: str = TRAINING_CURVES_PATH):
    import matplotlib
    matplotlib.use("Agg")                                                
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("NeuroLens AI - Training Curves", fontsize=14)

                   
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroLens AI - Model Training")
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
