# -*- coding: utf-8 -*-
"""
NeuroLens AI — Dataset Preparation
=====================================
Loads brain MRI images from a directory structure, checks them for
corruption, encodes labels, splits into train/validation/test sets,
and returns TensorFlow datasets ready for training.

Expected dataset directory layout (standard Kaggle format):
  <dataset_root>/
    Training/
      glioma/      *.jpg / *.png ...
      meningioma/
      notumor/
      pituitary/
    Testing/
      glioma/
      meningioma/
      notumor/
      pituitary/

If your dataset uses a flat structure with no Testing/ split, the
script creates its own train/val/test split from Training/ only.

Usage:
  python training/data_preparation.py --dataset_path /path/to/dataset

This script does NOT train the model; run train_model.py for that.
"""

import argparse
import logging
import os
import sys

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

# Allow imports from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import (
    DATASET_DIR,
    MRI_CLASSES,
    MRI_IMAGE_SIZE,
    RANDOM_SEED,
    TRAIN_TEST_SPLIT,
    TRAIN_VALIDATION_SPLIT,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Map directory name variations to our canonical class list
_DIR_TO_CLASS = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "no_tumor": "No Tumor",
    "no tumor": "No Tumor",
    "pituitary": "Pituitary",
}


def _map_dir_name(dir_name: str) -> str | None:
    """Convert a directory name to a canonical class name, or None if unknown."""
    return _DIR_TO_CLASS.get(dir_name.lower().strip())


def load_images_from_directory(
    root_dir: str,
    target_size: tuple = MRI_IMAGE_SIZE,
    seen_hashes: set | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], int]:
    """
    Walk a dataset directory, load images, check for duplicates, and assign labels.

    Returns
    -------
    images      : np.ndarray, shape (N, H, W, 3), dtype float32, values [0, 1]
    labels      : np.ndarray, shape (N,), dtype int32
    skipped     : list of paths that could not be loaded
    dup_count   : number of duplicate images skipped
    """
    import hashlib

    images = []
    labels = []
    skipped = []
    dup_count = 0
    if seen_hashes is None:
        seen_hashes = set()

    if not os.path.isdir(root_dir):
        raise FileNotFoundError(f"Dataset directory not found: '{root_dir}'")

    for class_dir in sorted(os.listdir(root_dir)):
        full_class_dir = os.path.join(root_dir, class_dir)
        if not os.path.isdir(full_class_dir):
            continue

        canonical = _map_dir_name(class_dir)
        if canonical is None:
            logger.warning("Skipping unrecognised class directory: '%s'", class_dir)
            continue

        class_index = MRI_CLASSES.index(canonical)
        class_count = 0

        for fname in sorted(os.listdir(full_class_dir)):
            fpath = os.path.join(full_class_dir, fname)
            img_bgr = cv2.imread(fpath)
            if img_bgr is None:
                skipped.append(fpath)
                continue

            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img_rgb, target_size, interpolation=cv2.INTER_LINEAR)

            # Deduplicate across splits to prevent data leakage
            img_hash = hashlib.md5(img_resized.tobytes()).hexdigest()
            if img_hash in seen_hashes:
                dup_count += 1
                continue
            seen_hashes.add(img_hash)

            img_normalized = img_resized.astype(np.float32) / 255.0

            images.append(img_normalized)
            labels.append(class_index)
            class_count += 1

        logger.info("  Loaded %d unique images for class '%s'.", class_count, canonical)

    if not images:
        raise ValueError(
            "No images could be loaded from the dataset directory.  "
            "Check the path and directory structure."
        )

    return (
        np.array(images, dtype=np.float32),
        np.array(labels, dtype=np.int32),
        skipped,
        dup_count,
    )


def prepare_splits(
    dataset_path: str,
) -> dict:
    """
    Load all images and create train / validation / test splits.

    If a Testing/ subdirectory exists, it is used as the test set and
    Training/ is split into train+validation.  Otherwise, Training/ is
    split three ways.

    Returns
    -------
    dict with keys: X_train, X_val, X_test, y_train, y_val, y_test
    """
    training_dir = os.path.join(dataset_path, "Training")
    testing_dir = os.path.join(dataset_path, "Testing")

    has_testing_split = os.path.isdir(testing_dir)

    seen_hashes: set[str] = set()

    logger.info("Loading training images from: %s", training_dir)
    X_all, y_all, skipped, dup_train = load_images_from_directory(
        training_dir, seen_hashes=seen_hashes
    )

    if skipped:
        logger.warning("%d image(s) could not be loaded and were skipped.", len(skipped))
    if dup_train:
        logger.info("Removed %d duplicate image(s) from Training/.", dup_train)

    logger.info("Total unique training images loaded: %d", len(X_all))

    # Split training images into train and validation
    # Using stratify=y_all ensures each class has the same proportion in both sets.
    X_train, X_val, y_train, y_val = train_test_split(
        X_all,
        y_all,
        test_size=TRAIN_VALIDATION_SPLIT,
        random_state=RANDOM_SEED,
        stratify=y_all,
    )

    if has_testing_split:
        logger.info("Loading test images from: %s", testing_dir)
        X_test, y_test, skipped_test, dup_test = load_images_from_directory(
            testing_dir, seen_hashes=seen_hashes
        )
        if skipped_test:
            logger.warning("%d test image(s) skipped.", len(skipped_test))
        if dup_test:
            logger.info("Removed %d duplicate/leaked image(s) from Testing/.", dup_test)
        logger.info("Test images loaded: %d", len(X_test))
    else:
        logger.info(
            "No Testing/ directory found.  "
            "Splitting Training/ data for the test set."
        )
        X_train, X_test, y_train, y_test = train_test_split(
            X_train,
            y_train,
            test_size=TRAIN_TEST_SPLIT,
            random_state=RANDOM_SEED,
            stratify=y_train,
        )

    logger.info(
        "Split sizes — Train: %d | Validation: %d | Test: %d",
        len(X_train),
        len(X_val),
        len(X_test),
    )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroLens AI — Dataset Preparation")
    parser.add_argument(
        "--dataset_path",
        default=DATASET_DIR,
        help="Path to the root of the Brain Tumor MRI Dataset (default: Data/).",
    )
    args = parser.parse_args()

    splits = prepare_splits(args.dataset_path)
    logger.info("Data preparation complete.  Splits are ready for training.")
    for split_name in ("X_train", "X_val", "X_test"):
        logger.info("  %s shape: %s", split_name, splits[split_name].shape)
