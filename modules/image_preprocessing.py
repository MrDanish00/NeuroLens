# -*- coding: utf-8 -*-
"""
NeuroLens AI — Image Preprocessing for MRI Classification
===========================================================
This module handles everything that needs to happen to a raw image
before it is fed into the CNN.  The *exact same* pipeline must be
applied both during training (in training/data_preparation.py) and
during inference (here), otherwise the model will see images that
look different from what it was trained on.
"""

import io
import logging

import cv2
import numpy as np
from PIL import Image

from config.settings import MRI_IMAGE_SIZE, MRI_CHANNELS

logger = logging.getLogger(__name__)


def load_image_from_path(image_path: str) -> np.ndarray | None:
    """
    Load an image from a file path using OpenCV.

    Returns the image as a NumPy array in RGB order, or None if the
    file cannot be read (e.g. corrupted or unsupported format).

    OpenCV reads images in BGR order by default, so we convert to RGB
    to match what PIL and most ML frameworks expect.
    """
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        logger.warning("OpenCV could not read image at: %s", image_path)
        return None
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return img_rgb


def load_image_from_bytes(file_bytes: bytes) -> np.ndarray | None:
    """
    Load an image from raw bytes (e.g. from a Streamlit file uploader).

    Uses PIL as the decoder because it handles a wider range of formats
    than cv2.imdecode reliably does, then converts to a NumPy array for
    uniform downstream handling.
    """
    try:
        pil_image = Image.open(io.BytesIO(file_bytes))
        # Ensure the image is in RGB mode regardless of its original mode
        # (some PNGs use RGBA or palette mode).
        pil_image = pil_image.convert("RGB")
        return np.array(pil_image)
    except Exception as exc:
        logger.warning("Could not decode image from bytes: %s", exc)
        return None


def resize_image(image: np.ndarray, target_size: tuple = MRI_IMAGE_SIZE) -> np.ndarray:
    """
    Resize an image to the target (width, height) using bilinear interpolation.

    Bilinear interpolation (INTER_LINEAR) is a reasonable default: it is
    faster than cubic interpolation and usually good enough for CNN inputs.
    """
    resized = cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)
    return resized


def normalize_image(image: np.ndarray) -> np.ndarray:
    """
    Normalize pixel values from [0, 255] to [0.0, 1.0].

    Dividing by 255 is a simple, transparent normalization that is easy
    to explain and consistent with what most pre-trained vision models
    expect.  We use float32 to match TensorFlow's default compute dtype.
    """
    return image.astype(np.float32) / 255.0


def preprocess_for_inference(image: np.ndarray) -> np.ndarray | None:
    """
    Full preprocessing pipeline for a single inference image.

    Steps:
      1. Validate that the array has the right number of dimensions.
      2. Resize to the model's expected input size.
      3. Normalize pixel values.
      4. Add a batch dimension (the model expects shape [batch, H, W, C]).

    Returns the preprocessed array ready to be passed to model.predict(),
    or None if the input is invalid.
    """
    if image is None or image.ndim != 3:
        logger.error("preprocess_for_inference received an invalid image (None or wrong dimensions).")
        return None

    # Ensure we have 3 colour channels; drop alpha if present.
    if image.shape[2] == 4:
        image = image[:, :, :3]
    elif image.shape[2] != 3:
        logger.error("Image has an unexpected number of channels: %d", image.shape[2])
        return None

    resized = resize_image(image, MRI_IMAGE_SIZE)
    normalized = normalize_image(resized)

    # Model expects a batch dimension: (1, H, W, C)
    batched = np.expand_dims(normalized, axis=0)
    return batched


def preprocess_for_ocr(image: np.ndarray) -> np.ndarray:
    """
    Prepare an image for Tesseract OCR.

    Steps:
      1. Convert to grayscale.
      2. Upscale small images (< 1200 px wide) so small characters are clear.
      3. Apply a 3x3 Gaussian blur to suppress sensor noise.
      4. Apply Otsu's thresholding for adaptive binarization.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    height, width = gray.shape[:2]
    if width < 1200:
        scale = 2.0
        gray = cv2.resize(
            gray,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_CUBIC,
        )

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return binary
