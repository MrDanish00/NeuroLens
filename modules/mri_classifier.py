
import json
import logging
import os
from functools import lru_cache
from typing import Optional

import numpy as np

from config.settings import (
    MRI_CLASSES,
    MRI_IMAGE_SIZE,
    MODEL_PATH,
    METRICS_PATH,
)
from modules.image_preprocessing import (
    load_image_from_bytes,
    preprocess_for_inference,
)

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_model_cached(model_mtime: float):
    try:
        import tensorflow as tf                                         
        from tensorflow import keras
    except ImportError:
        logger.error("TensorFlow is not installed.  Cannot load MRI model.")
        return None

    try:
        model = keras.models.load_model(MODEL_PATH)
        logger.info("MRI model loaded successfully from '%s'.", MODEL_PATH)
        return model
    except Exception as exc:
        logger.error("Failed to load MRI model: %s", exc)
        return None


def _load_model():
    if not os.path.isfile(MODEL_PATH):
        logger.warning(
            "Trained model not found at '%s'.  "
            "Run training/train_model.py first to generate it.",
            MODEL_PATH,
        )
        return None
    return _load_model_cached(os.path.getmtime(MODEL_PATH))


def is_model_available() -> bool:
    return os.path.isfile(MODEL_PATH)


def classify_mri_image(file_bytes: bytes) -> dict:
    result = {
        "success": False,
        "label": None,
        "confidence": None,
        "all_probs": {},
        "error": None,
    }

                                
    model = _load_model()
    if model is None:
        result["error"] = (
            "The trained model is not available.  "
            "Please run training/train_model.py first."
        )
        return result

                                               
    image = load_image_from_bytes(file_bytes)
    if image is None:
        result["error"] = (
            "The uploaded file could not be read as an image.  "
            "Please upload a valid JPG, PNG, BMP, or TIFF file."
        )
        return result

                                
    preprocessed = preprocess_for_inference(image)
    if preprocessed is None:
        result["error"] = (
            "Image preprocessing failed.  The image may be corrupted or "
            "have an unsupported format."
        )
        return result

                                    
    try:
        predictions = model.predict(preprocessed, verbose=0)                 
    except Exception as exc:
        logger.error("Model prediction failed: %s", exc)
        result["error"] = f"Prediction error: {exc}"
        return result

                                                                           
    probs = predictions[0]

                                                                
    all_probs = {cls: float(probs[i]) for i, cls in enumerate(MRI_CLASSES)}

    top_index = int(np.argmax(probs))
    result.update(
        {
            "success": True,
            "label": MRI_CLASSES[top_index],
            "confidence": float(probs[top_index]),
            "all_probs": all_probs,
        }
    )
    return result


def load_evaluation_metrics() -> Optional[dict]:
    if not os.path.isfile(METRICS_PATH):
        return None
    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        logger.warning("Could not read evaluation metrics: %s", exc)
        return None
