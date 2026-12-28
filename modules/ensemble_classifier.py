
import os
from functools import lru_cache

import numpy as np

from config.settings import MRI_CLASSES, PROJECT_ROOT
from modules.image_preprocessing import load_image_from_bytes, preprocess_for_inference

ENSEMBLE_SPECS = [
    ("resnet50", 0.8749),
    ("densenet121", 0.8337),
    ("mobilenetv2", 0.8230),
    ("efficientnetb0", 0.8097),
]


@lru_cache(maxsize=1)
def _load_ensemble_models():
    from tensorflow import keras

    loaded = []
    for arch, weight in ENSEMBLE_SPECS:
        path = os.path.join(PROJECT_ROOT, "models", f"neurolens_mri_{arch}.keras")
        if not os.path.isfile(path):
            return None
        loaded.append((arch, weight, keras.models.load_model(path)))
    return loaded


def classify_mri_ensemble(file_bytes: bytes, weighted: bool = True) -> dict:
    result = {"success": False, "label": None, "confidence": None, "all_probs": {}, "error": None}

    models = _load_ensemble_models()
    if not models:
        result["error"] = "One or more ensemble models are missing from models/."
        return result

    image = load_image_from_bytes(file_bytes)
    if image is None:
        result["error"] = "Could not decode the uploaded image."
        return result

    preprocessed = preprocess_for_inference(image)
    if preprocessed is None:
        result["error"] = "Image preprocessing failed."
        return result

    probs_list = []
    weights = []
    for _, w, model in models:
        probs_list.append(model.predict(preprocessed, verbose=0)[0])
        weights.append(w if weighted else 1.0)

    w_arr = np.array(weights, dtype=np.float32)
    w_arr /= w_arr.sum()
    avg_probs = np.tensordot(w_arr, np.stack(probs_list, axis=0), axes=(0, 0))

    top_idx = int(np.argmax(avg_probs))
    result.update({
        "success": True,
        "label": MRI_CLASSES[top_idx],
        "confidence": float(avg_probs[top_idx]),
        "all_probs": {cls: float(avg_probs[i]) for i, cls in enumerate(MRI_CLASSES)},
    })
    return result


@lru_cache(maxsize=1)
def _load_stacking_meta():
    import joblib

    meta_path = os.path.join(PROJECT_ROOT, "models", "neurolens_mri_stacking_meta.joblib")
    if not os.path.isfile(meta_path):
        return None
    return joblib.load(meta_path)


def classify_mri_stacking(file_bytes: bytes) -> dict:
    result = {"success": False, "label": None, "confidence": None, "all_probs": {}, "error": None}

    models = _load_ensemble_models()
    meta = _load_stacking_meta()
    if not models or meta is None:
        result["error"] = "Ensemble models or stacking meta-learner not found in models/."
        return result

    image = load_image_from_bytes(file_bytes)
    if image is None:
        result["error"] = "Could not decode the uploaded image."
        return result

    preprocessed = preprocess_for_inference(image)
    if preprocessed is None:
        result["error"] = "Image preprocessing failed."
        return result

    prob_blocks = [model.predict(preprocessed, verbose=0) for _, _, model in models]
    X_meta = np.hstack(prob_blocks)
    meta_probs = meta.predict_proba(X_meta)[0]

    top_idx = int(np.argmax(meta_probs))
    result.update({
        "success": True,
        "label": MRI_CLASSES[top_idx],
        "confidence": float(meta_probs[top_idx]),
        "all_probs": {cls: float(meta_probs[i]) for i, cls in enumerate(MRI_CLASSES)},
    })
    return result
