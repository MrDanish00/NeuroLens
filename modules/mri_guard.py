
import json
import os
from functools import lru_cache

from config.settings import PROJECT_ROOT
from modules.image_preprocessing import load_image_from_bytes, preprocess_for_inference

GUARD_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "mri_guard_mobilenetv2.keras")
GUARD_CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "mri_guard_config.json")


def is_guard_available() -> bool:
    return os.path.isfile(GUARD_MODEL_PATH)


@lru_cache(maxsize=1)
def _load_guard_model(mtime: float):
    from tensorflow import keras

    return keras.models.load_model(GUARD_MODEL_PATH)


def _get_thresholds() -> tuple[float, float]:
    accept_t, uncertain_low = 0.50, 0.35
    if os.path.isfile(GUARD_CONFIG_PATH):
        try:
            with open(GUARD_CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            accept_t = float(cfg.get("accept_threshold", 0.50))
            uncertain_low = float(cfg.get("uncertain_low", max(0.20, accept_t - 0.15)))
        except Exception:
            pass
    return accept_t, uncertain_low


def validate_mri_image(file_bytes: bytes) -> dict:
    accept_t, uncertain_low = _get_thresholds()
    if not is_guard_available():
        return {"model_available": False, "status": "accepted", "probability": None, "threshold": accept_t}

    image = load_image_from_bytes(file_bytes)
    preprocessed = preprocess_for_inference(image) if image is not None else None
    if preprocessed is None:
        return {"model_available": True, "status": "rejected", "probability": 0.0, "threshold": accept_t}

    model = _load_guard_model(os.path.getmtime(GUARD_MODEL_PATH))
    prob = float(model.predict(preprocessed, verbose=0)[0][0])

    if prob >= accept_t:
        status = "accepted"
    elif prob >= uncertain_low:
        status = "uncertain"
    else:
        status = "rejected"

    return {
        "model_available": True,
        "status": status,
        "probability": prob,
        "threshold": accept_t,
    }
