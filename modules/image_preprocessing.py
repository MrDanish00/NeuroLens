
import io
import logging

import cv2
import numpy as np
from PIL import Image

from config.settings import MRI_IMAGE_SIZE, MRI_CHANNELS

logger = logging.getLogger(__name__)


def load_image_from_path(image_path: str) -> np.ndarray | None:
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        logger.warning("OpenCV could not read image at: %s", image_path)
        return None
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return img_rgb


def load_image_from_bytes(file_bytes: bytes) -> np.ndarray | None:
    try:
        pil_image = Image.open(io.BytesIO(file_bytes))
                                                                         
                                               
        pil_image = pil_image.convert("RGB")
        return np.array(pil_image)
    except Exception as exc:
        logger.warning("Could not decode image from bytes: %s", exc)
        return None


def resize_image(image: np.ndarray, target_size: tuple = MRI_IMAGE_SIZE) -> np.ndarray:
    resized = cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)
    return resized


def normalize_image(image: np.ndarray) -> np.ndarray:
    return image.astype(np.float32) / 255.0


def preprocess_for_inference(image: np.ndarray) -> np.ndarray | None:
    if image is None or image.ndim != 3:
        logger.error("preprocess_for_inference received an invalid image (None or wrong dimensions).")
        return None

                                                              
    if image.shape[2] == 4:
        image = image[:, :, :3]
    elif image.shape[2] != 3:
        logger.error("Image has an unexpected number of channels: %d", image.shape[2])
        return None

    resized = resize_image(image, MRI_IMAGE_SIZE)
    normalized = normalize_image(resized)

                                                   
    batched = np.expand_dims(normalized, axis=0)
    return batched


def preprocess_for_ocr(image: np.ndarray) -> np.ndarray:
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
