# -*- coding: utf-8 -*-
"""
NeuroLens AI — Grad-CAM Explainability Module
==============================================
Generates Gradient-weighted Class Activation Mapping (Grad-CAM) heatmaps
for the MRI classification CNN so users can inspect which image regions
most influenced a prediction.

Method Summary (Selvaraju et al., 2017 — see REFERENCES.md):
  1. Locate the convolutional backbone (MobileNetV2) inside the saved model
     and extract its final spatial feature map (`out_relu`, 7x7x1280).
  2. Run a manual forward pass inside `tf.GradientTape`: apply any layers
     preceding the backbone (e.g. `Rescaling`), pass through the feature
     extractor, watch the feature map, and then pass through the remaining
     head layers (`GlobalAveragePooling2D`, `Dropout`, `Dense`) with
     `training=False`.
  3. Compute gradients of the target class score with respect to the feature
     map, global-average-pool the gradients across spatial dimensions to
     obtain channel importance weights, take a weighted sum of feature maps,
     apply ReLU, and normalize to [0, 1].
"""

import logging
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def _find_mobilenet_backbone(model):
    """Return the nested MobileNetV2 layer if present, else None."""
    for layer in model.layers:
        if layer.name.lower().startswith("mobilenetv2"):
            return layer
    return None


def _find_last_conv_layer(model):
    """Fallback: return the last 4D convolutional/activation layer in a flat model."""
    for layer in reversed(model.layers):
        output_shape = getattr(layer, "output_shape", None)
        if output_shape is None and hasattr(layer, "output"):
            try:
                output_shape = tuple(layer.output.shape)
            except Exception:
                output_shape = None
        if output_shape is not None and len(output_shape) == 4:
            if "conv" in layer.name.lower() or "relu" in layer.name.lower():
                return layer
    return None


def make_gradcam(
    model,
    img_array: np.ndarray,
    class_index: Optional[int] = None,
) -> tuple[Optional[np.ndarray], Optional[int]]:
    """
    Compute a 2D Grad-CAM heatmap in [0, 1] for `img_array` (shape: (1, H, W, C)).

    Parameters
    ----------
    model : keras.Model
        Loaded Keras classification model.
    img_array : np.ndarray
        Preprocessed input image batch of shape (1, H, W, C).
    class_index : int or None
        Target class index to explain. If None, uses the predicted argmax class.

    Returns
    -------
    (heatmap, used_class_index)
        heatmap : 2D float32 array with values in [0.0, 1.0], or None on failure.
        used_class_index : int class index used, or None on failure.
    """
    try:
        import tensorflow as tf
        from tensorflow import keras

        if model is None or img_array is None:
            return None, None

        img_tensor = tf.convert_to_tensor(img_array, dtype=tf.float32)

        backbone = _find_mobilenet_backbone(model)

        if backbone is not None:
            # Build a sub-model from the MobileNetV2 input to its final conv output.
            target_layer = backbone.get_layer("out_relu")
            feature_extractor = keras.Model(
                inputs=backbone.input,
                outputs=target_layer.output,
            )

            backbone_idx = model.layers.index(backbone)
            pre_layers = model.layers[:backbone_idx]
            post_layers = model.layers[backbone_idx + 1 :]

            with tf.GradientTape() as tape:
                x = img_tensor
                for layer in pre_layers:
                    if isinstance(layer, keras.layers.InputLayer):
                        continue
                    x = layer(x, training=False)

                conv_outputs = feature_extractor(x, training=False)
                tape.watch(conv_outputs)

                preds = conv_outputs
                for layer in post_layers:
                    preds = layer(preds, training=False)

                if class_index is None:
                    used_idx = int(tf.argmax(preds[0]).numpy())
                else:
                    used_idx = int(class_index)

                class_score = preds[:, used_idx]
        else:
            # Fallback for non-nested / synthetic models (e.g. unit tests)
            last_conv = _find_last_conv_layer(model)
            if last_conv is None:
                logger.warning("Grad-CAM: could not find a convolutional layer.")
                return None, None

            conv_idx = model.layers.index(last_conv)
            pre_layers = model.layers[: conv_idx + 1]
            post_layers = model.layers[conv_idx + 1 :]

            with tf.GradientTape() as tape:
                x = img_tensor
                for layer in pre_layers:
                    if isinstance(layer, keras.layers.InputLayer):
                        continue
                    x = layer(x, training=False)

                conv_outputs = x
                tape.watch(conv_outputs)

                preds = conv_outputs
                for layer in post_layers:
                    preds = layer(preds, training=False)

                if class_index is None:
                    used_idx = int(tf.argmax(preds[0]).numpy())
                else:
                    used_idx = int(class_index)

                class_score = preds[:, used_idx]

        grads = tape.gradient(class_score, conv_outputs)
        if grads is None:
            logger.warning("Grad-CAM: gradients were None.")
            return None, None

        # Global-average-pool gradients over batch, height, width -> (channels,)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        # Weight feature maps by channel importance and sum across channels
        conv_map = conv_outputs[0]  # (h, w, channels)
        heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)

        # ReLU and normalize to [0, 1]
        heatmap = tf.maximum(heatmap, 0.0)
        max_val = tf.reduce_max(heatmap)
        if max_val > 0:
            heatmap = heatmap / max_val

        heatmap_np = heatmap.numpy().astype(np.float32)
        heatmap_np = np.clip(heatmap_np, 0.0, 1.0)
        return heatmap_np, used_idx

    except Exception as exc:
        logger.warning("Grad-CAM computation failed: %s", exc)
        return None, None


def render_heatmap_rgb(
    heatmap: np.ndarray,
    target_size: tuple[int, int],
    colormap: int = cv2.COLORMAP_JET,
) -> Optional[np.ndarray]:
    """
    Resize a 2D [0, 1] heatmap to `target_size` (width, height) and apply an
    OpenCV colormap, returning a uint8 RGB image.
    """
    try:
        if heatmap is None:
            return None
        resized = cv2.resize(
            heatmap.astype(np.float32),
            target_size,
            interpolation=cv2.INTER_LINEAR,
        )
        resized = np.clip(resized, 0.0, 1.0)
        heatmap_u8 = np.uint8(255 * resized)
        colored_bgr = cv2.applyColorMap(heatmap_u8, colormap)
        colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
        return colored_rgb
    except Exception as exc:
        logger.warning("Heatmap rendering failed: %s", exc)
        return None


def overlay_heatmap(
    original_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
    colormap: int = cv2.COLORMAP_JET,
) -> Optional[np.ndarray]:
    """
    Blend a 2D [0, 1] Grad-CAM heatmap onto `original_image`.

    Parameters
    ----------
    original_image : np.ndarray
        Original RGB (or RGBA / grayscale) image.
    heatmap : np.ndarray
        2D heatmap with values in [0, 1].
    alpha : float
        Opacity of the heatmap overlay (0.0 to 1.0).
    colormap : int
        OpenCV colormap constant (default cv2.COLORMAP_JET).

    Returns
    -------
    np.ndarray (uint8 RGB) with the same height and width as `original_image`,
    or None on failure.
    """
    try:
        if original_image is None or heatmap is None:
            return None

        img = original_image.copy()
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 4:
            img = img[:, :, :3]

        if img.dtype != np.uint8:
            if img.max() <= 1.0:
                img = np.uint8(255 * np.clip(img, 0.0, 1.0))
            else:
                img = np.uint8(np.clip(img, 0, 255))

        height, width = img.shape[:2]
        colored_rgb = render_heatmap_rgb(heatmap, (width, height), colormap=colormap)
        if colored_rgb is None:
            return None

        alpha_clamped = float(np.clip(alpha, 0.0, 1.0))
        blended = cv2.addWeighted(img, 1.0 - alpha_clamped, colored_rgb, alpha_clamped, 0)
        return blended.astype(np.uint8)
    except Exception as exc:
        logger.warning("Heatmap overlay failed: %s", exc)
        return None
