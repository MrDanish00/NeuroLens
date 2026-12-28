
import logging
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


BACKBONE_TARGET_LAYERS = {
    "mobilenetv2": "out_relu",
    "efficientnetb0": "top_activation",
    "resnet50": "conv5_block3_out",
    "densenet121": "relu",
}


def _find_nested_backbone(model):
    for layer in model.layers:
        lname = layer.name.lower()
        for prefix, target_name in BACKBONE_TARGET_LAYERS.items():
            if lname.startswith(prefix):
                return layer, target_name
    return None, None


def _find_last_conv_layer(model):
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
    try:
        import tensorflow as tf
        from tensorflow import keras

        if model is None or img_array is None:
            return None, None

        img_tensor = tf.convert_to_tensor(img_array, dtype=tf.float32)

        backbone, target_layer_name = _find_nested_backbone(model)

        if backbone is not None:
                                                                                        
            target_layer = backbone.get_layer(target_layer_name)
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

                                                                                
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

                                                                           
        conv_map = conv_outputs[0]                    
        heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)

                                      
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
