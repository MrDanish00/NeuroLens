# -*- coding: utf-8 -*-
"""
Unit tests for modules/gradcam.py using a tiny synthetic Keras model.
Does not require the trained .keras file on disk.
"""

import numpy as np
import pytest

from modules.gradcam import make_gradcam, overlay_heatmap


def _build_tiny_model(num_classes: int = 4):
    """Build a minimal CNN with a nested conv sub-model for testing Grad-CAM."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    tf.random.set_seed(42)

    # Nested backbone ending with an 'out_relu' layer (mirrors MobileNetV2 structure)
    bb_in = keras.Input(shape=(32, 32, 3))
    x = layers.Conv2D(8, (3, 3), padding="same")(bb_in)
    x = layers.ReLU(name="out_relu")(x)
    backbone = keras.Model(bb_in, x, name="mobilenetv2_synthetic")

    inputs = keras.Input(shape=(32, 32, 3))
    y = layers.Rescaling(scale=2.0, offset=-1.0)(inputs)
    y = backbone(y, training=False)
    y = layers.GlobalAveragePooling2D()(y)
    outputs = layers.Dense(num_classes, activation="softmax")(y)
    return keras.Model(inputs, outputs)


class TestGradCam:
    def test_heatmap_shape_and_range(self):
        model = _build_tiny_model()
        img = np.random.rand(1, 32, 32, 3).astype(np.float32)

        heatmap, used_idx = make_gradcam(model, img)

        assert heatmap is not None
        assert heatmap.ndim == 2
        assert float(heatmap.min()) >= 0.0
        assert float(heatmap.max()) <= 1.0
        assert isinstance(used_idx, int)
        assert 0 <= used_idx < 4

    def test_explicit_class_index(self):
        model = _build_tiny_model()
        img = np.random.rand(1, 32, 32, 3).astype(np.float32)

        heatmap, used_idx = make_gradcam(model, img, class_index=2)

        assert heatmap is not None
        assert used_idx == 2
        assert heatmap.ndim == 2

    def test_overlay_output_shape_and_dtype(self):
        orig = np.random.randint(0, 256, size=(64, 80, 3), dtype=np.uint8)
        heatmap = np.random.rand(7, 7).astype(np.float32)

        overlaid = overlay_heatmap(orig, heatmap, alpha=0.4)

        assert overlaid is not None
        assert overlaid.shape == (64, 80, 3)
        assert overlaid.dtype == np.uint8

    def test_invalid_inputs_return_none_safely(self):
        heatmap, idx = make_gradcam(None, None)
        assert heatmap is None
        assert idx is None
        assert overlay_heatmap(None, None) is None
