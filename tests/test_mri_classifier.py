# -*- coding: utf-8 -*-
"""
NeuroLens AI — Unit Tests: MRI Classifier Helpers
===================================================
Tests preprocessing and helper functions without requiring a trained model.
Run with: pytest tests/test_mri_classifier.py -v
"""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.image_preprocessing import (
    normalize_image,
    resize_image,
    preprocess_for_inference,
)
from modules.mri_classifier import is_model_available
from config.settings import MRI_IMAGE_SIZE


class TestNormalization:
    def test_normalize_converts_to_float32(self):
        img = np.ones((64, 64, 3), dtype=np.uint8) * 128
        normalized = normalize_image(img)
        assert normalized.dtype == np.float32

    def test_normalize_range(self):
        img = np.full((10, 10, 3), 255, dtype=np.uint8)
        normalized = normalize_image(img)
        assert normalized.max() <= 1.0
        assert normalized.min() >= 0.0

    def test_normalize_zero_image(self):
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        normalized = normalize_image(img)
        assert np.all(normalized == 0.0)

    def test_normalize_max_pixel(self):
        img = np.full((5, 5, 3), 255, dtype=np.uint8)
        normalized = normalize_image(img)
        assert abs(normalized.max() - 1.0) < 1e-6


class TestResize:
    def test_resize_output_shape(self):
        img = np.random.randint(0, 255, (100, 150, 3), dtype=np.uint8)
        resized = resize_image(img, target_size=(224, 224))
        assert resized.shape == (224, 224, 3)

    def test_resize_to_model_size(self):
        img = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
        resized = resize_image(img, target_size=MRI_IMAGE_SIZE)
        h, w = MRI_IMAGE_SIZE
        assert resized.shape == (h, w, 3)


class TestPreprocessForInference:
    def test_valid_image_adds_batch_dim(self):
        img = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        result = preprocess_for_inference(img)
        assert result is not None
        assert result.ndim == 4  # (1, H, W, C)
        assert result.shape[0] == 1

    def test_none_input_returns_none(self):
        result = preprocess_for_inference(None)
        assert result is None

    def test_rgba_image_is_handled(self):
        img = np.random.randint(0, 255, (100, 100, 4), dtype=np.uint8)
        result = preprocess_for_inference(img)
        assert result is not None
        assert result.shape[-1] == 3  # alpha stripped

    def test_output_dtype_is_float32(self):
        img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        result = preprocess_for_inference(img)
        assert result.dtype == np.float32


class TestModelAvailability:
    def test_returns_bool(self):
        result = is_model_available()
        assert isinstance(result, bool)
