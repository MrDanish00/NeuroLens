# -*- coding: utf-8 -*-
"""
Unit tests for modules/llm_explainer.py (fallback path only; no real API key needed).
"""

import io
import urllib.error
from unittest.mock import patch

from modules.llm_explainer import explain_mri_result


SAMPLE_PROBS = {
    "Meningioma": 0.598,
    "Glioma": 0.226,
    "No Tumor": 0.092,
    "Pituitary": 0.084,
}


class TestLlmExplainerFallback:
    def test_no_api_key_uses_local_fallback(self, monkeypatch):
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with patch("modules.llm_explainer.get_gemini_api_key", return_value=""):
            res = explain_mri_result("Meningioma", 0.598, SAMPLE_PROBS, api_key=None)

        assert res["source"] == "local"
        assert res["error"] is None
        assert "Meningioma" in res["text"]
        assert "59.8%" in res["text"]
        assert "radiologist" in res["text"].lower()

    def test_rate_limit_429_falls_back_gracefully(self):
        err = urllib.error.HTTPError(
            url="https://example.com",
            code=429,
            msg="Too Many Requests",
            hdrs=None,
            fp=io.BytesIO(b"quota exceeded"),
        )
        with patch("urllib.request.urlopen", side_effect=err):
            res = explain_mri_result("Meningioma", 0.598, SAMPLE_PROBS, api_key="fake-key")

        assert res["source"] == "local"
        assert res["error"] == "The AI analysis engine is unavailable right now. Please try again later."
        assert "Meningioma" in res["text"]
        assert "radiologist" in res["text"].lower()

    def test_network_error_falls_back_gracefully(self):
        with patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
            res = explain_mri_result("No Tumor", 0.938, {"No Tumor": 0.938, "Glioma": 0.062}, api_key="fake-key")

        assert res["source"] == "local"
        assert res["error"] == "The AI analysis engine is unavailable right now. Please try again later."
        assert "93.8%" in res["text"]
