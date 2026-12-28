# -*- coding: utf-8 -*-
"""
NeuroLens AI — LLM Explainer for MRI Results
============================================
Provides `explain_mri_result()` which calls the Google Gemini REST API using
only structured classification output (never raw MRI images), with an 8-second
timeout, transient retry, rate-limit handling, and an automatic local
rule-based fallback.
"""

import json
import os
import urllib.error
import urllib.request
from typing import Optional

from modules.explanation_engine import (
    AI_DOCTOR_DISCLAIMER,
    _load_env_file,
    explain_mri_prediction,
    get_gemini_api_key,
)


def _local_mri_fallback(
    predicted_class: str,
    confidence: float,
    probabilities: dict,
) -> str:
    """
    Generate a concise, non-diagnostic 3-4 sentence local explanation when
    no Gemini API key is configured or the API call fails / hits a rate limit.
    """
    base = explain_mri_prediction(predicted_class, confidence, probabilities)
    sorted_probs = sorted(probabilities.items(), key=lambda x: -x[1])
    runner_up_note = ""
    if len(sorted_probs) >= 2:
        sec_cls, sec_prob = sorted_probs[1]
        if sec_prob >= 0.15:
            runner_up_note = (
                f" The model also assigned {sec_prob * 100:.1f}% probability to {sec_cls}, "
                "which can share overlapping visual features on MRI slices."
            )

    return (
        f"{base['label_explanation']} "
        f"The model reported {confidence * 100:.1f}% confidence for {predicted_class}.{runner_up_note} "
        "Please consult a qualified radiologist or neurologist to interpret your actual scan, "
        "and remember that this is an educational AI demonstration, not a medical diagnosis."
    )


def explain_mri_result(
    predicted_class: str,
    confidence: float,
    probabilities: dict,
    api_key: Optional[str] = None,
) -> dict:
    """
    Generate a plain-language, non-diagnostic explanation for an MRI prediction.

    Parameters
    ----------
    predicted_class : str
        Top predicted class label (e.g. 'Meningioma').
    confidence : float
        Top confidence in [0.0, 1.0] (or percentage > 1.0, handled gracefully).
    probabilities : dict
        Mapping of {class_name: probability}.
    api_key : str or None
        Optional Gemini API key. If None, falls back to environment / .env.

    Returns
    -------
    dict with keys:
        text   : str — explanation text (Gemini or local fallback)
        source : str — 'gemini' or 'local'
        error  : str | None — friendly error message if Gemini failed/rate-limited
    """
    conf_pct = round(confidence * 100, 1) if confidence <= 1.0 else round(confidence, 1)
    conf_norm = confidence if confidence <= 1.0 else confidence / 100.0
    probs_pct = {
        cls: round((p * 100 if p <= 1.0 else p), 1)
        for cls, p in sorted(probabilities.items(), key=lambda x: -x[1])
    }

    _load_env_file()
    resolved_key = (api_key or "").strip() or get_gemini_api_key()
    model = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite").strip() or "gemini-3.1-flash-lite"

    if not resolved_key:
        return {
            "text": _local_mri_fallback(predicted_class, conf_norm, probabilities),
            "source": "local",
            "error": None,
        }

    payload = {
        "predicted_class": predicted_class,
        "confidence": conf_pct,
        "probabilities": probs_pct,
        "is_uncertain": conf_norm < 0.60,
    }

    system_instruction = (
        "You are an educational medical imaging assistant inside NeuroLens AI. "
        "Strictly forbid diagnostic language (never say 'you have', 'this means you have', "
        "or confirm a diagnosis) and forbid prescribing medications or treatments. "
        "Do not use em-dashes or en-dashes in your response; use commas, colons, or regular hyphens instead. "
        "Write a comprehensive, detailed, patient-friendly analysis organized into clear markdown sections:\n"
        "### Detailed Model Findings\n"
        "- Explain what the predicted category generally means in plain, accessible terms.\n"
        "- Thoroughly interpret the confidence score and the full class probability distribution "
        "(explain what secondary probabilities mean if any other class has notable signal).\n\n"
        "### Potential Issues & Clinical Context\n"
        "- Describe common symptoms, anatomical context, or clinical considerations typically associated "
        "with this finding (or, for 'No Tumor', explain why a negative model screen does not rule out "
        "all neurological conditions).\n\n"
        "### Immediate Measures & Next Steps\n"
        "- Provide practical, immediate, non-prescriptive measures the user can take right now: "
        "scheduling a review with a qualified radiologist or neurologist, keeping the original MRI/DICOM "
        "files ready, tracking any symptoms (headaches, vision changes, dizziness, etc.) in a log, "
        "and specific questions to ask their doctor.\n\n"
        "### Disclaimer\n"
        "- Always end by clearly stating that this is AI-generated educational advice and that the user "
        "must always take the opinion of a qualified doctor."
    )

    user_prompt = (
        f"Structured MRI classification output:\n{json.dumps(payload, indent=2)}\n\n"
        "Generate a thorough, well-structured analysis covering model findings, potential issues, "
        "and immediate measures following all safety rules."
    )

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={resolved_key}"
    )
    body = json.dumps(
        {
            "system_instruction": {"parts": [{"text": system_instruction}]},
            "contents": [{"parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": 0.3},
        }
    ).encode("utf-8")

    last_error = None
    for attempt in range(2):
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            candidates = data.get("candidates") or []
            parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
            text = "".join(p.get("text", "") for p in parts).strip()
            if text:
                if "radiologist" not in text.lower() and "doctor" not in text.lower():
                    text = f"{text}\n\n{AI_DOCTOR_DISCLAIMER}"
                return {"text": text, "source": "gemini", "error": None}
            last_error = "The AI analysis engine returned an empty response."
            break
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 503):
                last_error = "The AI analysis engine is unavailable right now. Please try again later."
            else:
                last_error = f"AI API HTTP error ({exc.code})."
            break
        except Exception:
            last_error = "The AI analysis engine is unavailable right now. Please try again later."
            if attempt == 0:
                continue

    return {
        "text": _local_mri_fallback(predicted_class, conf_norm, probabilities),
        "source": "local",
        "error": last_error,
    }
