# -*- coding: utf-8 -*-
"""
NeuroLens AI — Plain-Language Explanation Engine
==================================================
Converts a list of classified laboratory results into human-readable
explanations suitable for a non-medical audience.

Important constraints:
  - Explanations are educational only.
  - We do not diagnose, recommend medications, or predict conditions.
  - We clearly communicate the source of reference ranges used.
  - Uncertain values are honestly reported as uncertain.
"""

import json
import os
import urllib.error
import urllib.request

from config.settings import PROJECT_ROOT
from modules.reference_comparison import (
    STATUS_ABOVE,
    STATUS_BELOW,
    STATUS_UNCERTAIN,
    STATUS_WITHIN,
)

# Plain-language descriptions for each MRI class.
# Written to be informative without being alarmist.
MRI_CLASS_EXPLANATIONS = {
    "Glioma": (
        "The model predicts that this MRI image may show characteristics "
        "associated with a glioma — a type of tumor that originates in the "
        "glial cells of the brain.  Gliomas vary widely in severity.  "
        "This is a model prediction only and must not be treated as a "
        "medical diagnosis."
    ),
    "Meningioma": (
        "The model predicts that this MRI image may show characteristics "
        "associated with a meningioma — a tumor that grows from the membranes "
        "surrounding the brain and spinal cord.  Meningiomas are often slow-growing "
        "and are frequently benign, but only a qualified radiologist can interpret "
        "an MRI correctly.  This is an educational demonstration, not a diagnosis."
    ),
    "No Tumor": (
        "The model predicts that this MRI image does not show obvious tumor-related "
        "characteristics.  This does not mean the scan is completely normal or that "
        "no health conditions are present.  Only a certified radiologist can provide "
        "a proper interpretation of medical imaging."
    ),
    "Pituitary": (
        "The model predicts that this MRI image may show characteristics "
        "associated with a pituitary tumor — a growth on the pituitary gland at "
        "the base of the brain.  Most pituitary tumors are benign and slow-growing.  "
        "This is a model prediction and must be evaluated by a qualified medical "
        "professional before drawing any conclusions."
    ),
}


def explain_mri_prediction(label: str, confidence: float, all_probs: dict) -> dict:
    """
    Generate an explanation for an MRI classification result.

    Parameters
    ----------
    label      : predicted class label (e.g. 'Glioma')
    confidence : probability for the predicted class (0.0 – 1.0)
    all_probs  : dict of {class_name: probability} for all classes

    Returns
    -------
    dict:
        label_explanation : str  — what this class means
        confidence_note   : str  — interpretation of the confidence score
        disclaimer        : str  — standard educational disclaimer
    """
    label_explanation = MRI_CLASS_EXPLANATIONS.get(
        label,
        "The model returned an unrecognised class label.  "
        "This may indicate a problem with the uploaded image or model."
    )

    # Give the user a plain-language confidence interpretation
    if confidence >= 0.90:
        confidence_note = (
            f"The model assigned a confidence of {confidence:.1%} to this prediction, "
            "which indicates a relatively strong signal in the image.  "
            "Even high-confidence model predictions are not medical facts."
        )
    elif confidence >= 0.70:
        confidence_note = (
            f"The model assigned a confidence of {confidence:.1%} to this prediction.  "
            "This is a moderate confidence level, meaning the model found some "
            "supporting evidence but was not highly certain."
        )
    else:
        confidence_note = (
            f"The model assigned a confidence of {confidence:.1%} to this prediction, "
            "which is relatively low.  The image may be ambiguous, poorly lit, "
            "or not representative of a standard clinical MRI scan.  "
            "This result should be treated with extra caution."
        )

    disclaimer = (
        "IMPORTANT DISCLAIMER: NeuroLens AI is a university educational project.  "
        "It is not a certified medical device and has not been validated for clinical use.  "
        "Never use this tool to make health decisions.  "
        "Always consult a qualified healthcare professional for medical advice."
    )

    return {
        "label_explanation": label_explanation,
        "confidence_note": confidence_note,
        "disclaimer": disclaimer,
    }


def explain_lab_result(result: dict) -> str:
    """
    Generate a one- or two-sentence plain-language explanation for a
    single classified laboratory result.

    Parameters
    ----------
    result : dict — one item from reference_comparison.compare_all_results()

    Returns
    -------
    str — a plain-language explanation of the result
    """
    name = result.get("display_name", "This test")
    value = result.get("value")
    unit = result.get("unit", "")
    low = result.get("effective_low")
    high = result.get("effective_high")
    status = result.get("status", STATUS_UNCERTAIN)
    range_source = result.get("range_source", "unavailable")

    unit_str = f" {unit}" if unit else ""
    value_str = f"{value}{unit_str}" if value is not None else "not readable"

    if status == STATUS_UNCERTAIN:
        if range_source == "unit_mismatch":
            return (
                f"{name}: The extracted value ({value_str}) uses a unit that differs "
                "from the fallback reference configuration, and no reference range was "
                "printed on the report. Marked as uncertain to avoid an invalid comparison."
            )
        if value is not None and range_source == "unavailable":
            return (
                f"{name}: The extracted value is {value_str}, but no reference range "
                "could be found on the report or in configuration. Marked as uncertain."
            )
        return (
            f"{name}: The extracted value ({value_str}) could not be reliably "
            "read from the report. This result is marked as uncertain."
        )

    range_str = ""
    if low is not None and high is not None:
        range_str = f" (reference range: {low}–{high}{unit_str})"

    source_note = ""
    if range_source == "config_fallback":
        source_note = (
            "  Note: the reference range used here comes from our educational "
            "configuration, not from the report itself, because no range was "
            "printed on the uploaded document."
        )

    if status == STATUS_WITHIN:
        explanation = (
            f"{name}: The extracted value of {value_str} falls within the "
            f"reference range{range_str}.{source_note}"
        )
    elif status == STATUS_BELOW:
        explanation = (
            f"{name}: The extracted value of {value_str} is below the lower "
            f"limit of the reference range{range_str}.{source_note}"
        )
    else:  # STATUS_ABOVE
        explanation = (
            f"{name}: The extracted value of {value_str} is above the upper "
            f"limit of the reference range{range_str}.{source_note}"
        )

    return explanation


def explain_all_lab_results(compared_results: list[dict]) -> list[str]:
    """
    Generate plain-language explanations for every laboratory result.

    Returns a list of explanation strings in the same order as the input.
    """
    return [explain_lab_result(r) for r in compared_results]


def generate_report_summary(compared_results: list[dict]) -> str:
    """
    Generate a short summary paragraph describing the overall findings
    across all processed laboratory tests.

    This is intentionally high-level and avoids medical interpretation.
    """
    if not compared_results:
        return (
            "No laboratory values could be recognised in the uploaded document.  "
            "This may be due to low OCR quality, an unsupported report format, "
            "or a document that does not contain standard laboratory results."
        )

    total = len(compared_results)
    within = sum(1 for r in compared_results if r.get("status") == STATUS_WITHIN)
    below = sum(1 for r in compared_results if r.get("status") == STATUS_BELOW)
    above = sum(1 for r in compared_results if r.get("status") == STATUS_ABOVE)
    uncertain = sum(1 for r in compared_results if r.get("status") == STATUS_UNCERTAIN)

    parts = [f"NeuroLens AI processed {total} recognised laboratory test(s) from the uploaded document."]

    if within > 0:
        parts.append(f"{within} value(s) fell within their reference range.")
    if below > 0:
        parts.append(f"{below} value(s) were below their reference range.")
    if above > 0:
        parts.append(f"{above} value(s) were above their reference range.")
    if uncertain > 0:
        parts.append(
            f"{uncertain} value(s) could not be classified due to OCR uncertainty "
            "or missing reference range information."
        )

    parts.append(
        "These findings are based on OCR text extraction and are provided for "
        "educational reference only.  Consult a qualified healthcare provider "
        "to understand your actual laboratory results."
    )

    return "  ".join(parts)


# ---------------------------------------------------------------------------
# Optional Gemini LLM Analysis (uses GEMINI_API_KEY from .env / environment)
# ---------------------------------------------------------------------------

AI_DOCTOR_DISCLAIMER = (
    "**Important Notice:** This is AI-generated educational advice based on "
    "automated OCR extraction and may contain errors or omissions. It is not a "
    "medical diagnosis. Always seek the opinion of a qualified doctor or "
    "healthcare professional before making any health decisions."
)


def _load_env_file() -> None:
    """Load key=value pairs from PROJECT_ROOT/.env without overriding existing env vars."""
    env_path = os.path.join(PROJECT_ROOT, ".env")
    if not os.path.isfile(env_path):
        return
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value
    except OSError:
        return


def get_gemini_api_key() -> str:
    """Return the configured Gemini API key, or an empty string if not set."""
    _load_env_file()
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key == "your_gemini_api_key_here":
        return ""
    return key


def _call_gemini_api(prompt: str) -> dict:
    """
    Send a prompt to the configured Google Gemini model and return a structured
    response dict: {success, analysis, error, model}.
    """
    _load_env_file()
    api_key = get_gemini_api_key()
    model = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite").strip() or "gemini-3.1-flash-lite"

    if not api_key:
        return {
            "success": False,
            "analysis": "",
            "error": (
                "No Gemini API key configured. Add your key to `GEMINI_API_KEY` "
                "in the `.env` file in the project root."
            ),
            "model": model,
        }

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    body = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.3},
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        candidates = data.get("candidates") or []
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        text = "".join(p.get("text", "") for p in parts).strip()
        if not text:
            return {
                "success": False,
                "analysis": "",
                "error": "AI engine returned an empty response.",
                "model": model,
            }
        # Guarantee the required AI/doctor disclaimer is always present at the end.
        if "qualified doctor" not in text.lower() and "opinion of a" not in text.lower():
            text = f"{text}\n\n---\n{AI_DOCTOR_DISCLAIMER}"
        return {"success": True, "analysis": text, "error": None, "model": model}
    except urllib.error.HTTPError as exc:
        if exc.code in (429, 503):
            return {
                "success": False,
                "analysis": "",
                "error": "The AI analysis engine is unavailable right now. Please try again later.",
                "model": model,
            }
        err_body = exc.read().decode("utf-8", errors="ignore")
        return {
            "success": False,
            "analysis": "",
            "error": f"AI API HTTP error ({exc.code}): {err_body[:300]}",
            "model": model,
        }
    except Exception as exc:
        return {
            "success": False,
            "analysis": "",
            "error": f"AI API request failed: {exc}",
            "model": model,
        }


def generate_gemini_report_analysis(compared_results: list[dict]) -> dict:
    """
    Call the Google Gemini REST API to generate a detailed educational analysis
    of the structured laboratory results, including general measures the user
    can consider and a mandatory AI/doctor disclaimer at the end.
    """
    if not compared_results:
        return {
            "success": False,
            "analysis": "",
            "error": "No laboratory results available to send for analysis.",
            "model": os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite"),
        }

    # Send only the structured lab results (no raw personal identifiers).
    structured_payload = [
        {
            "test": r.get("display_name"),
            "value": r.get("value"),
            "unit": r.get("unit"),
            "reference_low": r.get("effective_low"),
            "reference_high": r.get("effective_high"),
            "range_source": r.get("range_source"),
            "status": r.get("status"),
        }
        for r in compared_results
    ]

    prompt = (
        "You are an educational medical report assistant inside NeuroLens AI. "
        "Below is a JSON list of laboratory test results extracted by OCR and "
        "compared against reference ranges.\n\n"
        f"{json.dumps(structured_payload, indent=2)}\n\n"
        "Please write a clear, well-structured, patient-friendly response using "
        "these exact markdown sections:\n"
        "### Detailed Analysis\n"
        "- Explain what each test measures and interpret the observed values "
        "strictly using the provided numbers and reference ranges (do not invent "
        "values or tests that are not in the JSON).\n"
        "- Note any meaningful connections between related tests.\n"
        "- If a value is marked Uncertain, explain that it may be an OCR or "
        "missing-range issue and should be checked against the original report.\n\n"
        "### Suggested Measures & Next Steps\n"
        "- Provide practical, general, non-prescriptive measures the user can "
        "consider (e.g. lifestyle habits, hydration, diet, retesting, verifying "
        "with the original lab sheet) and helpful questions to ask their doctor.\n"
        "- Do NOT diagnose any disease or recommend specific medications or doses.\n\n"
        "### Disclaimer\n"
        "- Always end by clearly stating that this is AI-generated advice and "
        "that the user should always take the opinion of a qualified doctor.\n"
    )
    return _call_gemini_api(prompt)


def generate_gemini_mri_analysis(label: str, confidence: float, all_probs: dict) -> dict:
    """
    Call the Google Gemini REST API to generate a detailed educational explanation
    of a brain MRI classification result, potential issues/considerations, and
    recommended non-prescriptive measures, ending with a mandatory AI/doctor disclaimer.
    """
    if not label or not all_probs:
        return {
            "success": False,
            "analysis": "",
            "error": "No MRI classification result available for analysis.",
            "model": os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite"),
        }

    payload = {
        "predicted_category": label,
        "confidence_percent": round(confidence * 100, 1),
        "class_probabilities_percent": {
            cls: round(prob * 100, 1)
            for cls, prob in sorted(all_probs.items(), key=lambda x: -x[1])
        },
    }

    prompt = (
        "You are an educational medical imaging assistant inside NeuroLens AI. "
        "Below is the JSON output from a 4-class brain MRI convolutional neural network "
        "(classes: Glioma, Meningioma, No Tumor, Pituitary).\n\n"
        f"{json.dumps(payload, indent=2)}\n\n"
        "Please write a clear, empathetic, well-structured educational explanation "
        "using these exact markdown sections:\n"
        "### Detailed Explanation\n"
        "- Explain what the predicted category means in plain language.\n"
        "- Interpret the confidence score and probability distribution strictly using "
        "the numbers provided (note if secondary classes also have meaningful probability).\n\n"
        "### Potential Issues & Clinical Context\n"
        "- Briefly describe common symptoms or clinical considerations generally "
        "associated with this category (or, for 'No Tumor', why a negative CNN screen "
        "does not rule out all neurological conditions).\n"
        "- Do NOT claim this specific scan is a confirmed diagnosis.\n\n"
        "### Recommended Measures & Next Steps\n"
        "- Provide practical, non-prescriptive next steps (e.g., consulting a neurologist "
        "or radiologist, bringing original DICOM/MRI files, keeping a symptom log, "
        "and specific questions to ask their doctor).\n"
        "- Do NOT prescribe medications or treatments.\n\n"
        "### Disclaimer\n"
        "- Always end by clearly stating that this is AI-generated educational advice "
        "from an experimental student model and that the user must always take the "
        "opinion of a qualified doctor.\n"
    )
    return _call_gemini_api(prompt)
