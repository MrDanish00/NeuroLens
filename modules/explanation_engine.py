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
