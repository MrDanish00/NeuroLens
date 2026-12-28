# -*- coding: utf-8 -*-
"""
NeuroLens AI — OCR Module (Report Text Extraction)
====================================================
Converts an uploaded image or PDF into plain text using Tesseract OCR
via pytesseract (and embedded PDF text extraction when available).
"""

import io
import logging
import os
import shutil

import numpy as np
from PIL import Image

from config.settings import TESSERACT_PSM
from modules.image_preprocessing import load_image_from_bytes, preprocess_for_ocr

logger = logging.getLogger(__name__)


def _configure_tesseract(pytesseract_mod) -> bool:
    """
    Ensure pytesseract can locate the Tesseract executable.
    Checks PATH first, then common Windows installation directories.
    """
    if shutil.which("tesseract"):
        return True

    common_windows_paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    for candidate in common_windows_paths:
        if os.path.isfile(candidate):
            pytesseract_mod.pytesseract.tesseract_cmd = candidate
            return True

    return False


def _run_tesseract(
    preprocessed_image: np.ndarray, psm: int = TESSERACT_PSM
) -> tuple[str, float | None, str | None]:
    """
    Run Tesseract OCR on a preprocessed (grayscale/binary) NumPy image.

    Returns (extracted_text, avg_confidence_pct_or_none, error_message_or_none).
    """
    try:
        import pytesseract
    except ImportError:
        msg = "pytesseract is not installed. Install it with: pip install pytesseract"
        logger.error(msg)
        return "", None, msg

    if not _configure_tesseract(pytesseract):
        msg = (
            "Tesseract OCR executable was not found on PATH or in standard "
            "Program Files directories. Please install Tesseract OCR."
        )
        logger.error(msg)
        return "", None, msg

    try:
        pil_img = Image.fromarray(preprocessed_image)
        config = f"--psm {psm}"
        text = pytesseract.image_to_string(pil_img, config=config)
        data = pytesseract.image_to_data(
            pil_img, config=config, output_type=pytesseract.Output.DICT
        )
        confs = [
            float(c) for c in data.get("conf", []) if str(c).lstrip("-").isdigit() and float(c) >= 0
        ]
        avg_conf = round(sum(confs) / len(confs), 1) if confs else None
        return text, avg_conf, None
    except Exception as exc:
        logger.warning("Tesseract OCR failed: %s", exc)
        return "", None, f"Tesseract OCR failed: {exc}"


def extract_text_from_image_bytes(file_bytes: bytes) -> dict:
    """Extract text from an image file (JPG, PNG, etc.) provided as bytes."""
    result = {"success": False, "text": "", "confidence": None, "error": None, "source_type": "image"}

    image = load_image_from_bytes(file_bytes)
    if image is None:
        result["error"] = "Could not decode the uploaded image file."
        return result

    preprocessed = preprocess_for_ocr(image)
    text, conf, err = _run_tesseract(preprocessed)
    if err is not None:
        result["error"] = err
        return result

    result["success"] = True
    result["text"] = text
    result["confidence"] = conf
    return result


def _try_extract_selectable_pdf_text(file_bytes: bytes) -> tuple[str, int] | None:
    """
    If pypdf is available and the PDF contains embedded selectable text,
    extract it directly without needing Poppler or OCR.
    """
    try:
        from pypdf import PdfReader
    except ImportError:
        return None

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        pages_text = []
        for idx, page in enumerate(reader.pages, start=1):
            txt = (page.extract_text() or "").strip()
            if txt:
                pages_text.append(f"--- Page {idx} ---\n{txt}")
        if pages_text:
            return "\n\n".join(pages_text), len(reader.pages)
    except Exception as exc:
        logger.debug("Selectable PDF text extraction skipped: %s", exc)
    return None


def extract_text_from_pdf_bytes(file_bytes: bytes) -> dict:
    """
    Extract text from a PDF file provided as bytes.
    Tries embedded selectable text first (if pypdf is installed), then
    falls back to rendering pages via pdf2image and running Tesseract OCR.
    """
    result = {
        "success": False,
        "text": "",
        "pages": 0,
        "confidence": None,
        "error": None,
        "source_type": "pdf",
    }

    selectable = _try_extract_selectable_pdf_text(file_bytes)
    if selectable is not None:
        text, num_pages = selectable
        result["success"] = True
        result["text"] = text
        result["pages"] = num_pages
        result["confidence"] = 100.0
        return result

    try:
        from pdf2image import convert_from_bytes
    except ImportError:
        result["error"] = (
            "pdf2image is not installed. Install it with: pip install pdf2image "
            "and ensure Poppler is installed."
        )
        return result

    try:
        pages = convert_from_bytes(file_bytes, dpi=200)
    except Exception as exc:
        result["error"] = (
            f"Could not convert PDF to images: {exc}. "
            "Ensure Poppler is installed and added to PATH."
        )
        return result

    all_text_parts = []
    page_confs = []
    for page_num, pil_page in enumerate(pages, start=1):
        page_array = np.array(pil_page.convert("RGB"))
        preprocessed = preprocess_for_ocr(page_array)
        page_text, page_conf, err = _run_tesseract(preprocessed)
        if err is not None:
            result["error"] = err
            return result
        all_text_parts.append(f"--- Page {page_num} ---\n{page_text}")
        if page_conf is not None:
            page_confs.append(page_conf)

    result["success"] = True
    result["text"] = "\n\n".join(all_text_parts)
    result["pages"] = len(pages)
    result["confidence"] = round(sum(page_confs) / len(page_confs), 1) if page_confs else None
    return result


def extract_text_from_upload(file_bytes: bytes, file_extension: str) -> dict:
    """Dispatch OCR processing based on the uploaded file extension."""
    ext = file_extension.lower().strip(".")

    if ext == "pdf":
        return extract_text_from_pdf_bytes(file_bytes)
    elif ext in ("jpg", "jpeg", "png", "bmp", "tiff"):
        return extract_text_from_image_bytes(file_bytes)
    else:
        return {
            "success": False,
            "text": "",
            "error": f"Unsupported file type: '{ext}'. Upload a JPG, PNG, or PDF.",
            "source_type": "unknown",
        }
