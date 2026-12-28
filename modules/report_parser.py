
import json
import logging
import os
import re
from typing import Optional

logger = logging.getLogger(__name__)

_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config",
    "reference_ranges.json",
)


def _load_reference_config() -> dict:
    try:
        with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        logger.warning("reference_ranges.json not found at %s", _CONFIG_PATH)
        return {}
    except json.JSONDecodeError as exc:
        logger.warning("Could not parse reference_ranges.json: %s", exc)
        return {}


REFERENCE_CONFIG = _load_reference_config()

TEST_ALIASES: dict[str, list[str]] = {
    key: data.get("aliases", [])
    for key, data in REFERENCE_CONFIG.items()
    if not key.startswith("_")
}

                                                                     
_EXPONENT_UNIT_RE = re.compile(
    r"(?:x|\*|×)?\s*10\s*[\^\*]\s*\d+(?:\s*/\s*[\wμµ]+)?",
    re.IGNORECASE,
)

                                                          
_RANGE_RE = re.compile(
    r"(?P<low>\d[\d,]*\.?\d*)\s*[--]\s*(?P<high>\d[\d,]*\.?\d*)"
)


def _match_alias(line: str, aliases: list[str]) -> Optional[re.Match]:
                                                                           
    sorted_aliases = sorted(aliases, key=len, reverse=True)
    for alias in sorted_aliases:
        if len(alias) <= 2:
                                                             
            if re.search(r"\bn/a\b", line, re.IGNORECASE) and alias.lower() == "na":
                continue
            pattern = r"(?<![A-Za-z0-9/])" + re.escape(alias) + r"(?![A-Za-z0-9/])"
            match = re.search(pattern, line, re.IGNORECASE)
        else:
            pattern = r"\b" + re.escape(alias) + r"\b"
            match = re.search(pattern, line, re.IGNORECASE)
        if match:
            return match
    return None


def find_test_in_line(line: str, aliases: list[str]) -> bool:
    return _match_alias(line, aliases) is not None


def _parse_numeric(raw: Optional[str]) -> Optional[float]:
    if raw is None:
        return None
    cleaned = raw.replace(",", "").strip()
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def parse_lab_results(ocr_text: str) -> list[dict]:
    if not ocr_text or not ocr_text.strip():
        return []

    lines = ocr_text.splitlines()
    results = []
    found_keys: set[str] = set()

    for line_idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue

        for test_key, aliases in TEST_ALIASES.items():
            if test_key in found_keys:
                continue

            match = _match_alias(stripped, aliases)
            if match is None:
                continue

                                                                           
            tail = stripped[match.end():].strip()

                                                                                      
            if not re.search(r"\d", tail) and line_idx + 1 < len(lines):
                next_line = lines[line_idx + 1].strip()
                                                                                
                is_another_test = any(
                    _match_alias(next_line, other_aliases) is not None
                    for other_key, other_aliases in TEST_ALIASES.items()
                    if other_key != test_key
                )
                if not is_another_test:
                    tail = f"{tail} {next_line}".strip()

            value, unit, ref_low, ref_high = _extract_fields(tail)

            display_name = REFERENCE_CONFIG.get(test_key, {}).get(
                "display_name", test_key.replace("_", " ").title()
            )

            results.append(
                {
                    "test_key": test_key,
                    "display_name": display_name,
                    "raw_line": stripped,
                    "value": value,
                    "unit": unit,
                    "ref_low": ref_low,
                    "ref_high": ref_high,
                    "uncertain": value is None,
                }
            )
            found_keys.add(test_key)

    return results


def _extract_fields(
    text: str,
) -> tuple[Optional[float], Optional[str], Optional[float], Optional[float]]:
    value: Optional[float] = None
    unit: Optional[str] = None
    ref_low: Optional[float] = None
    ref_high: Optional[float] = None

    if not text or not text.strip():
        return value, unit, ref_low, ref_high

                                                                          
    exp_unit_match = _EXPONENT_UNIT_RE.search(text)
    cleaned_text = _EXPONENT_UNIT_RE.sub(" __EXP_UNIT__ ", text)

                                                                    
    range_match = _RANGE_RE.search(cleaned_text)
    text_for_value = cleaned_text
    if range_match:
        cand_low = _parse_numeric(range_match.group("low"))
        cand_high = _parse_numeric(range_match.group("high"))
        if cand_low is not None and cand_high is not None and cand_low < cand_high:
            ref_low = cand_low
            ref_high = cand_high
                                                                              
                                             
            text_for_value = (
                cleaned_text[: range_match.start()]
                + " "
                + cleaned_text[range_match.end() :]
            )

                                                            
    val_match = re.search(r"(\d[\d,]*\.?\d*)", text_for_value)
    if val_match:
        value = _parse_numeric(val_match.group(1))
        after_val = text_for_value[val_match.end() :].strip()

        if after_val.startswith("__EXP_UNIT__") and exp_unit_match:
            unit = exp_unit_match.group(0).strip()
        else:
            unit_match = re.match(
                r"^([a-zA-Zμµ/%][a-zA-Z0-9\^/μµ\-\.%]{0,14})", after_val
            )
            if unit_match:
                candidate = unit_match.group(1).strip()
                                                                 
                if candidate.lower() not in ("h", "l", "high", "low", "normal"):
                    unit = candidate

    return value, unit, ref_low, ref_high
