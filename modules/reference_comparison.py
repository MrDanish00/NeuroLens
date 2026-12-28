# -*- coding: utf-8 -*-
"""
NeuroLens AI — Reference Range Comparison Engine
==================================================
Compares each extracted laboratory value against its reference range
and returns a classification:
  - Within Range
  - Below Range
  - Above Range
  - Uncertain

Design principles:
  - Prefer the reference range printed on the report over our fallback
    configuration values.
  - Never silently substitute a fallback range; always flag when we
    are doing so so the user knows the source of the range.
  - Never compare values across incompatible units without a validated
    conversion. If units differ from the fallback range, mark Uncertain.
"""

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

try:
    with open(_CONFIG_PATH, "r", encoding="utf-8") as _f:
        _REF_CONFIG: dict = json.load(_f)
except Exception:
    _REF_CONFIG = {}

STATUS_WITHIN = "Within Range"
STATUS_BELOW = "Below Range"
STATUS_ABOVE = "Above Range"
STATUS_UNCERTAIN = "Uncertain"


def _normalize_unit(unit: Optional[str]) -> str:
    """Normalize common equivalent unit notations for safe comparison."""
    if not unit:
        return ""
    u = unit.lower().strip()
    u = u.replace("µ", "u").replace("μ", "u")
    u = re.sub(r"^(x|\*|×)\s*", "", u)
    u = u.replace(" ", "")
    return u


def _units_compatible(report_unit: Optional[str], config_unit: Optional[str]) -> bool:
    """
    Check whether an extracted unit is compatible with a fallback unit.
    If the report did not extract any unit, we allow fallback comparison
    with a warning flag; if it did extract a unit, it must match.
    """
    if not report_unit or not config_unit:
        return True
    return _normalize_unit(report_unit) == _normalize_unit(config_unit)


def compare_result(parsed_result: dict) -> dict:
    """
    Classify a single parsed laboratory result against its reference range.

    Returns a copy of `parsed_result` with `status`, `range_source`,
    `effective_low`, and `effective_high`.
    """
    result = dict(parsed_result)

    if result.get("uncertain") or result.get("value") is None:
        result.update(
            {
                "status": STATUS_UNCERTAIN,
                "range_source": "unavailable",
                "effective_low": None,
                "effective_high": None,
            }
        )
        return result

    value: float = result["value"]
    ref_low: Optional[float] = result.get("ref_low")
    ref_high: Optional[float] = result.get("ref_high")
    range_source = "report"

    if ref_low is None or ref_high is None:
        test_key = result.get("test_key", "")
        fallback = _REF_CONFIG.get(test_key, {})
        fallback_low = fallback.get("low")
        fallback_high = fallback.get("high")
        fallback_unit = fallback.get("unit")

        if fallback_low is not None and fallback_high is not None:
            if not _units_compatible(result.get("unit"), fallback_unit):
                logger.warning(
                    "Unit mismatch for %s: report unit '%s' vs fallback '%s'",
                    test_key,
                    result.get("unit"),
                    fallback_unit,
                )
                result.update(
                    {
                        "status": STATUS_UNCERTAIN,
                        "range_source": "unit_mismatch",
                        "effective_low": None,
                        "effective_high": None,
                    }
                )
                return result

            ref_low = fallback_low
            ref_high = fallback_high
            range_source = "config_fallback"
            logger.info(
                "Using config fallback range for %s: %s - %s",
                test_key,
                ref_low,
                ref_high,
            )
        else:
            result.update(
                {
                    "status": STATUS_UNCERTAIN,
                    "range_source": "unavailable",
                    "effective_low": None,
                    "effective_high": None,
                }
            )
            return result

    if value < ref_low:
        status = STATUS_BELOW
    elif value > ref_high:
        status = STATUS_ABOVE
    else:
        status = STATUS_WITHIN

    result.update(
        {
            "status": status,
            "range_source": range_source,
            "effective_low": ref_low,
            "effective_high": ref_high,
        }
    )
    return result


def compare_all_results(parsed_results: list[dict]) -> list[dict]:
    """Apply compare_result to every item in a list of parsed results."""
    return [compare_result(r) for r in parsed_results]
