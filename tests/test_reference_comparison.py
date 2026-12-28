# -*- coding: utf-8 -*-
"""
NeuroLens AI — Unit Tests: Reference Range Comparison
=======================================================
Tests the comparison logic with synthetic parsed results.
Run with: pytest tests/test_reference_comparison.py -v
"""

import sys
import os
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.reference_comparison import (
    compare_result,
    compare_all_results,
    STATUS_ABOVE,
    STATUS_BELOW,
    STATUS_UNCERTAIN,
    STATUS_WITHIN,
)


def _make_result(
    test_key="hemoglobin",
    display_name="Hemoglobin",
    value=13.0,
    unit="g/dL",
    ref_low=12.0,
    ref_high=17.5,
    uncertain=False,
):
    """Helper: create a minimal parsed result dict."""
    return {
        "test_key": test_key,
        "display_name": display_name,
        "value": value,
        "unit": unit,
        "ref_low": ref_low,
        "ref_high": ref_high,
        "uncertain": uncertain,
        "raw_line": "",
    }


class TestCompareResult:
    def test_within_range(self):
        r = compare_result(_make_result(value=13.0, ref_low=12.0, ref_high=17.5))
        assert r["status"] == STATUS_WITHIN

    def test_below_range(self):
        r = compare_result(_make_result(value=10.0, ref_low=12.0, ref_high=17.5))
        assert r["status"] == STATUS_BELOW

    def test_above_range(self):
        r = compare_result(_make_result(value=20.0, ref_low=12.0, ref_high=17.5))
        assert r["status"] == STATUS_ABOVE

    def test_exactly_at_lower_bound_is_within(self):
        r = compare_result(_make_result(value=12.0, ref_low=12.0, ref_high=17.5))
        assert r["status"] == STATUS_WITHIN

    def test_exactly_at_upper_bound_is_within(self):
        r = compare_result(_make_result(value=17.5, ref_low=12.0, ref_high=17.5))
        assert r["status"] == STATUS_WITHIN

    def test_uncertain_when_value_is_none(self):
        result = _make_result(value=None, uncertain=True)
        r = compare_result(result)
        assert r["status"] == STATUS_UNCERTAIN

    def test_uncertain_flag_takes_priority(self):
        result = _make_result(value=13.0, uncertain=True)
        r = compare_result(result)
        assert r["status"] == STATUS_UNCERTAIN

    def test_uses_config_fallback_when_no_report_range(self):
        # Hemoglobin is in our config — fallback should kick in
        result = _make_result(ref_low=None, ref_high=None)
        r = compare_result(result)
        # Should not be uncertain because fallback exists
        assert r["status"] in (STATUS_WITHIN, STATUS_BELOW, STATUS_ABOVE)
        assert r["range_source"] == "config_fallback"

    def test_uncertain_when_no_range_anywhere(self):
        result = _make_result(
            test_key="unknown_test_xyz",
            ref_low=None,
            ref_high=None,
        )
        r = compare_result(result)
        assert r["status"] == STATUS_UNCERTAIN
        assert r["range_source"] == "unavailable"

    def test_does_not_mutate_input(self):
        original = _make_result(value=13.0)
        original_copy = dict(original)
        compare_result(original)
        for key in original_copy:
            assert original[key] == original_copy[key]


class TestCompareAllResults:
    def test_returns_list_of_same_length(self):
        results = [_make_result(value=v) for v in [10.0, 13.0, 20.0]]
        compared = compare_all_results(results)
        assert len(compared) == len(results)

    def test_all_items_have_status(self):
        results = [_make_result()]
        compared = compare_all_results(results)
        assert all("status" in r for r in compared)

    def test_empty_list(self):
        assert compare_all_results([]) == []
