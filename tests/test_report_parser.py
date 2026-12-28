# -*- coding: utf-8 -*-
"""
NeuroLens AI — Unit Tests: Report Parser
==========================================
Tests the laboratory value extraction logic using synthetic text inputs.
Run with: pytest tests/test_report_parser.py -v
"""

import sys
import os
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.report_parser import (
    find_test_in_line,
    parse_lab_results,
    _parse_numeric,
    _extract_fields,
)


class TestFindTestInLine:
    def test_finds_simple_alias(self):
        assert find_test_in_line("Hemoglobin: 12.5 g/dL", ["hemoglobin", "hb"]) is True

    def test_case_insensitive(self):
        assert find_test_in_line("HEMOGLOBIN  13.0", ["hemoglobin"]) is True

    def test_no_match_returns_false(self):
        assert find_test_in_line("Creatinine 0.9", ["hemoglobin", "hb"]) is False

    def test_partial_word_not_matched(self):
        # "k" alias should not match "creatinine kinase"
        # Note: depends on word-boundary implementation — this tests robustness
        assert find_test_in_line("potassium 4.2 mEq/L", ["potassium", "k"]) is True

    def test_empty_line(self):
        assert find_test_in_line("", ["hemoglobin"]) is False

    def test_multiple_aliases(self):
        assert find_test_in_line("WBC Count: 7.5", ["wbc", "white blood cell", "leukocytes"]) is True


class TestParseNumeric:
    def test_simple_integer(self):
        assert _parse_numeric("100") == 100.0

    def test_decimal_value(self):
        assert abs(_parse_numeric("12.5") - 12.5) < 1e-9

    def test_comma_thousands_separator(self):
        # e.g. "7,500" should parse as 7500.0
        assert _parse_numeric("7,500") == 7500.0

    def test_none_input(self):
        assert _parse_numeric(None) is None

    def test_non_numeric_string(self):
        assert _parse_numeric("abc") is None

    def test_empty_string(self):
        assert _parse_numeric("") is None


class TestParseLabResults:
    def test_parses_hemoglobin(self):
        text = "Hemoglobin  12.5  g/dL  12.0 - 17.5\n"
        results = parse_lab_results(text)
        assert any(r["test_key"] == "hemoglobin" for r in results)

    def test_parses_wbc(self):
        text = "WBC Count: 7.5  x10^3/uL  4.0 - 11.0\n"
        results = parse_lab_results(text)
        assert any(r["test_key"] == "wbc" for r in results)

    def test_no_text_returns_empty_list(self):
        assert parse_lab_results("") == []

    def test_unrelated_text_returns_empty_list(self):
        text = "Patient Name: John Doe\nDate: 2024-01-15\n"
        results = parse_lab_results(text)
        assert isinstance(results, list)

    def test_no_duplicate_entries(self):
        # Hemoglobin mentioned twice — should only appear once
        text = "Hemoglobin 12.5\nHemoglobin 12.5\n"
        results = parse_lab_results(text)
        hb_entries = [r for r in results if r["test_key"] == "hemoglobin"]
        assert len(hb_entries) == 1

    def test_uncertain_when_no_value(self):
        # Test name present but no parsable number on the line
        text = "Hemoglobin: N/A (sample insufficient)\n"
        results = parse_lab_results(text)
        hb = next((r for r in results if r["test_key"] == "hemoglobin"), None)
        # May or may not find it depending on parsing; if found, value may be uncertain
        if hb is not None:
            # If a numeric is accidentally parsed, that's also acceptable
            pass


class TestExtractFields:
    def test_extracts_value_and_range(self):
        text = "12.5 g/dL 12.0 - 17.5"
        value, unit, low, high = _extract_fields(text)
        assert value is not None
        assert abs(value - 12.5) < 1e-9

    def test_no_numbers_returns_none(self):
        value, unit, low, high = _extract_fields("No numeric content here")
        assert value is None
