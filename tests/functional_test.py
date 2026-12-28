# -*- coding: utf-8 -*-
"""
Quick functional test for the pure-Python modules (no cv2/tensorflow needed).
Tests: report_parser, reference_comparison, explanation_engine
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ---- Test: report_parser ----
print("=== Report Parser Tests ===")
from modules.report_parser import parse_lab_results, find_test_in_line, _parse_numeric

assert find_test_in_line("Hemoglobin: 12.5 g/dL", ["hemoglobin", "hb"]) is True
assert find_test_in_line("HEMOGLOBIN  13.0", ["hemoglobin"]) is True
assert find_test_in_line("Creatinine 0.9", ["hemoglobin", "hb"]) is False
assert find_test_in_line("", ["hemoglobin"]) is False
assert find_test_in_line("WBC Count: 7.5", ["wbc", "white blood cell"]) is True
assert find_test_in_line("Notes: N/A", ["sodium", "na"]) is False
print("  find_test_in_line (including N/A guard): PASS")

assert _parse_numeric("100") == 100.0
assert abs(_parse_numeric("12.5") - 12.5) < 1e-9
assert _parse_numeric("7,500") == 7500.0
assert _parse_numeric(None) is None
assert _parse_numeric("abc") is None
print("  _parse_numeric: PASS")

test_text = (
    "Hemoglobin  10.8  g/dL  12.0 - 17.5\n"
    "WBC Count: 7.5  x10^3/uL  4.0 - 11.0\n"
    "Platelet Count  420  x10^3/uL  150 - 400\n"
    "Fasting Blood Glucose  95  mg/dL  70 - 100\n"
    "Creatinine  0.9  mg/dL  0.6 - 1.3\n"
)
parsed = parse_lab_results(test_text)
print(f"  Parsed {len(parsed)} results:")
for r in parsed:
    print(f"    {r['display_name']}: value={r['value']} unit={r['unit']} range={r['ref_low']}-{r['ref_high']}")

assert len(parsed) == 5, f"Expected 5 parsed results, got {len(parsed)}"

hb = next(r for r in parsed if r["test_key"] == "hemoglobin")
assert hb["value"] == 10.8
assert hb["ref_low"] == 12.0 and hb["ref_high"] == 17.5, f"Wrong Hb range: {hb['ref_low']}-{hb['ref_high']}"

wbc = next(r for r in parsed if r["test_key"] == "wbc")
assert wbc["value"] == 7.5
assert wbc["ref_low"] == 4.0 and wbc["ref_high"] == 11.0, f"Wrong WBC range: {wbc['ref_low']}-{wbc['ref_high']}"
print("  Multi-line range isolation & exponent unit handling: PASS")

# No duplicates
text_dup = "Hemoglobin 12.5\nHemoglobin 12.5\n"
dup_res = parse_lab_results(text_dup)
hb_entries = [r for r in dup_res if r["test_key"] == "hemoglobin"]
assert len(hb_entries) == 1
print("  Deduplication: PASS")

assert parse_lab_results("") == []
print("  Empty text returns []: PASS")

# ---- Test: reference_comparison ----
print()
print("=== Reference Comparison Tests ===")
from modules.reference_comparison import (
    compare_result, compare_all_results,
    STATUS_WITHIN, STATUS_BELOW, STATUS_ABOVE, STATUS_UNCERTAIN,
)

def make_result(test_key="hemoglobin", display_name="Hemoglobin",
                value=13.0, unit="g/dL", ref_low=12.0, ref_high=17.5, uncertain=False):
    return dict(test_key=test_key, display_name=display_name, value=value,
                unit=unit, ref_low=ref_low, ref_high=ref_high, uncertain=uncertain, raw_line="")

assert compare_result(make_result(value=13.0))["status"] == STATUS_WITHIN
assert compare_result(make_result(value=10.0))["status"] == STATUS_BELOW
assert compare_result(make_result(value=20.0))["status"] == STATUS_ABOVE
assert compare_result(make_result(value=12.0))["status"] == STATUS_WITHIN
assert compare_result(make_result(value=None, uncertain=True))["status"] == STATUS_UNCERTAIN
assert compare_result(make_result(value=13.0, uncertain=True))["status"] == STATUS_UNCERTAIN
print("  Standard range checks: PASS")

fallback_res = compare_result(make_result(ref_low=None, ref_high=None))
assert fallback_res["status"] == STATUS_WITHIN
assert fallback_res["range_source"] == "config_fallback"
print("  Config fallback with compatible unit: PASS")

mismatch_res = compare_result(make_result(test_key="wbc", display_name="WBC Count", value=7500.0, unit="/uL", ref_low=None, ref_high=None))
assert mismatch_res["status"] == STATUS_UNCERTAIN
assert mismatch_res["range_source"] == "unit_mismatch"
print("  Unit mismatch flagged as Uncertain: PASS")

unk_res = compare_result(make_result(test_key="unknown_xyz", ref_low=None, ref_high=None))
assert unk_res["status"] == STATUS_UNCERTAIN
assert unk_res["range_source"] == "unavailable"
print("  Unknown test with no range is Uncertain: PASS")

original = make_result(value=13.0)
original_copy = dict(original)
compare_result(original)
assert all(original[k] == original_copy[k] for k in original_copy)
print("  Input dict not mutated: PASS")

assert compare_all_results([]) == []
print("  Empty list: PASS")

# ---- Test: explanation_engine ----
print()
print("=== Explanation Engine Tests ===")
from modules.explanation_engine import (
    explain_all_lab_results, generate_report_summary, explain_mri_prediction,
)

compared = compare_all_results(parsed)
explanations = explain_all_lab_results(compared)
assert len(explanations) == len(compared)
print(f"  Generated {len(explanations)} explanations: PASS")

summary = generate_report_summary(compared)
assert len(summary) > 20
print("  Summary generation: PASS")

assert "No laboratory" in generate_report_summary([])
print("  Empty input summary: PASS")

mri_exp = explain_mri_prediction("Glioma", 0.92, {"Glioma": 0.92, "Meningioma": 0.04, "No Tumor": 0.03, "Pituitary": 0.01})
assert "92.0%" in mri_exp["confidence_note"]
print("  MRI explanation (high confidence): PASS")

mri_low = explain_mri_prediction("No Tumor", 0.55, {"No Tumor": 0.55, "Glioma": 0.30, "Meningioma": 0.10, "Pituitary": 0.05})
assert "55.0%" in mri_low["confidence_note"]
print("  MRI explanation (low confidence): PASS")

print()
print("ALL TESTS PASSED.")
