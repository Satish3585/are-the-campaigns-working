import unittest

from data import Dataset, JSON_COLUMNS
from evaluation.main import (
    ROOT,
    _finite_number,
    _parse_arrays,
    _quoted_test_cost,
    _validate_comparison,
    _validate_metric_entry,
    _validate_row,
    _validate_status,
)


class EvaluationValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = Dataset.load(ROOT)

    def _row(self, request):
        row = {
            "case_id": request["case_id"],
            "unallocated_budget_usd": request["budget_usd"],
            "rationale": "No supported allocation.",
        }
        row.update({column: "[]" for column in JSON_COLUMNS})
        return row

    def test_valid_empty_plan_passes_row_validation(self):
        request = self.dataset.requests[0]

        self.assertEqual(_validate_row(request, self._row(request), self.dataset), [])

    def test_malformed_allocation_row_returns_controlled_errors(self):
        request = self.dataset.requests[0]
        row = self._row(request)
        row["allocations_json"] = (
            '[{"ad_variant_id":[],"scope":{"scope_id":[]},"allocation_usd":"NaN"}]'
        )

        issues = _validate_row(request, row, self.dataset)

        self.assertTrue(any("allocation_usd must be finite and non-negative" in issue for issue in issues))
        self.assertTrue(any("scope_id" in issue for issue in issues))

    def test_allocation_numbers_must_be_finite_json_numbers(self):
        self.assertTrue(_finite_number(1.25))
        self.assertFalse(_finite_number(float("nan")))
        self.assertFalse(_finite_number(float("inf")))
        self.assertFalse(_finite_number(True))
        self.assertFalse(_finite_number("12"))

    def test_malformed_json_is_reported_without_raising(self):
        issues = []
        arrays = _parse_arrays({"allocations_json": "{"}, issues)

        self.assertEqual(arrays, {})
        self.assertTrue(any("invalid JSON" in issue for issue in issues))

    def test_pending_metric_cannot_contain_a_confirmed_value(self):
        issues = []
        _validate_status(
            {"status": "pending", "value": 4.0},
            "primary",
            issues,
        )

        self.assertTrue(any("pending result with a confirmed value" in issue for issue in issues))

    def test_malformed_object_fields_are_reported_without_raising(self):
        issues = []
        _validate_metric_entry(
            {
                "ad_variant_id": [],
                "scope": {"scope_id": []},
                "spend_usd": float("nan"),
                "qualifying_outcomes": True,
                "eligible": "yes",
                "primary": {"name": [], "unit": None, "status": [], "value": "NaN"},
                "secondary": {"name": "returns", "unit": "percent", "status": {}, "operator": [], "limit": "10", "meets_limit": "yes"},
            },
            0,
            issues,
        )

        self.assertTrue(issues)

    def test_priced_test_includes_two_arms_and_fee_and_checks_budget(self):
        question = "At least $27 of media per arm plus a one-time $6 setup fee."
        self.assertEqual(_quoted_test_cost(question), 60)
        comparison = {
            "status": "proposed",
            "comparison_id": None,
            "arms": ["current", "variant"],
            "varied": ["opening"],
            "held_fixed": ["audience"],
            "decision_rule": "Switch on confirmed improvement.",
            "estimated_cost_usd": 60,
            "available_for_test_usd": 62,
            "fits_budget": True,
        }
        issues = []
        _validate_comparison(
            comparison,
            0,
            {"question": question},
            62,
            issues,
        )

        self.assertEqual(issues, [])

    def test_deadline_unknown_must_be_null_and_ab_structure_is_required(self):
        question = "Assess whether it can meet the review date."
        request = {"question": question, "decision_deadline": "2026-09-26"}
        comparison = {
            "status": "proposed",
            "comparison_id": None,
            "arms": ["current", "variant"],
            "varied": ["opening"],
            "held_fixed": ["audience"],
            "decision_rule": "Switch after both arms settle.",
            "fits_deadline": None,
        }
        issues = []
        _validate_comparison(comparison, 0, request, 10, issues)
        self.assertEqual(issues, [])

        comparison["fits_deadline"] = True
        _validate_comparison(comparison, 0, request, 10, issues)
        self.assertTrue(any("must be null without" in issue for issue in issues))

        comparison["arms"] = ["only one arm"]
        _validate_comparison(comparison, 0, request, 10, issues)
        self.assertTrue(any(".arms must contain at least two" in issue for issue in issues))

    def test_inconsistent_budget_fit_is_rejected(self):
        comparison = {
            "status": "proposed",
            "comparison_id": None,
            "arms": ["current", "variant"],
            "varied": ["opening"],
            "held_fixed": ["audience"],
            "decision_rule": "Switch on confirmed improvement.",
            "estimated_cost_usd": 60,
            "available_for_test_usd": 41,
            "fits_budget": True,
        }
        issues = []
        _validate_comparison(comparison, 0, {"question": ""}, 41, issues)

        self.assertTrue(any("fits_budget does not match" in issue for issue in issues))


if __name__ == "__main__":
    unittest.main()
