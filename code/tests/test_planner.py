import unittest

from planner import _proposed_comparisons


def _context(question, decision_deadline="2026-09-26"):
    candidate = {
        "scope": {
            "scope_id": "scope-example",
            "region": "California",
            "country": "US",
            "platform": "Facebook",
            "channel": "facebook_feed",
        },
        "ad": {"ad_id": "ad-example"},
    }
    return {
        "request": {
            "question": question,
            "objective": "cost_per_outcome",
            "secondary_metric": "return_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": "10",
            "decision_deadline": decision_deadline,
        },
    }, candidate, [{
        "scope": {"scope_id": "scope-example"},
        "ad_variant_id": "ad-example",
    }]


class ProposedComparisonTests(unittest.TestCase):
    def test_per_arm_media_and_one_time_fee_calculate_total(self):
        context, candidate, allocations = _context(
            "Propose a test. It costs $27 of media per arm plus a one-time $6 setup fee."
        )

        comparison = _proposed_comparisons(context, [candidate], allocations, 62)[0]

        self.assertEqual(comparison["estimated_cost_usd"], 60)
        self.assertEqual(comparison["available_for_test_usd"], 62)
        self.assertTrue(comparison["fits_budget"])

    def test_insufficient_post_rollout_budget_does_not_fit(self):
        context, candidate, allocations = _context(
            "Propose a test. It costs $27 of media per arm plus a one-time $6 setup fee."
        )

        comparison = _proposed_comparisons(context, [candidate], allocations, 41)[0]

        self.assertEqual(comparison["estimated_cost_usd"], 60)
        self.assertEqual(comparison["available_for_test_usd"], 41)
        self.assertFalse(comparison["fits_budget"])

    def test_unknown_delivery_and_reporting_timing_is_null(self):
        context, candidate, allocations = _context(
            "Propose a test using $27 per arm. Assess whether it can meet the review date."
        )

        comparison = _proposed_comparisons(context, [candidate], allocations, 62)[0]

        self.assertIsNone(comparison["fits_deadline"])

    def test_ambiguous_per_arm_price_does_not_invent_estimate(self):
        context, candidate, allocations = _context(
            "Propose a test. It costs $27 per arm or $32 per arm depending on placement."
        )

        comparison = _proposed_comparisons(context, [candidate], allocations, 62)[0]

        self.assertEqual(comparison["available_for_test_usd"], 62)
        self.assertNotIn("estimated_cost_usd", comparison)
        self.assertNotIn("fits_budget", comparison)

    def test_unpriced_existing_proposal_keeps_base_contract(self):
        context, candidate, allocations = _context(
            "Propose a test changing only the opening scene.", decision_deadline=""
        )

        comparison = _proposed_comparisons(context, [candidate], allocations, 62)[0]

        self.assertEqual(comparison["status"], "proposed")
        self.assertIsNone(comparison["comparison_id"])
        self.assertEqual(len(comparison["arms"]), 2)
        self.assertEqual(comparison["varied"], ["opening scene"])
        self.assertNotIn("fits_deadline", comparison)
        self.assertNotIn("estimated_cost_usd", comparison)

    def test_existing_size_cue_request_names_the_requested_change(self):
        context, candidate, allocations = _context(
            "Propose a test that gives buyers a size cue earlier."
        )

        comparison = _proposed_comparisons(context, [candidate], allocations, 62)[0]

        self.assertEqual(comparison["varied"], ["earlier size cue"])
        self.assertIn("earlier size cue", comparison["arms"][1])


if __name__ == "__main__":
    unittest.main()
