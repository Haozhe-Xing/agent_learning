import unittest

from evaluation_lab import compare, demo, jaccard, quality_gate, regression


class EvaluationLabTests(unittest.TestCase):
    def test_rank_reversal_if_independent_averages_are_used(self):
        sample = demo()
        paired = sample["paired_comparison"]
        self.assertEqual(paired["paired_case_ids"], ["X", "Y"])
        self.assertAlmostEqual(paired["quality_A"], 0.5)
        self.assertAlmostEqual(paired["quality_B"], 0.4)
        self.assertAlmostEqual(paired["delta_B_minus_A"], -0.10)
        self.assertEqual(paired["successful_attempts"], {"A": 2, "B": 3})
        invalid_b_mean = (0.8 + 0.0 + 0.99) / 3
        self.assertGreater(invalid_b_mean, paired["quality_A"])
        self.assertFalse(sample["ab_gate"]["passed"])

    def test_disjoint_successes_do_not_make_a_pair(self):
        def a(query):
            return {"X": 0.9}[query]

        def b(query):
            return {"Y": 0.9}[query]

        report = compare({"X": "X", "Y": "Y"}, a, b, min_pairs=1, min_coverage=0.5)
        self.assertEqual(report["paired_count"], 0)
        self.assertEqual(report["successful_attempts"], {"A": 1, "B": 1})
        self.assertEqual(report["status"], "insufficient_evidence")
        self.assertIsNone(report["delta_B_minus_A"])

    def test_comparison_abstains_below_predeclared_coverage(self):
        report = compare({"X": "X", "Y": "Y"}, lambda _: 0.9,
                         lambda task: {"X": 0.8}[task], min_pairs=1, min_coverage=0.75)
        self.assertEqual(report["paired_count"], 1)
        self.assertIsNone(report["quality_A"])
        self.assertIsNone(report["quality_B"])

    def test_invalid_scores_are_failures_not_zero_scores(self):
        for value in (None, float("nan"), float("inf"), -0.1, 1.1, True):
            with self.subTest(value=value):
                report = compare({"X": "X"}, lambda _: value, lambda _: 0.0,
                                 min_pairs=1, min_coverage=1.0)
                self.assertEqual(report["paired_count"], 0)
                self.assertEqual(report["successful_attempts"], {"A": 0, "B": 1})

    def test_regression_missing_baseline_is_not_evaluated(self):
        report = regression({"X": ("snapshot", "x")}, lambda _: "answer", {})
        self.assertEqual(report["passed"], 0)
        self.assertEqual(report["not_evaluated"], 1)
        self.assertFalse(quality_gate("regression", regress=report)["passed"])

    def test_unknown_regression_case_cannot_pass(self):
        with self.assertRaisesRegex(ValueError, "Unknown test type"):
            regression({"X": ("snapshop", "x")}, lambda _: "answer", {"X": "answer"})

    def test_pass_requires_an_explicit_valid_mode_and_evidence(self):
        self.assertFalse(quality_gate("both")["passed"])
        self.assertFalse(quality_gate("ab", ab={})["passed"])
        self.assertFalse(quality_gate("ab", ab={"analysis": {"quality": {}}})["passed"])
        regression_report = {"total": 1, "passed": 1, "failed": 0, "not_evaluated": 0}
        self.assertTrue(quality_gate("regression", regress=regression_report)["passed"])
        self.assertFalse(quality_gate("both", regress=regression_report)["passed"])
        self.assertFalse(quality_gate("regression", regress=dict(regression_report, total=0))["passed"])

    def test_complete_ab_can_pass_and_missing_quality_cannot(self):
        report = compare({"X": "x", "Y": "y"}, lambda _: 0.7, lambda _: 0.8,
                         min_pairs=2, min_coverage=1.0)
        self.assertTrue(quality_gate("ab", ab=report)["passed"])
        self.assertFalse(quality_gate("ab", ab=dict(report, quality_B=None))["passed"])
        self.assertFalse(quality_gate("ab", ab=dict(report, quality_B=float("nan")))["passed"])
        lower_quality = compare({"X": "x", "Y": "y"}, lambda _: 0.7, lambda _: 0.6,
                                min_pairs=2, min_coverage=1.0)
        self.assertFalse(quality_gate("ab", ab=lower_quality)["passed"])

    def test_distinguish_quality_drop_from_missing_data(self):
        report = demo()["paired_comparison"]
        gate = quality_gate("ab", ab=report, min_coverage=2/3, min_reliability=2/3)
        self.assertEqual(gate["reasons"], ["Paired quality dropped too far."])

    def test_extra_tools_lower_jaccard(self):
        self.assertEqual(jaccard(["lookup"], ["lookup"]), 1.0)
        self.assertEqual(jaccard(["lookup"], ["lookup", "send"]), 0.5)
        self.assertEqual(jaccard([], []), 1.0)
        self.assertEqual(jaccard([], ["send"]), 0.0)


if __name__ == "__main__":
    unittest.main()
