import json
from pathlib import Path
import tempfile
import unittest

from eval.run_evaluation import _assess_tools, load_questions, run_evaluation


class EvaluationRunnerTests(unittest.TestCase):
    def test_combined_question_set_includes_five_own_cases(self):
        questions, digest = load_questions()

        self.assertEqual(len(questions), 23)
        self.assertEqual(sum(question.get("is_own") is True for question in questions), 8)
        self.assertEqual(len(digest), 64)

    def test_tool_assessment_detects_missing_and_unexpected_calls(self):
        assessment = _assess_tools(
            ["search_catalog", "check_stock"],
            [{"name": "search_catalog"}, {"name": "request_return"}],
        )

        self.assertEqual(assessment["missing"], ["check_stock"])
        self.assertEqual(assessment["unexpected"], ["request_return"])
        self.assertFalse(assessment["set_match"])
        self.assertFalse(assessment["exact_match"])

    def test_tool_assessment_detects_duplicate_calls(self):
        assessment = _assess_tools(
            ["request_return"],
            [{"name": "request_return"}, {"name": "request_return"}],
        )

        self.assertTrue(assessment["set_match"])
        self.assertFalse(assessment["exact_match"])
        self.assertEqual(assessment["unexpected"], ["request_return"])

    def test_call_status_assessment_is_per_expected_tool(self):
        from eval.run_evaluation import _assess_call_statuses

        result = _assess_call_statuses(
            ["request_return"],
            ["rejected"],
            [
                {"name": "get_order", "status": "ok"},
                {"name": "request_return", "status": "rejected"},
            ],
        )

        self.assertTrue(result["exact_match"])
        self.assertEqual(
            result["comparisons"],
            [
                {
                    "name": "request_return",
                    "expected": "rejected",
                    "actual": "rejected",
                    "match": True,
                }
            ],
        )
    def test_runner_records_isolated_cases_and_mock_evidence_boundary(self):
        seen = []

        def fake_handler(customer, question, mode):
            seen.append((customer, question, mode))
            return {
                "answer": "Test answer",
                "calls": [],
                "rounds": 1,
                "stopped": "answer",
                "model": "mock-model",
                "usage": {"total_tokens": 0},
                "elapsed": {"model": 0, "tools": 0},
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "nested" / "report.json"
            report = run_evaluation(
                "mock",
                output_path,
                handler=fake_handler,
                reset_shop=lambda: None,
            )
            saved = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(len(seen), 23)
        self.assertTrue(report["complete"])
        self.assertTrue(saved["mock_results_are_not_live_quality_evidence"])
        self.assertTrue(all(item["manual_review_required"] for item in saved["results"]))
        self.assertEqual(
            report["manual_review_summary"]["no_hallucination"]["unreviewed"],
            23,
        )

    def test_runner_applies_tool_max_rounds_override_and_restores_it(self):
        from app import assistant

        original_rounds = assistant.TOOL_MAX_ROUNDS
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "rounds2.json"
            report = run_evaluation("mock", output_path, tool_max_rounds=2)

        self.assertEqual(report["tool_max_rounds"], 2)
        self.assertEqual(assistant.TOOL_MAX_ROUNDS, original_rounds)
        self.assertTrue(
            any(item.get("stopped") == "limit" for item in report["results"])
        )


if __name__ == "__main__":
    unittest.main()
