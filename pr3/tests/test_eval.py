import unittest

from eval.run_comparison import assess_answer, load_cases


class EvaluationHarnessTests(unittest.TestCase):
    def test_prepared_dataset_has_seven_unique_cases(self):
        from pathlib import Path

        cases_path = Path(__file__).resolve().parents[1] / "eval" / "expected.json"
        cases = load_cases(cases_path)

        self.assertEqual(len(cases), 7)
        self.assertEqual(len({case["id"] for case in cases}), len(cases))
        self.assertTrue(any(not case["should_answer_from_rules"] for case in cases))

    def test_keyword_assessment_supports_all_and_any_modes(self):
        all_case = {
            "expected_keywords": ["1–3 робочі дні", "Новою поштою"],
            "should_answer_from_rules": True,
        }
        any_case = {
            "expected_keywords": ["не вказано", "немає в правилах"],
            "keyword_match": "any",
            "should_answer_from_rules": False,
        }

        all_result = assess_answer("Доставка Новою поштою: 1–3 робочі дні.", all_case)
        any_result = assess_answer("Цього немає в правилах.", any_case)

        self.assertTrue(all_result["keyword_match"])
        self.assertTrue(any_result["keyword_match"])
        self.assertTrue(all_result["manual_review_required"])
        self.assertFalse(any_result["expected_answer_from_rules"])


if __name__ == "__main__":
    unittest.main()
