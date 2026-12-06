import unittest

from eval.run_evaluation import (
    _build_summary,
    _evaluate_fields,
    _load_cases,
    _normalized,
)


class EvaluationTests(unittest.TestCase):
    def test_numeric_and_iban_normalization(self):
        self.assertEqual(_normalized("total_to_pay", "12 570,00"), _normalized("total_to_pay", "12570.00"))
        self.assertEqual(_normalized("supplier.iban", "UA66 3510 0500"), _normalized("supplier.iban", "ua6635100500"))
        self.assertEqual(
            _normalized("date", "3 вересня 2026 р."),
            _normalized("date", "2026-09-03"),
        )
        self.assertEqual(
            _normalized("date", "03.09.2026"),
            _normalized("date", "2026-09-03"),
        )

    def test_field_results_distinguish_omission_error_and_hallucination(self):
        results = _evaluate_fields(
            {
                "iban": "UA123",
                "missing": "known",
                "expected_null": None,
            },
            {
                "iban": "UA456",
                "missing": None,
                "expected_null": "invented",
            },
        )

        self.assertEqual(
            {item["field"]: item["label"] for item in results},
            {
                "expected_null": "hallucination",
                "iban": "error",
                "missing": "omission",
            },
        )

    def test_sample_manifest_loads_expected_source(self):
        cases = _load_cases(include_own=True)
        own_cases = [case for case in cases if case[0].startswith("own/")]

        self.assertEqual(len(own_cases), 2)
        self.assertEqual(own_cases[0][1]["variant"], "own")
        self.assertEqual(
            own_cases[0][2]["expected_source"], "clean/rahunok-04.png"
        )
        self.assertEqual(own_cases[1][0], "own/rahunok-own-118-photo.jpg")
        self.assertEqual(own_cases[1][1]["variant"], "own")
        self.assertEqual(own_cases[1][1]["expected_decision"], "review")

    def test_summary_tracks_critical_fields_silent_errors_and_decision_matrix(self):
        summary = _build_summary(
            [
                {
                    "file": "clean/rahunok-01.png",
                    "variant": "clean",
                    "expected_decision": "auto",
                    "actual_decision": "auto",
                    "decision_matches": True,
                    "field_comparisons": [
                        {"field": "supplier.iban", "label": "correct", "caught_by_rule": False},
                        {"field": "number", "label": "error", "caught_by_rule": False},
                    ],
                    "silent_field_errors": [
                        {"field": "number", "label": "error", "caught_by_rule": False}
                    ],
                    "tokens": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
                }
            ]
        )

        self.assertEqual(summary["critical_fields"]["correct"], 1)
        self.assertEqual(summary["critical_fields"]["total"], 1)
        self.assertEqual(summary["totals"]["silent_field_errors"], 1)
        self.assertEqual(summary["totals"]["silent_on_auto"], 1)
        self.assertEqual(summary["decision_matrix"], {"auto->auto": 1})


if __name__ == "__main__":
    unittest.main()
