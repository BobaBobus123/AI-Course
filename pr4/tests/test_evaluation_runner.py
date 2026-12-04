import json
from pathlib import Path
import tempfile
import unittest

from fastapi import HTTPException

from eval.run_comparison import run_from_requests_json


class EvaluationRunnerTests(unittest.TestCase):
    def test_comparison_records_model_and_dialog_history_metadata(self):
        requests_path = Path(__file__).resolve().parents[1] / "eval" / "requests.json"
        calls = []

        def fake_generate(history, user_query, mode):
            calls.append((mode, list(history), user_query))
            return {
                "model": "test-model",
                "response_text": f"Відповідь: {user_query}",
                "schema_valid": True,
                "parsed_data": {},
                "validation": {
                    "schema_passed": True,
                    "attempts": 1,
                    "failures": 0,
                    "fallback_used": False,
                },
                "history_messages_kept": len(history),
                "history_messages_dropped": 0,
                "token_budget": 4000,
                "tokens": {"total_tokens": 3},
                "execution_time_seconds": 0.01,
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "comparison.json"
            report = run_from_requests_json(
                requests_path=requests_path,
                output_path=output_path,
                request_fn=fake_generate,
                delay_seconds=0,
            )
            saved = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertTrue(report["complete"])
        self.assertEqual(report["attempted_call_count"], report["expected_call_count"])
        self.assertEqual(report["completed_call_count"], report["expected_call_count"])
        self.assertEqual(report["expected_call_count"], 36)
        self.assertEqual(saved["single_queries"]["context_engineering"][0]["model"], "test-model")
        self.assertFalse(
            saved["single_queries"]["context_engineering"][0]["validation"]["fallback_used"]
        )
        self.assertEqual(
            saved["dialogs"]["context_engineering"][0]["turns"][1]["history_messages_kept"],
            2,
        )
        self.assertEqual(
            saved["dialogs"]["context_engineering"][0]["turns"][1]["token_budget"],
            4000,
        )
        context_turns = saved["dialogs"]["context_engineering"][0]["turns"]
        self.assertEqual(
            [turn["history_messages_sent"] for turn in context_turns],
            [0, 2, 4],
        )
        self.assertEqual(
            [turn["history_messages_sent"] for turn in saved["dialogs"]["fuzzy_query"][0]["turns"]],
            [0, 0, 0],
        )

    def test_provider_failure_writes_partial_report_and_stops_before_more_calls(self):
        requests_path = Path(__file__).resolve().parents[1] / "eval" / "requests.json"
        calls = []

        def failed_generate(**kwargs):
            calls.append(kwargs)
            raise HTTPException(status_code=401, detail="Invalid configured key.")

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "nested" / "partial.json"
            report = run_from_requests_json(
                requests_path=requests_path,
                output_path=output_path,
                request_fn=failed_generate,
                delay_seconds=0,
            )
            saved = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(len(calls), 1)
        self.assertFalse(report["complete"])
        self.assertEqual(report["attempted_call_count"], 1)
        self.assertEqual(report["completed_call_count"], 0)
        self.assertEqual(saved["single_queries"]["fuzzy_query"][0]["http_status"], 401)
        self.assertEqual(saved["single_queries"]["fuzzy_query"][0]["status"], "error")
        self.assertNotIn("parsed_data", saved["single_queries"]["fuzzy_query"][0])
        self.assertEqual(saved["attempted_call_count"], 1)
        self.assertEqual(saved["completed_call_count"], 0)
        self.assertIn("aborted", saved)


if __name__ == "__main__":
    unittest.main()
