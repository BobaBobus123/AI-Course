import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import budget, cache, jobs, main
from app.providers.openai_compat import _extract_usage
from starlette.requests import Request


class PersistedStateRecoveryTests(unittest.TestCase):
    def test_invalid_cache_is_quarantined_and_treated_as_empty(self):
        with tempfile.TemporaryDirectory() as directory:
            cache_path = Path(directory) / "cache.json"
            cache_path.write_text("{broken", encoding="utf-8")
            original_entries = cache._entries.copy()
            original_loaded = cache._loaded
            try:
                cache._entries.clear()
                cache._loaded = False
                with (
                    patch.object(cache, "CACHE_FILE", str(cache_path)),
                    patch.object(cache, "ENABLED", True),
                ):
                    self.assertIsNone(cache.get("fingerprint"))

                self.assertFalse(cache_path.exists())
                self.assertEqual(len(list(Path(directory).glob("cache.json.corrupt-*"))), 1)
            finally:
                cache._entries.clear()
                cache._entries.update(original_entries)
                cache._loaded = original_loaded

    def test_invalid_budget_state_fails_closed_with_clear_error_type(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / "budget.json"
            with patch.object(budget, "BUDGET_FILE", str(state_path)):
                for content in ("{broken", "[]"):
                    state_path.write_text(content, encoding="utf-8")
                    with self.assertRaises(budget.BudgetStateError):
                        budget.status()

    def test_budget_state_error_uses_controlled_service_unavailable_response(self):
        request = Request({
            "type": "http",
            "method": "GET",
            "path": "/api/usage",
            "headers": [],
        })
        response = asyncio.run(
            main.budget_state_error_handler(
                request,
                budget.BudgetStateError("Budget state is invalid."),
            )
        )

        self.assertEqual(response.status_code, 503)
        self.assertIn(b'"kind":"budget_state"', response.body)

    def test_invalid_drafts_file_is_quarantined_without_crashing_startup(self):
        with tempfile.TemporaryDirectory() as directory:
            drafts_path = Path(directory) / "drafts.json"
            drafts_path.write_text("{corrupt", encoding="utf-8")
            with patch.object(jobs, "DRAFTS_FILE", str(drafts_path)):
                jobs._load_saved()
            self.assertFalse(drafts_path.exists())
            self.assertEqual(len(list(Path(directory).glob("drafts.json.corrupt-*"))), 1)

    def test_extract_usage_preserves_cached_tokens_details(self):
        class Details:
            cached_tokens = 128

        class RawUsage:
            prompt_tokens = 400
            completion_tokens = 90
            total_tokens = 490
            prompt_tokens_details = Details()

        parsed = _extract_usage(RawUsage())
        self.assertEqual(parsed["prompt_tokens"], 400)
        self.assertEqual(parsed["completion_tokens"], 90)
        self.assertEqual(parsed["prompt_tokens_details"]["cached_tokens"], 128)


if __name__ == "__main__":
    unittest.main()
