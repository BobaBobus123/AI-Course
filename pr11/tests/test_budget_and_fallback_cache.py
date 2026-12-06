import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from app import budget, gateway
from app.providers.base import Chunk, ProviderError, Request, Result


class BudgetReservationTests(unittest.TestCase):
    def test_concurrent_reservations_cannot_exceed_daily_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            budget_file = str(Path(directory) / "budget.json")
            barrier = threading.Barrier(2)
            results = []

            def reserve():
                barrier.wait()
                try:
                    results.append(budget.reserve(0.6))
                except budget.BudgetExceeded:
                    results.append(None)

            with (
                patch.object(budget, "BUDGET_FILE", budget_file),
                patch.object(budget, "DAILY_USD", 1.0),
            ):
                workers = [threading.Thread(target=reserve) for _ in range(2)]
                for worker in workers:
                    worker.start()
                for worker in workers:
                    worker.join()

                reservation_ids = [item for item in results if item]
                self.assertEqual(len(reservation_ids), 1)
                self.assertEqual(budget.status()["reserved"], 0.6)
                with self.assertRaises(budget.BudgetExceeded):
                    budget.reserve(0.5)

                budget.record(0.4, reservation_ids[0])
                state = budget.status()
                self.assertEqual(state["spent"], 0.4)
                self.assertEqual(state["reserved"], 0.0)
                with open(budget_file, encoding="utf-8") as file:
                    persisted = json.load(file)
                self.assertEqual(persisted["spent"], 0.4)
                self.assertEqual(persisted["reservations"], {})


class FallbackCacheTests(unittest.TestCase):
    def test_cache_hit_emits_cached_text_without_calling_provider(self):
        request = Request(
            messages=[{"role": "user", "content": "question"}],
            max_tokens=50,
            temperature=0.0,
            metadata={"provider": "primary", "prompt_version": "test-v1"},
        )
        cached = Result(
            text="cached answer",
            provider="primary",
            model="primary-model",
            usage={"prompt_tokens": 2, "completion_tokens": 1},
        )
        deltas = []
        with (
            patch.object(gateway, "PROVIDER", "primary"),
            patch.object(gateway.cache, "get", return_value=cached),
            patch.object(gateway, "make_provider") as make_provider,
        ):
            result = gateway.generate(
                request,
                deltas.append,
                lambda _status: None,
                lambda: False,
            )

        self.assertEqual(deltas, ["cached answer"])
        self.assertTrue(result.cached)
        self.assertEqual(result.cost, 0.0)
        self.assertEqual(
            result.usage,
            {"prompt_tokens": 0, "completion_tokens": 0},
        )
        make_provider.assert_not_called()

    def test_fallback_result_is_not_cached_under_primary_provider_key(self):
        class Primary:
            name = "primary"
            model = "primary-model"

            @staticmethod
            def stream(request, is_cancelled=None):
                raise ProviderError(
                    "unavailable", "primary unavailable", retryable=False
                )

        class Fallback:
            name = "fallback"
            model = "fallback-model"

            @staticmethod
            def stream(request, is_cancelled=None):
                return iter([
                    Chunk(
                        text="answer",
                        usage={"prompt_tokens": 2, "completion_tokens": 1},
                        finish_reason="stop",
                    )
                ])

        request = Request(
            messages=[{"role": "user", "content": "question"}],
            max_tokens=50,
            temperature=0.0,
            metadata={"provider": "primary", "prompt_version": "test-v1"},
        )
        with (
            patch.object(gateway, "PROVIDER", "primary"),
            patch.object(gateway, "FALLBACK", "fallback"),
            patch.object(gateway, "MAX_ATTEMPTS", 1),
            patch.object(gateway, "make_provider", side_effect=[Primary(), Fallback()]),
            patch.object(gateway.cache, "get", return_value=None),
            patch.object(gateway.cache, "put") as put,
            patch.object(gateway.budget, "reserve", return_value="reservation"),
            patch.object(gateway.budget, "release"),
            patch.object(gateway, "_record_attempt", return_value=(0.0, False)),
        ):
            result = gateway.generate(
                request,
                lambda _text: None,
                lambda _status: None,
                lambda: False,
            )

        self.assertEqual(result.provider, "fallback")
        self.assertEqual(result.model, "fallback-model")
        put.assert_not_called()


if __name__ == "__main__":
    unittest.main()
