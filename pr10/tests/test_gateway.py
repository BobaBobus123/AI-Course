import pathlib
import threading
import time
import unittest
from unittest.mock import patch

from app import gateway
from app.providers.base import Chunk, ProviderError, Request


def _request():
    return Request(messages=[], max_tokens=20, temperature=0)


class SequenceProvider:
    name = "sequence"
    model = "sequence-model"

    def __init__(self, streams):
        self.streams = list(streams)
        self.calls = 0

    def complete(self, _request):
        raise AssertionError("Gateway tests must use streaming.")

    def stream(self, _request, is_cancelled=None):
        self.calls += 1
        for item in self.streams.pop(0):
            if callable(item):
                item(is_cancelled or (lambda: False))
                continue
            if isinstance(item, Exception):
                raise item
            yield item


class GatewayReliabilityTests(unittest.TestCase):
    def _patch(self, target, name, value):
        patcher = patch.object(target, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _configure(self, provider_factory, **overrides):
        values = {
            "PROVIDER": "sequence",
            "FALLBACK": "none",
            "MAX_ATTEMPTS": 2,
            "TIMEOUT": 1.0,
            "IDLE_TIMEOUT": 0.5,
            "TOTAL_TIMEOUT": 2.0,
            "BACKOFF_BASE": 0.0,
            "BACKOFF_MAX": 0.0,
            "MAX_CONCURRENT": 2,
        }
        values.update(overrides)
        for name, value in values.items():
            self._patch(gateway, name, value)
        self._patch(gateway, "make_provider", provider_factory)
        self._patch(gateway.random, "uniform", lambda _low, _high: 1.0)

    def test_retryable_failure_retries_and_records_attempts(self):
        provider = SequenceProvider(
            [
                [ProviderError("unavailable", "temporary", retryable=True)],
                [Chunk("ready"), Chunk("", finish_reason="stop")],
            ]
        )
        statuses = []
        deltas = []
        self._configure(lambda _name: provider)

        result = gateway.generate(
            _request(), deltas.append, statuses.append, lambda: False
        )

        self.assertEqual(provider.calls, 2)
        self.assertEqual(result.text, "ready")
        self.assertEqual(deltas, ["ready"])
        self.assertEqual(
            [
                status["attempt"]
                for status in statuses
                if "attempt" in status
                and not status.get("done")
                and not status.get("retry")
            ],
            [1, 2],
        )

    def test_auth_and_bad_request_failures_are_not_retried(self):
        for kind in ("auth", "bad_request"):
            provider = SequenceProvider(
                [[ProviderError(kind, f"{kind} error", retryable=False)]]
            )
            self._configure(lambda _name: provider, MAX_ATTEMPTS=3)

            with self.assertRaises(ProviderError) as raised:
                gateway.generate(
                    _request(), lambda _: None, lambda _: None, lambda: False
                )

            self.assertEqual(raised.exception.kind, kind)
            self.assertEqual(provider.calls, 1)

    def test_partial_stream_is_reset_before_retry(self):
        provider = SequenceProvider(
            [
                [
                    Chunk("partial"),
                    ProviderError("unavailable", "connection dropped", retryable=True),
                ],
                [Chunk("complete"), Chunk("", finish_reason="stop")],
            ]
        )
        statuses = []
        self._configure(lambda _name: provider)

        result = gateway.generate(
            _request(), lambda _: None, statuses.append, lambda: False
        )

        self.assertEqual(result.text, "complete")
        self.assertTrue(any(status.get("reset") for status in statuses))

    def test_fallback_is_marked_and_used_after_primary_failure(self):
        primary = SequenceProvider(
            [[ProviderError("auth", "invalid credentials", retryable=False)]]
        )
        fallback = SequenceProvider(
            [[Chunk("fallback"), Chunk("", finish_reason="stop")]]
        )
        providers = {"primary": primary, "backup": fallback}
        statuses = []
        self._configure(
            lambda name: providers[name],
            PROVIDER="primary",
            FALLBACK="backup",
            MAX_ATTEMPTS=1,
        )

        result = gateway.generate(
            _request(), lambda _: None, statuses.append, lambda: False
        )

        self.assertEqual(result.text, "fallback")
        self.assertEqual(primary.calls, 1)
        self.assertEqual(fallback.calls, 1)
        self.assertTrue(any(status.get("fallback") for status in statuses))

    def test_retry_after_exceeding_budget_fails_immediately_without_waiting(self):
        provider = SequenceProvider(
            [[ProviderError(
                "rate_limit", "slow down", retryable=True, retry_after=90.0
            )]]
        )
        self._configure(
            lambda _name: provider,
            MAX_ATTEMPTS=3,
            TIMEOUT=0.5,
            TOTAL_TIMEOUT=0.5,
            BACKOFF_BASE=0.2,
        )
        started = time.monotonic()
        with self.assertRaises(ProviderError) as raised:
            gateway.generate(
                _request(), lambda _: None, lambda _: None, lambda: False
            )
        elapsed = time.monotonic() - started

        self.assertEqual(raised.exception.kind, "timeout")
        self.assertEqual(provider.calls, 1)
        self.assertLess(elapsed, 0.25)

    def test_attempt_timeout_governs_first_chunk_even_when_idle_timeout_is_shorter(self):
        def wait_before_first(_cancelled):
            time.sleep(0.18)

        provider = SequenceProvider(
            [[wait_before_first, Chunk("arrived"), Chunk("", finish_reason="stop")]]
        )
        self._configure(
            lambda _name: provider,
            MAX_ATTEMPTS=1,
            TIMEOUT=0.5,
            IDLE_TIMEOUT=0.08,
            TOTAL_TIMEOUT=1.0,
        )
        result = gateway.generate(_request(), lambda _: None, lambda _: None, lambda: False)
        self.assertEqual(result.text, "arrived")

    def test_idle_timeout_fires_after_first_chunk_silence(self):
        def stall_mid_stream(cancelled):
            end = time.monotonic() + 0.5
            while time.monotonic() < end and not cancelled():
                time.sleep(0.02)

        provider = SequenceProvider(
            [[Chunk("first "), stall_mid_stream, Chunk("never")]]
        )
        self._configure(
            lambda _name: provider,
            MAX_ATTEMPTS=1,
            TIMEOUT=1.0,
            IDLE_TIMEOUT=0.1,
            TOTAL_TIMEOUT=2.0,
        )
        with self.assertRaises(ProviderError) as raised:
            gateway.generate(_request(), lambda _: None, lambda _: None, lambda: False)
        self.assertEqual(raised.exception.kind, "timeout")
        self.assertEqual(raised.exception.detail, "idle_timeout")

    def test_cancellation_during_backoff_stops_retries(self):
        provider = SequenceProvider(
            [[ProviderError("unavailable", "temporary", retryable=True)]]
        )
        cancelled = threading.Event()

        def on_status(status):
            if status.get("retry"):
                cancelled.set()

        self._configure(lambda _name: provider, BACKOFF_BASE=0.5, BACKOFF_MAX=1.0)
        with self.assertRaises(ProviderError) as raised:
            gateway.generate(
                _request(), lambda _: None, on_status, cancelled.is_set
            )

        self.assertEqual(raised.exception.kind, "cancelled")
        self.assertEqual(provider.calls, 1)

    def test_concurrency_limit_emits_queued_status_for_waiting_request(self):
        entered = threading.Event()
        release = threading.Event()

        def hold_slot(_cancelled):
            entered.set()
            release.wait(timeout=1.0)

        p1 = SequenceProvider([[hold_slot, Chunk("one"), Chunk("", finish_reason="stop")]])
        p2 = SequenceProvider([[Chunk("two"), Chunk("", finish_reason="stop")]])
        queue_providers = [p1, p2]
        statuses_2 = []
        results = {}

        self._configure(lambda _name: queue_providers.pop(0), MAX_CONCURRENT=1, MAX_ATTEMPTS=1)

        t1 = threading.Thread(
            target=lambda: results.__setitem__(
                "1", gateway.generate(_request(), lambda _: None, lambda _: None, lambda: False)
            )
        )
        t1.start()
        self.assertTrue(entered.wait(timeout=1.0))

        t2 = threading.Thread(
            target=lambda: results.__setitem__(
                "2", gateway.generate(_request(), lambda _: None, statuses_2.append, lambda: False)
            )
        )
        t2.start()
        time.sleep(0.1)
        release.set()
        t1.join(timeout=2.0)
        t2.join(timeout=2.0)

        self.assertEqual(results["1"].text, "one")
        self.assertEqual(results["2"].text, "two")
        self.assertTrue(any(s.get("status") == "queued" for s in statuses_2))

    def test_only_openai_compat_imports_openai_sdk(self):
        app_dir = pathlib.Path(__file__).resolve().parents[1] / "app"
        importers = []
        for py in app_dir.rglob("*.py"):
            txt = py.read_text(encoding="utf-8")
            if "import openai" in txt or "from openai" in txt:
                importers.append(py.relative_to(app_dir).as_posix())
        self.assertEqual(importers, ["providers/openai_compat.py"])


if __name__ == "__main__":
    unittest.main()
