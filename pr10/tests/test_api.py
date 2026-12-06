import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import jobs, limits, main


class DraftApiTests(unittest.TestCase):
    def setUp(self):
        jobs._registry.clear()
        limits.reset()
        self.client = TestClient(main.app)

    def test_client_rate_limit_returns_429_and_retry_after(self):
        draft = jobs.Draft(
            draft_id="draft-1",
            request_id="d01",
            client="client-a",
        )
        with (
            patch.object(limits, "PER_MINUTE", 1),
            patch.object(main.jobs, "start", return_value=draft) as start,
        ):
            accepted = self.client.post(
                "/api/drafts",
                json={"request_id": "d01", "client": "client-a"},
            )
            limited = self.client.post(
                "/api/drafts",
                json={"request_id": "d01", "client": "client-a"},
            )

        self.assertEqual(accepted.status_code, 202)
        self.assertEqual(limited.status_code, 429)
        self.assertGreaterEqual(int(limited.headers["Retry-After"]), 1)
        self.assertEqual(limited.json()["error"]["kind"], "rate_limited")
        self.assertTrue(limited.json()["error"]["retryable"])
        self.assertEqual(limited.headers["X-Request-ID"], limited.json()["error"]["request_id"])
        start.assert_called_once()

    def test_token_bucket_allows_again_after_refill(self):
        limiter = limits.TokenBucketLimiter(window_seconds=60.0)
        limiter.acquire("op-1", capacity=2, now=100.0)
        limiter.acquire("op-1", capacity=2, now=100.0)
        with self.assertRaises(limits.RateLimited) as raised:
            limiter.acquire("op-1", capacity=2, now=100.0)
        self.assertAlmostEqual(raised.exception.retry_after, 30.0, delta=0.1)
        # After retry_after elapses, 1 token has refilled.
        limiter.acquire("op-1", capacity=2, now=130.1)

    def test_missing_and_blank_sample_return_controlled_404_and_400(self):
        missing = self.client.post(
            "/api/drafts",
            json={"request_id": "unknown", "client": "client-a"},
        )
        blank = self.client.post(
            "/api/drafts",
            json={"request_id": "   ", "client": "client-a"},
        )

        self.assertEqual(missing.status_code, 404)
        self.assertEqual(missing.json()["error"]["kind"], "not_found")
        self.assertIn("X-Request-ID", missing.headers)
        self.assertEqual(blank.status_code, 400)
        self.assertEqual(blank.json()["error"]["kind"], "bad_request")

    def test_cancelled_and_unknown_drafts_have_distinct_http_statuses(self):
        draft = jobs.new_draft("d01", "client-a")
        cancelled = self.client.post(f"/api/drafts/{draft.draft_id}/cancel")
        repeated = self.client.post(f"/api/drafts/{draft.draft_id}/cancel")
        unknown = self.client.post("/api/drafts/not-a-draft/cancel")

        self.assertEqual(cancelled.status_code, 200)
        self.assertEqual(cancelled.json()["status"], "cancelled")
        self.assertEqual(repeated.status_code, 409)
        self.assertEqual(repeated.json()["error"]["kind"], "conflict")
        self.assertEqual(unknown.status_code, 404)
        self.assertEqual(unknown.json()["error"]["kind"], "not_found")

    def test_sse_events_replay_and_honor_last_event_id(self):
        draft = jobs.new_draft("d01", "client-a")
        jobs.emit(draft, "status", {"status": "running"})
        jobs.emit(draft, "delta", {"text": "Привіт"})
        with jobs._changed:
            draft.status = "done"
        jobs.emit(draft, "done", {"text": "Привіт"})

        full = self.client.get(f"/api/drafts/{draft.draft_id}/events")
        resumed = self.client.get(
            f"/api/drafts/{draft.draft_id}/events",
            headers={"Last-Event-ID": "2"},
        )

        self.assertEqual(full.status_code, 200)
        self.assertIn("event: delta", full.text)
        self.assertIn("event: done", full.text)
        self.assertNotIn("event: delta", resumed.text)
        self.assertIn("id: 3\nevent: done", resumed.text)


if __name__ == "__main__":
    unittest.main()
