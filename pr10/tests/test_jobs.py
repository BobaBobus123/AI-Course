import time
import unittest
from unittest.mock import patch

from app import jobs
from app.providers.base import Request, Result


class FirstTokenTimingTests(unittest.TestCase):
    def setUp(self):
        with jobs._changed:
            jobs._drafts.clear()
            jobs._order.clear()

    def test_server_records_first_fragment_and_total_time_separately(self):
        sample = {"id": "sample-1"}
        draft = jobs.new_draft("sample-1", "client-1")

        def fake_generate(request, on_delta, on_status, is_cancelled):
            time.sleep(0.01)
            on_delta("Вітаю")
            time.sleep(0.01)
            on_delta("!")
            return Result(
                text="Вітаю!",
                provider="mock",
                model="mock-1",
                elapsed=0.02,
            )

        with (
            patch.object(jobs, "build_request", return_value=Request(
                messages=[], max_tokens=50, temperature=0.0
            )),
            patch.object(jobs, "generate", side_effect=fake_generate),
            patch.object(jobs, "check", return_value=[]),
        ):
            jobs._run_draft(draft, sample)

        self.assertEqual(draft.status, "done")
        self.assertGreater(draft.elapsed["first_token"], 0)
        self.assertGreaterEqual(
            draft.elapsed["total"],
            draft.elapsed["first_token"],
        )
        done = next(event for event in draft.events if event["event"] == "done")
        self.assertIn("first_token", done["data"]["elapsed"])
        self.assertIn("total", done["data"]["elapsed"])


if __name__ == "__main__":
    unittest.main()
