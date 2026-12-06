import unittest
from unittest.mock import patch

from app import jobs, samples
from app.providers.base import Result


class DraftTimingTests(unittest.TestCase):
    def test_first_fragment_time_survives_into_completed_draft(self):
        sample = samples.all_samples()[0]
        draft = jobs.Draft(
            draft_id="timing-test",
            request_id=sample["id"],
            client="test-client",
        )

        def fake_generate(_request, on_delta, _on_status, _is_cancelled):
            on_delta("answer fragment")
            return Result(
                text="answer fragment",
                provider="mock",
                model="mock-1",
                usage={"prompt_tokens": 1, "completion_tokens": 2},
            )

        with (
            patch.object(jobs, "generate", side_effect=fake_generate),
            patch.object(jobs, "check", return_value=[]),
            patch.object(jobs, "_persist_locked"),
        ):
            jobs._run_draft(draft, sample, fresh=False)

        self.assertEqual(draft.status, "done")
        self.assertIn("first_token", draft.elapsed)
        self.assertIn("total", draft.elapsed)
        self.assertGreaterEqual(
            draft.elapsed["total"],
            draft.elapsed["first_token"],
        )


if __name__ == "__main__":
    unittest.main()
