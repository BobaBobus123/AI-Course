import time
import unittest
from unittest.mock import patch

from app import drafting, jobs
from app.providers.base import Request, Result


class FirstTokenTimingTests(unittest.TestCase):
    def setUp(self):
        jobs._registry.clear()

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
            patch.object(
                jobs,
                "build_request",
                return_value=Request(messages=[], max_tokens=50, temperature=0.0),
            ),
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

    def test_cancelled_draft_cannot_become_done_later(self):
        sample = {"id": "d01"}
        draft = jobs.new_draft("d01", "client-1")

        def fake_generate(request, on_delta, on_status, is_cancelled):
            on_delta("Частковий текст")
            jobs.cancel(draft.draft_id)
            return Result(text="Повний текст", provider="mock", model="mock-1", elapsed=0.01)

        with (
            patch.object(
                jobs,
                "build_request",
                return_value=Request(messages=[], max_tokens=50, temperature=0.0),
            ),
            patch.object(jobs, "generate", side_effect=fake_generate),
            patch.object(jobs, "check", return_value=[]),
        ):
            jobs._run_draft(draft, sample)

        self.assertEqual(draft.status, "cancelled")
        self.assertEqual(draft.text, "Частковий текст")
        self.assertFalse(any(e["event"] == "done" for e in draft.events))

    def test_unexpected_exception_transitions_to_terminal_failed_without_trace_leak(self):
        sample = {"id": "d01"}
        draft = jobs.new_draft("d01", "client-1", trace_id="trace-xyz")

        with (
            patch.object(
                jobs,
                "build_request",
                return_value=Request(messages=[], max_tokens=50, temperature=0.0),
            ),
            patch.object(jobs, "generate", side_effect=RuntimeError("SECRET_SDK_STACK_LEAK")),
        ):
            jobs._run_draft(draft, sample)

        self.assertEqual(draft.status, "failed")
        self.assertEqual(draft.error["kind"], "internal_error")
        self.assertEqual(draft.error["request_id"], "trace-xyz")
        self.assertNotIn("SECRET_SDK_STACK_LEAK", draft.error["message"])

    def test_registry_prunes_oldest_terminal_drafts_only(self):
        reg = jobs.DraftRegistry(max_history=3)
        d1 = reg.create("d01", "c1")
        d1.status = "done"
        d2 = reg.create("d02", "c1")  # active queued
        d3 = reg.create("d03", "c1")
        d3.status = "done"
        d4 = reg.create("d04", "c1")

        self.assertIsNone(reg.get(d1.draft_id))
        self.assertIsNotNone(reg.get(d2.draft_id))
        self.assertIsNotNone(reg.get(d3.draft_id))
        self.assertIsNotNone(reg.get(d4.draft_id))

    def test_drafting_check_accepts_verified_dates_and_flags_invented_numbers(self):
        sample = {
            "id": "d06",
            "facts": [
                "Замовлення 10458 передано Новій пошті 04.10.2026, експрес-накладна 20450012345678.",
                "Повернення коштів протягом 7 робочих днів.",
            ],
        }
        ok_text = "Замовлення 10458 передано 04.10.2026 (накладна 20450012345678). Кошти повернуться за 7 днів."
        bad_text = "Замовлення 10458 повернемо за 99 днів із компенсацією 500 грн."

        self.assertEqual(drafting.check(ok_text, sample), [])
        warnings = drafting.check(bad_text, sample)
        self.assertTrue(any("99" in w for w in warnings))
        self.assertTrue(any("500" in w for w in warnings))


if __name__ == "__main__":
    unittest.main()
