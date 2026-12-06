import contextlib
import io
import unittest

from eval.analyze import cache_report, repeated, spend


class AnalysisTests(unittest.TestCase):
    def test_repeated_reports_identical_cache_fingerprints(self):
        output = io.StringIO()
        records = [
            {"event": "llm.attempt", "draft_id": "d1", "cache_ref": "safe-ref"},
            {"event": "cache.hit", "draft_id": "d2", "cache_ref": "safe-ref"},
        ]
        with contextlib.redirect_stdout(output):
            repeated(records)

        self.assertIn("cache_ref=safe-ref: 2 events", output.getvalue())
        self.assertIn("types={'llm.attempt': 1, 'cache.hit': 1}", output.getvalue())

    def test_cache_report_uses_fingerprint_for_hit_savings(self):
        output = io.StringIO()
        records = [
            {"event": "llm.attempt", "cache_ref": "safe-ref", "status": "success", "cost": 0.02},
            {"event": "cache.hit", "cache_ref": "safe-ref"},
            {"event": "cache.miss", "cache_ref": "other-ref"},
            {"event": "cache.disabled", "cache_ref": "disabled-ref"},
        ]
        with contextlib.redirect_stdout(output):
            cache_report(records)

        self.assertIn("hit ratio: 50.0%", output.getvalue())
        self.assertIn("$0.02000000", output.getvalue())
        self.assertIn("safe-ref: 1", output.getvalue())

    def test_spend_and_repeated_report_client_actor_ref(self):
        out_spend = io.StringIO()
        out_rep = io.StringIO()
        records = [
            {
                "ts": "2026-12-06T12:00:01+00:00",
                "event": "draft.created",
                "actor_ref": "actor-aaa",
            },
            {
                "ts": "2026-12-06T12:00:10+00:00",
                "event": "draft.created",
                "actor_ref": "actor-aaa",
            },
            {
                "ts": "2026-12-06T12:00:02+00:00",
                "event": "llm.attempt",
                "actor_ref": "actor-aaa",
                "model": "test-model",
                "status": "success",
                "cost": 0.005,
                "tokens": {"input": 100, "output": 50},
            },
        ]
        with contextlib.redirect_stdout(out_spend):
            spend(records)
        with contextlib.redirect_stdout(out_rep):
            repeated(records)

        self.assertIn("actor-aaa: $0.00500000", out_spend.getvalue())
        self.assertIn("actor_ref=actor-aaa: до 2 замовлень/хв", out_rep.getvalue())


if __name__ == "__main__":
    unittest.main()
