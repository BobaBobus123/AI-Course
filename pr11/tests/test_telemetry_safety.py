import json
import logging
import unittest
from unittest.mock import patch

from app import telemetry


class TelemetrySafetyTests(unittest.TestCase):
    def test_fingerprints_are_keyed_and_do_not_expose_input(self):
        with patch.object(telemetry, "_FINGERPRINT_KEY", b"test-secret"):
            actor_ref = telemetry.fingerprint("customer-123")
            cache_ref = telemetry.fingerprint("prompt with private facts")

        self.assertEqual(len(actor_ref), 24)
        self.assertEqual(len(cache_ref), 24)
        self.assertNotIn("customer", actor_ref)
        self.assertNotIn("private", cache_ref)

    def test_json_log_redacts_sensitive_fields_and_keeps_safe_references(self):
        record = logging.LogRecord(
            "app.test", logging.ERROR, __file__, 1, "draft.failed", (), None
        )
        record.client = "customer-123"
        record.actor_ref = "a" * 24
        record.cache_ref = "b" * 24
        record.error_type = "ValueError"

        rendered = telemetry.JsonFormatter().format(record)
        data = json.loads(rendered)

        self.assertNotIn("client", data)
        self.assertNotIn("customer-123", rendered)
        self.assertEqual(data["actor_ref"], "a" * 24)
        self.assertEqual(data["cache_ref"], "b" * 24)

    def test_json_log_includes_stack_trace_when_exc_info_is_attached(self):
        try:
            raise RuntimeError("boom-secret-detail")
        except RuntimeError:
            import sys
            record = logging.LogRecord(
                "app.test", logging.ERROR, __file__, 42, "http.unhandled", (), sys.exc_info()
            )
        data = json.loads(telemetry.JsonFormatter().format(record))
        self.assertEqual(data["exc_type"], "RuntimeError")
        self.assertIn("stack_trace", data)
        self.assertIn("test_json_log_includes_stack_trace_when_exc_info_is_attached", data["stack_trace"])


if __name__ == "__main__":
    unittest.main()
