import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from app import main, store, workflow
from app.state import Run


class WorkflowAuthorizationTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.directory_patches = (
            patch.object(store, "RUNS_DIR", Path(self.temporary_directory.name)),
            patch.object(
                store,
                "DB_PATH",
                Path(self.temporary_directory.name) / "workflow.sqlite3",
            ),
            patch.object(main, "OPERATOR_TOKEN", "operator-test-token"),
        )
        for directory_patch in self.directory_patches:
            directory_patch.start()
        self.client = TestClient(main.app)

    def tearDown(self):
        for directory_patch in reversed(self.directory_patches):
            directory_patch.stop()
        self.temporary_directory.cleanup()

    def _select_customer(self):
        response = self.client.post(
            "/api/session",
            json={"customer_id": "C-1001"},
        )
        self.assertEqual(response.status_code, 200)

    def _login_operator(self):
        response = self.client.post(
            "/api/operator/session",
            json={"token": "operator-test-token"},
        )
        self.assertEqual(response.status_code, 200)

    def test_request_identity_is_taken_from_session_not_request_body(self):
        anonymous = self.client.post(
            "/api/requests",
            json={"text": "Де моє замовлення?"},
        )
        self.assertEqual(anonymous.status_code, 401)

        self._select_customer()
        spoofed = self.client.post(
            "/api/requests",
            json={
                "customer_id": "C-1002",
                "text": "Де чуже замовлення?",
            },
        )
        self.assertEqual(spoofed.status_code, 422)

        run = Run(
            run_id=uuid4().hex,
            customer_id="C-1001",
            text="Де моє замовлення?",
            status="done",
            reply="Знайшов.",
        )
        with patch.object(main.workflow, "start", return_value=run) as start:
            response = self.client.post(
                "/api/requests",
                json={"text": "Де моє замовлення?"},
            )

        self.assertEqual(response.status_code, 200)
        start.assert_called_once_with("Де моє замовлення?", "C-1001")

    def test_operator_only_routes_reject_customer_and_anonymous_sessions(self):
        self._select_customer()
        with patch.object(main.service, "reset") as reset:
            self.assertEqual(self.client.post("/api/reset").status_code, 403)
            self.assertEqual(self.client.get("/api/runs").status_code, 403)
            self.assertEqual(
                self.client.get(f"/api/runs/{uuid4().hex}").status_code,
                403,
            )
            reset.assert_not_called()

    def test_operator_login_unlocks_queue_and_reset(self):
        invalid = self.client.post(
            "/api/operator/session",
            json={"token": "wrong-token"},
        )
        self.assertEqual(invalid.status_code, 401)

        self._login_operator()
        self.assertEqual(self.client.get("/api/runs").status_code, 200)
        with patch.object(main.service, "reset") as reset:
            response = self.client.post("/api/reset")

        self.assertEqual(response.status_code, 200)
        reset.assert_called_once()

    def test_operator_is_required_before_decision_is_processed(self):
        with patch.object(workflow, "resume") as resume:
            response = self.client.post(
                f"/api/runs/{uuid4().hex}/decision",
                json={"approve": True},
            )

        self.assertEqual(response.status_code, 403)
        resume.assert_not_called()


if __name__ == "__main__":
    unittest.main()
