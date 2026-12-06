import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.store import Store
from shop import service


class ApiTests(unittest.TestCase):
    def test_home_page_has_a_slot_for_workflow_error_reason(self):
        with tempfile.TemporaryDirectory(prefix="pr9-api-") as directory:
            with patch.dict(
                os.environ,
                {
                    "RUNS_DIR": directory,
                    "SESSION_SECRET": "test-session-secret",
                },
            ):
                from app.main import create_app

                client = TestClient(
                    create_app(Store(Path(directory) / "api.sqlite3"))
                )
                response = client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn('id="runError"', response.text)

    def test_operator_queue_requires_session_authentication(self):
        with tempfile.TemporaryDirectory(prefix="pr9-api-") as directory:
            with patch.dict(
                os.environ,
                {
                    "RUNS_DIR": directory,
                    "SESSION_SECRET": "test-session-secret",
                    "OPERATOR_TOKEN": "test-operator-token",
                    "SHOP_FAILURE_RATE": "0",
                },
            ):
                from app.main import create_app

                client = TestClient(
                    create_app(Store(Path(directory) / "api.sqlite3"))
                )
                self.assertEqual(client.get("/api/operator/queue").status_code, 403)
                self.assertEqual(
                    client.post(
                        "/api/operator/login",
                        json={"token": "wrong-token"},
                    ).status_code,
                    401,
                )
                self.assertEqual(
                    client.post(
                        "/api/operator/login",
                        json={"token": "test-operator-token"},
                    ).status_code,
                    200,
                )
                self.assertEqual(client.get("/api/operator/queue").status_code, 200)

    def test_agent_rejects_whitespace_without_calling_model(self):
        service.reset()
        with tempfile.TemporaryDirectory(prefix="pr9-api-") as directory:
            with patch.dict(
                os.environ,
                {
                    "RUNS_DIR": directory,
                    "SESSION_SECRET": "test-session-secret",
                    "SHOP_FAILURE_RATE": "0",
                },
            ):
                from app.main import create_app, assistant

                with patch.object(assistant, "answer") as model:
                    client = TestClient(
                        create_app(Store(Path(directory) / "api.sqlite3"))
                    )
                    self.assertEqual(
                        client.post(
                            "/api/session",
                            json={"customer_id": "C-1001"},
                        ).status_code,
                        200,
                    )
                    response = client.post(
                        "/api/agent/start", json={"text": "   "}
                    )
                self.assertEqual(response.status_code, 422)
                model.assert_not_called()

    def test_double_operator_approval_returns_409_without_second_return(self):
        service.reset()
        with tempfile.TemporaryDirectory(prefix="pr9-api-") as directory:
            with patch.dict(
                os.environ,
                {
                    "RUNS_DIR": directory,
                    "SESSION_SECRET": "test-session-secret",
                    "OPERATOR_TOKEN": "test-operator-token",
                    "SHOP_TODAY": "2026-10-06",
                    "SHOP_FAILURE_RATE": "0",
                },
            ):
                from app import workflow
                from app.main import create_app

                store = Store(Path(directory) / "api.sqlite3")
                client = TestClient(create_app(store))
                client.post("/api/session", json={"customer_id": "C-1003"})
                client.post("/api/operator/login", json={"token": "test-operator-token"})

                intent = {
                    "intent": "return",
                    "order_id": "10412",
                    "item_query": "робот-пилосос",
                    "reason": "not_suitable",
                    "quantity": 1,
                    "multiple_actions": False,
                }
                meta = {"model": "test", "calls": 1, "total_tokens": 10, "estimated": False, "elapsed_seconds": 0.001}
                with (
                    patch.object(workflow.workflow_model, "parse_request", return_value=(intent, meta)),
                    patch.object(workflow.workflow_model, "write_reply", return_value=("Заявку R-5001 створено.", meta)),
                ):
                    started = client.post(
                        "/api/workflow/start",
                        json={"text": "Повернути пилосос із 10412"},
                    )
                    self.assertEqual(started.status_code, 200)
                    run_id = started.json()["id"]
                    self.assertEqual(started.json()["status"], "awaiting_operator")

                    first = client.post(
                        f"/api/operator/queue/{run_id}/decision",
                        json={"approved": True, "comment": "ok"},
                    )
                    second = client.post(
                        f"/api/operator/queue/{run_id}/decision",
                        json={"approved": True, "comment": "ok again"},
                    )
                self.assertEqual(first.status_code, 200)
                self.assertEqual(first.json()["status"], "completed")
                self.assertEqual(second.status_code, 409)
                self.assertEqual(len(service.list_returns("10412")), 1)


if __name__ == "__main__":
    unittest.main()
