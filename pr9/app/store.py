"""SQLite persistence for workflow runs and idempotent operator actions."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Callable, Generator

from .state import ALLOWED_TRANSITIONS, utc_now


ROOT = Path(__file__).resolve().parents[1]
DB_FILENAME = "workflow-pr9-v1.sqlite3"


class StoreError(RuntimeError):
    pass


class MissingRun(StoreError):
    pass


class InvalidTransition(StoreError):
    pass


class DuplicateDecision(StoreError):
    pass


class Store:
    def __init__(self, path: str | Path | None = None):
        if path is None:
            configured = Path(os.getenv("RUNS_DIR", "state"))
            directory = configured if configured.is_absolute() else ROOT / configured
            directory.mkdir(parents=True, exist_ok=True)
            self.path = directory / DB_FILENAME
        else:
            self.path = Path(path)
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.path, timeout=10, isolation_level=None
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=10000")
        return connection

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS workflow_runs (
                    id TEXT PRIMARY KEY,
                    customer_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    version INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS workflow_runs_customer
                    ON workflow_runs(customer_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS workflow_runs_status
                    ON workflow_runs(status, created_at);
                CREATE TABLE IF NOT EXISTS workflow_actions (
                    idempotency_key TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL REFERENCES workflow_runs(id),
                    status TEXT NOT NULL,
                    action_json TEXT NOT NULL,
                    result_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def _dump(state: dict) -> str:
        return json.dumps(state, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def _load(value: str) -> dict:
        return json.loads(value)

    def create_run(self, state: dict) -> dict:
        now = utc_now()
        state = deepcopy(state)
        state["created_at"] = now
        state["updated_at"] = now
        with self._connection() as connection:
            connection.execute(
                """INSERT INTO workflow_runs
                   (id, customer_id, status, state_json, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    state["id"],
                    state["customer_id"],
                    state["status"],
                    self._dump(state),
                    now,
                    now,
                ),
            )
        return state

    def get_run(self, run_id: str) -> dict:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT state_json FROM workflow_runs WHERE id=?", (run_id,)
            ).fetchone()
        if row is None:
            raise MissingRun("Звернення не знайдено.")
        return self._load(row["state_json"])

    def list_runs(self, customer_id: str | None = None) -> list[dict]:
        with self._connection() as connection:
            if customer_id is None:
                rows = connection.execute(
                    """SELECT state_json FROM workflow_runs
                       ORDER BY created_at DESC"""
                ).fetchall()
            else:
                rows = connection.execute(
                    """SELECT state_json FROM workflow_runs
                       WHERE customer_id=? ORDER BY created_at DESC""",
                    (customer_id,),
                ).fetchall()
        return [self._load(row["state_json"]) for row in rows]

    def list_pending(self) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT state_json FROM workflow_runs
                   WHERE status='awaiting_operator'
                   ORDER BY created_at"""
            ).fetchall()
        return [self._load(row["state_json"]) for row in rows]

    def mutate(
        self,
        run_id: str,
        update: Callable[[dict], None],
        *,
        allowed_statuses: set[str] | None = None,
    ) -> dict:
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """SELECT state_json, status FROM workflow_runs WHERE id=?""",
                (run_id,),
            ).fetchone()
            if row is None:
                connection.rollback()
                raise MissingRun("Звернення не знайдено.")
            if allowed_statuses and row["status"] not in allowed_statuses:
                connection.rollback()
                raise InvalidTransition(
                    f"Дію неможливо виконати зі статусу {row['status']}."
                )
            state = self._load(row["state_json"])
            old_status = state["status"]
            update(state)
            new_status = state["status"]
            if new_status not in ALLOWED_TRANSITIONS.get(old_status, set()):
                connection.rollback()
                raise InvalidTransition(
                    f"Заборонений перехід {old_status} → {new_status}."
                )
            state["updated_at"] = utc_now()
            connection.execute(
                """UPDATE workflow_runs
                   SET status=?, state_json=?, version=version+1, updated_at=?
                   WHERE id=?""",
                (new_status, self._dump(state), state["updated_at"], run_id),
            )
            connection.commit()
        return state

    def reserve_action(
        self, run_id: str, idempotency_key: str, action: dict, state: dict
    ) -> dict:
        now = utc_now()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT * FROM workflow_actions WHERE idempotency_key=?",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                connection.commit()
                return dict(existing)
            run_row = connection.execute(
                "SELECT status FROM workflow_runs WHERE id=?", (run_id,)
            ).fetchone()
            if run_row is None:
                connection.rollback()
                raise MissingRun("Звернення не знайдено.")
            if run_row["status"] != "processing":
                connection.rollback()
                raise InvalidTransition("Звернення вже не обробляється.")
            persisted = deepcopy(state)
            persisted["updated_at"] = now
            connection.execute(
                """INSERT INTO workflow_actions
                   (idempotency_key, run_id, status, action_json,
                    created_at, updated_at)
                   VALUES (?, ?, 'pending', ?, ?, ?)""",
                (
                    idempotency_key,
                    run_id,
                    self._dump(action),
                    now,
                    now,
                ),
            )
            connection.execute(
                """UPDATE workflow_runs
                   SET status='awaiting_operator', state_json=?, version=version+1,
                       updated_at=? WHERE id=? AND status='processing'""",
                (self._dump(persisted), now, run_id),
            )
            connection.commit()
        return {
            "idempotency_key": idempotency_key,
            "run_id": run_id,
            "status": "pending",
            "action_json": self._dump(action),
            "result_json": None,
        }

    def get_action(self, idempotency_key: str) -> dict | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM workflow_actions WHERE idempotency_key=?",
                (idempotency_key,),
            ).fetchone()
        return dict(row) if row is not None else None

    def claim_decision(
        self,
        run_id: str,
        idempotency_key: str,
        approved: bool,
        operator_id: str,
        comment: str,
    ) -> tuple[dict, dict]:
        now = utc_now()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            run_row = connection.execute(
                "SELECT state_json, status FROM workflow_runs WHERE id=?",
                (run_id,),
            ).fetchone()
            action_row = connection.execute(
                "SELECT * FROM workflow_actions WHERE idempotency_key=?",
                (idempotency_key,),
            ).fetchone()
            if run_row is None or action_row is None:
                connection.rollback()
                raise MissingRun("Звернення або дія не знайдені.")
            if run_row["status"] != "awaiting_operator" or action_row["status"] != "pending":
                connection.rollback()
                raise DuplicateDecision("Рішення для цієї дії вже прийняте.")

            state = self._load(run_row["state_json"])
            next_action_status = "executing" if approved else "rejected"
            state["status"] = "processing"
            state["proposed_action"]["decision"] = {
                "approved": approved,
                "operator_id": operator_id,
                "comment": comment,
                "at": now,
            }
            state["steps"].append(
                {
                    "number": state["limits"]["step_count"] + 1,
                    "type": "human",
                    "name": "operator_decision",
                    "status": "approved" if approved else "rejected",
                    "received": {
                        "action": state["proposed_action"]["operation"],
                        "arguments": state["proposed_action"]["arguments"],
                    },
                    "returned": {"comment": comment},
                    "elapsed_seconds": 0.0,
                    "created_at": now,
                }
            )
            state["limits"]["step_count"] += 1
            state["updated_at"] = now
            connection.execute(
                """UPDATE workflow_actions SET status=?, updated_at=?
                   WHERE idempotency_key=? AND status='pending'""",
                (next_action_status, now, idempotency_key),
            )
            connection.execute(
                """UPDATE workflow_runs
                   SET status='processing', state_json=?, version=version+1,
                       updated_at=? WHERE id=? AND status='awaiting_operator'""",
                (self._dump(state), now, run_id),
            )
            connection.commit()
        action = dict(action_row)
        action["status"] = next_action_status
        return state, action

    def finish_action(
        self, idempotency_key: str, status: str, result: dict | None = None
    ) -> None:
        if status not in {"completed", "uncertain", "rejected"}:
            raise ValueError("Invalid action terminal status.")
        now = utc_now()
        with self._connection() as connection:
            cursor = connection.execute(
                """UPDATE workflow_actions
                   SET status=?, result_json=?, updated_at=?
                   WHERE idempotency_key=? AND status='executing'""",
                (
                    status,
                    self._dump(result) if result is not None else None,
                    now,
                    idempotency_key,
                ),
            )
            if cursor.rowcount != 1:
                raise DuplicateDecision("Дія вже завершена або не виконується.")

    def find_action(self, idempotency_key: str) -> dict | None:
        return self.get_action(idempotency_key)

    def list_actions(self, status: str) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM workflow_actions WHERE status=? ORDER BY created_at",
                (status,),
            ).fetchall()
        return [dict(row) for row in rows]

    def stop_pending_action(self, run_id: str, idempotency_key: str, reason: str) -> dict:
        now = utc_now()
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            run_row = connection.execute(
                "SELECT state_json, status FROM workflow_runs WHERE id=?",
                (run_id,),
            ).fetchone()
            action_row = connection.execute(
                "SELECT status FROM workflow_actions WHERE idempotency_key=?",
                (idempotency_key,),
            ).fetchone()
            if (
                run_row is None
                or run_row["status"] != "awaiting_operator"
                or action_row is None
                or action_row["status"] != "pending"
            ):
                connection.rollback()
                raise DuplicateDecision("Дію вже опрацьовано.")
            state = self._load(run_row["state_json"])
            state["status"] = "stopped"
            state["error"] = {"code": "limit", "message": reason}
            state["updated_at"] = now
            connection.execute(
                """UPDATE workflow_actions SET status='rejected', updated_at=?
                   WHERE idempotency_key=? AND status='pending'""",
                (now, idempotency_key),
            )
            connection.execute(
                """UPDATE workflow_runs
                   SET status='stopped', state_json=?, version=version+1,
                       updated_at=? WHERE id=? AND status='awaiting_operator'""",
                (self._dump(state), now, run_id),
            )
            connection.commit()
        return state
