"""Persistent workflow state shape and terminal-state helpers."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4


TERMINAL_STATES = {
    "completed",
    "needs_info",
    "handed_off",
    "rejected",
    "stopped",
    "failed",
}

ALLOWED_TRANSITIONS = {
    "processing": {
        "processing",
        "awaiting_operator",
        "completed",
        "needs_info",
        "handed_off",
        "rejected",
        "stopped",
        "failed",
    },
    "awaiting_operator": {"processing", "stopped", "failed"},
    "completed": {"completed"},
    "needs_info": {"needs_info"},
    "handed_off": {"handed_off"},
    "rejected": {"rejected"},
    "stopped": {"stopped"},
    "failed": {"failed"},
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_state(customer_id: str, text: str, mode: str = "workflow") -> dict:
    now = utc_now()
    return {
        "id": str(uuid4()),
        "customer_id": customer_id,
        "request_text": text,
        "mode": mode,
        "status": "processing",
        "created_at": now,
        "updated_at": now,
        "intent": None,
        "order_id": None,
        "item": None,
        "facts": {},
        "proposed_action": None,
        "action_result": None,
        "answer": None,
        "error": None,
        "limits": {
            "step_count": 0,
            "elapsed_seconds": 0.0,
            "tokens_used": 0,
            "tokens_estimated": False,
            "model_calls": 0,
            "model": None,
        },
        "steps": [],
    }


def add_step(
    state: dict,
    *,
    kind: str,
    name: str,
    status: str,
    received: object = None,
    returned: object = None,
    elapsed: float = 0.0,
) -> None:
    limits = state["limits"]
    limits["step_count"] += 1
    limits["elapsed_seconds"] = round(
        limits["elapsed_seconds"] + max(0.0, elapsed), 4
    )
    state["steps"].append(
        {
            "number": limits["step_count"],
            "type": kind,
            "name": name,
            "status": status,
            "received": received,
            "returned": returned,
            "elapsed_seconds": round(max(0.0, elapsed), 4),
            "created_at": utc_now(),
        }
    )
    state["updated_at"] = utc_now()
