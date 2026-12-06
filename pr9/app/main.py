"""FastAPI boundary for customer sessions, workflow runs, and operator review."""

from __future__ import annotations

import hmac
import logging
import os
import secrets
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.middleware.sessions import SessionMiddleware

from shop import service

from . import assistant, workflow
from .store import (
    DuplicateDecision,
    InvalidTransition,
    MissingRun,
    Store,
    StoreError,
)


ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
logger = logging.getLogger(__name__)


class CustomerSelection(BaseModel):
    customer_id: str = Field(min_length=1, max_length=32)


class NewRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


class OperatorLogin(BaseModel):
    token: str = Field(min_length=1, max_length=500)


class Decision(BaseModel):
    approved: bool
    comment: str = Field(default="", max_length=500)


def create_app(store: Store | None = None) -> FastAPI:
    application = FastAPI(title="ПР9 — workflow звернень")
    application.state.workflow_store = store or workflow.get_store()
    session_secret = os.getenv("SESSION_SECRET")
    if not session_secret:
        session_secret = secrets.token_urlsafe(32)
        logger.warning("SESSION_SECRET is unset; using an ephemeral development key.")
    application.add_middleware(
        SessionMiddleware,
        secret_key=session_secret,
        same_site="lax",
        https_only=os.getenv("SESSION_HTTPS_ONLY", "false").strip().casefold()
        in {"1", "true", "yes", "on"},
        max_age=60 * 60 * 12,
    )

    @application.get("/")
    def index():
        return FileResponse(ROOT / "app" / "templates" / "index.html")

    @application.get("/api/customers")
    def customers():
        return service.list_customers()

    @application.get("/api/session")
    def current_session(request: Request):
        return {
            "customer_id": request.session.get("customer_id"),
            "operator": bool(request.session.get("operator")),
        }

    @application.post("/api/session")
    def select_customer(body: CustomerSelection, request: Request):
        customer = next(
            (
                item
                for item in service.list_customers()
                if item["customer_id"] == body.customer_id
            ),
            None,
        )
        if customer is None:
            raise HTTPException(status_code=404, detail="Клієнта не знайдено.")
        request.session.clear()
        request.session["customer_id"] = customer["customer_id"]
        return {"customer": customer}

    @application.post("/api/operator/login")
    def operator_login(body: OperatorLogin, request: Request):
        expected = os.getenv("OPERATOR_TOKEN", "")
        if not expected:
            raise HTTPException(
                status_code=503,
                detail="Операторський доступ не налаштовано. Задайте OPERATOR_TOKEN.",
            )
        if not hmac.compare_digest(body.token, expected):
            raise HTTPException(status_code=401, detail="Невірний операторський токен.")
        request.session["operator"] = True
        return {"operator": True}

    @application.post("/api/operator/logout")
    def operator_logout(request: Request):
        request.session.pop("operator", None)
        return {"operator": False}

    def require_customer(request: Request) -> str:
        customer_id = request.session.get("customer_id")
        if not isinstance(customer_id, str):
            raise HTTPException(status_code=401, detail="Спочатку виберіть клієнта.")
        return customer_id

    def require_operator(request: Request) -> None:
        if request.session.get("operator") is not True:
            raise HTTPException(status_code=403, detail="Потрібне підтвердження оператора.")

    @application.post("/api/workflow/start")
    def start_workflow(body: NewRequest, request: Request):
        customer_id = require_customer(request)
        try:
            return workflow.start(
                customer_id,
                body.text,
                store=application.state.workflow_store,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except StoreError as exc:
            logger.exception("Workflow state persistence failed.")
            raise HTTPException(status_code=503, detail="Не вдалося зберегти звернення.") from exc

    @application.post("/api/agent/start")
    def start_agent(body: NewRequest, request: Request):
        customer_id = require_customer(request)
        if not body.text.strip():
            raise HTTPException(status_code=422, detail="Текст звернення не може бути порожнім.")
        selected_store: Store = application.state.workflow_store
        from .state import add_step, new_state

        state = new_state(customer_id, body.text.strip(), mode="agent")
        selected_store.create_run(state)
        try:
            result = assistant.answer(customer_id, body.text, mode="api")
            for call in result.get("calls", []):
                add_step(
                    state,
                    kind="tool",
                    name=call.get("name", "agent_tool"),
                    status=call.get("status", "unknown"),
                    received=call.get("arguments"),
                    returned=call.get("result"),
                    elapsed=float(call.get("elapsed", 0)),
                )
            state["answer"] = result.get("answer")
            state["status"] = (
                "completed"
                if result.get("stopped") == "answer"
                else "stopped"
            )
            state["limits"].update(
                {
                    "model_calls": int(result.get("rounds", 0)),
                    "model": result.get("model"),
                    "tokens_used": int(
                        result.get("usage", {}).get("total_tokens", 0)
                    ),
                }
            )
            add_step(
                state,
                kind="model",
                name="agent_answer",
                status="ok" if state["status"] == "completed" else "stopped",
                returned=state["answer"],
                elapsed=float(result.get("elapsed", {}).get("model", 0)),
            )
        except (
            assistant.llm.LLMServiceError,
            assistant.ShopUnavailableError,
            assistant.ShopTimeoutError,
            ValueError,
        ) as exc:
            logger.warning("Agent run failed: %s", type(exc).__name__)
            state["status"] = "failed"
            state["error"] = {"code": type(exc).__name__, "message": str(exc)}
            state["answer"] = "Не вдалося завершити автоматичну відповідь. Звернення передано оператору."
            add_step(
                state,
                kind="model",
                name="agent_answer",
                status="failed",
                returned={"error": type(exc).__name__},
            )
        selected_store.mutate(
            state["id"],
            lambda current: current.update(state),
            allowed_statuses={"processing"},
        )
        return selected_store.get_run(state["id"])

    @application.get("/api/runs")
    def list_runs(request: Request):
        customer_id = require_customer(request)
        return application.state.workflow_store.list_runs(customer_id)

    @application.get("/api/runs/{run_id}")
    def get_run(run_id: str, request: Request):
        customer_id = request.session.get("customer_id")
        operator = request.session.get("operator") is True
        if not customer_id and not operator:
            raise HTTPException(status_code=401, detail="Потрібна активна сесія.")
        try:
            state = application.state.workflow_store.get_run(run_id)
        except MissingRun as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if not operator and state["customer_id"] != customer_id:
            raise HTTPException(status_code=404, detail="Звернення не знайдено.")
        return state

    @application.get("/api/operator/queue")
    def operator_queue(request: Request):
        require_operator(request)
        return application.state.workflow_store.list_pending()

    @application.post("/api/operator/queue/{run_id}/decision")
    def decide(run_id: str, body: Decision, request: Request):
        require_operator(request)
        try:
            return workflow.resume(
                run_id,
                approved=body.approved,
                comment=body.comment,
                operator_id="operator",
                store=application.state.workflow_store,
            )
        except MissingRun as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (DuplicateDecision, InvalidTransition) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except StoreError as exc:
            logger.exception("Operator decision could not be persisted.")
            raise HTTPException(status_code=503, detail="Не вдалося зберегти рішення.") from exc

    @application.post("/api/reset")
    def reset_shop(request: Request):
        require_operator(request)
        service.reset()
        return {"reset": True, "workflow_state_preserved": True}

    return application


app = create_app()
