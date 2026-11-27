
from dataclasses import asdict
import logging
import os
from pathlib import Path
import secrets
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi import Request
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.sessions import SessionMiddleware

from shop import service

from . import assistant, llm, store, workflow

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=ENV_PATH)

app = FastAPI(title="Звернення клієнтів — ПР9")
logger = logging.getLogger(__name__)

configured_session_secret = os.getenv("SESSION_SECRET")
if not configured_session_secret:
    logger.warning(
        "SESSION_SECRET is unset; using an ephemeral development-only session key."
    )
session_secret = configured_session_secret or secrets.token_urlsafe(32)
OPERATOR_TOKEN = os.getenv("OPERATOR_TOKEN", "")
app.add_middleware(
    SessionMiddleware,
    secret_key=session_secret,
    same_site="lax",
    https_only=os.getenv("SESSION_HTTPS_ONLY", "false").strip().casefold()
    in {"1", "true", "yes", "on"},
)

INDEX_PAGE = Path(__file__).parent / "templates" / "index.html"


class RequestIn(BaseModel):
    """Нове звернення; клієнт береться лише зі signed session."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(max_length=2001)
    mode: Literal["workflow", "agent"] = "workflow"


class CustomerSessionIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(pattern=r"^C-[0-9]{4,12}$")


class OperatorLoginIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    token: str = Field(min_length=1, max_length=512)


class DecisionIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    """Рішення оператора щодо дії, яка чекає підтвердження."""

    approve: bool
    comment: str = Field(default="", max_length=500)


def run_to_dict(run: workflow.Run) -> dict:
    """Перетворити стан звернення на те, що піде на сторінку."""
    data = asdict(run)
    data["mode"] = "workflow"
    data["limits"] = workflow.limits()
    return data


def answer_to_dict(result: assistant.Answer) -> dict:
    """Перетворити результат агента з ПР8 на те, що піде на сторінку.

    Якщо в ПР8 ви змінили склад `Answer` чи `ToolTrace`, перенесіть
    сюди й свою `answer_to_dict` з `pr8/app/main.py`.
    """
    return {
        "mode": "agent",
        "answer": result.text,
        "calls": [asdict(call) for call in result.calls],
        "rounds": result.rounds,
        "stopped": result.stopped,
        "model": result.model,
        "elapsed": result.elapsed,
        "usage": result.usage,
    }


def _require_customer(request: Request) -> str:
    customer_id = request.session.get("customer_id")
    if not isinstance(customer_id, str):
        raise HTTPException(
            status_code=401,
            detail="Виберіть клієнта в демонстраційній сесії перед запитом.",
        )
    return customer_id


def _require_operator(request: Request) -> None:
    if request.session.get("operator") is not True:
        raise HTTPException(
            status_code=403,
            detail="Для цієї операції потрібна сесія оператора.",
        )


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    """Віддати сторінку."""
    return INDEX_PAGE.read_text(encoding="utf-8")


@app.on_event("startup")
def recover_interrupted_runs() -> None:
    store.recover_interrupted()


@app.get("/api/customers")
def api_customers() -> list[dict]:
    """Клієнти, від імені яких можна «увійти» на сторінці."""
    return service.list_customers()


@app.get("/api/session")
def api_get_session(request: Request) -> dict:
    customer_id = request.session.get("customer_id")
    return {
        "customer_id": customer_id if isinstance(customer_id, str) else None,
        "operator": request.session.get("operator") is True,
    }


@app.post("/api/session")
def api_set_session(payload: CustomerSessionIn, request: Request) -> dict:
    try:
        service.get_customer(payload.customer_id)
    except service.NotFound as exc:
        raise HTTPException(status_code=404, detail="Клієнта не знайдено.") from exc
    except service.Unavailable as exc:
        raise HTTPException(
            status_code=503,
            detail="Сервіс магазину тимчасово недоступний. Спробуйте пізніше.",
        ) from exc
    request.session["customer_id"] = payload.customer_id
    return {"customer_id": payload.customer_id}


@app.post("/api/operator/session")
def api_operator_session(payload: OperatorLoginIn, request: Request) -> dict:
    if not OPERATOR_TOKEN:
        raise HTTPException(
            status_code=503,
            detail="Операторський доступ не налаштовано: задайте OPERATOR_TOKEN.",
        )
    if not secrets.compare_digest(
        payload.token.encode("utf-8"), OPERATOR_TOKEN.encode("utf-8")
    ):
        raise HTTPException(status_code=401, detail="Невірний токен оператора.")
    request.session["operator"] = True
    return {"operator": True}


@app.post("/api/reset")
def api_reset(request: Request) -> dict:
    """Повернути дані магазину до початкового стану: створені повернення
    й скасування зникають. Збережені звернення не зачіпаються — їх
    видаляйте з `RUNS_DIR` самі, якщо потрібно."""
    _require_operator(request)
    service.reset()
    return {"ok": True}


@app.post("/api/requests")
def api_create(payload: RequestIn, request: Request) -> dict:
    """Прийняти звернення й обробити його обраним способом.

    Workflow повертає стан звернення (див. `run_to_dict`), агент —
    відповідь і журнал викликів, як у ПР8 (див. `answer_to_dict`).

    Workflow-помилки зберігаються як контрольовані стани звернення;
    некоректний запит або невідомий клієнт отримують відповідний HTTP-код.
    """
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Звернення не може бути порожнім.")
    if len(text) > 2000:
        raise HTTPException(status_code=400, detail="Звернення занадто довге.")
    customer_id = _require_customer(request)
    try:
        service.get_customer(customer_id)
    except service.NotFound as exc:
        raise HTTPException(status_code=404, detail="Клієнта не знайдено.") from exc
    except service.Unavailable as exc:
        raise HTTPException(
            status_code=503,
            detail="Сервіс магазину тимчасово недоступний. Спробуйте пізніше.",
        ) from exc

    if payload.mode == "agent":
        try:
            return answer_to_dict(assistant.answer(text, customer_id))
        except llm.LLMError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    return run_to_dict(workflow.start(text, customer_id))


@app.get("/api/runs")
def api_runs(request: Request, status: str | None = None) -> list[dict]:
    """Звернення, оброблені workflow, — усі або з певним статусом.

    Черга оператора на сторінці — це `?status=awaiting_approval`. Якщо
    ваш статус очікування називається інакше, змініть його в сторінці.
    """
    _require_operator(request)
    return [run_to_dict(run) for run in store.list_runs(status)]


@app.get("/api/runs/{run_id}")
def api_run(run_id: str, request: Request) -> dict:
    """Return one saved run, or 404 when it does not exist."""
    _require_operator(request)
    run = store.load(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Звернення не знайдено.")
    return run_to_dict(run)


@app.post("/api/runs/{run_id}/decision")
def api_decision(run_id: str, payload: DecisionIn, request: Request) -> dict:
    """Рішення оператора: підтвердити чи відхилити дію.

    Повторне рішення не запускає дію вдруге: повертається поточний стан.
    """
    _require_operator(request)
    try:
        return run_to_dict(workflow.resume(run_id, payload.approve, payload.comment))
    except workflow.RunNotFound as exc:
        raise HTTPException(status_code=404, detail="Звернення не знайдено.") from exc
    except Exception as exc:
        logger.exception("Помилка рішення оператора для %s", run_id)
        raise HTTPException(status_code=500, detail="Не вдалося зберегти рішення оператора.") from exc
