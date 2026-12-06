"""Керування фоновими задачами генерації чернеток, реєстром станів та SSE-подіями.

Кожне замовлення створює `Draft` зі статусом `queued` і планується у спільному
пулі потоків `ThreadPoolExecutor`, не блокуючи HTTP-обробник. Стан і журнал
подій координуються через `DraftRegistry` з обмеженим зберіганням історії
(автоматичне прибирання найстаріших завершених чернеток) та гарантією
незмінності кінцевих статусів (`done`, `failed`, `cancelled`).
"""

from __future__ import annotations

import datetime
import logging
import os
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Iterator

from .drafting import build_request, check
from .gateway import generate
from .providers.base import ProviderError

TERMINAL = frozenset({"done", "failed", "cancelled"})
MAX_HISTORY = max(20, int(os.getenv("DRAFTS_MAX_HISTORY", "200")))
WORKER_POOL_SIZE = max(4, int(os.getenv("DRAFTS_WORKERS", "8")))

_logger = logging.getLogger(__name__)


class DraftNotFoundError(KeyError):
    """Чернетку з таким ідентифікатором не знайдено."""


class DraftConflictError(ValueError):
    """Дія суперечить поточному кінцевому стану чернетки."""


@dataclass
class Draft:
    """Стан фонової генерації однієї чернетки."""

    draft_id: str
    request_id: str
    client: str
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    status: str = "queued"
    text: str = ""
    attempts: int = 0
    provider: str | None = None
    model: str | None = None
    fallback: bool = False
    error: dict | None = None
    usage: dict | None = None
    elapsed: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""
    events: list[dict] = field(default_factory=list)
    cancel_event: threading.Event = field(default_factory=threading.Event)


def _timestamp() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


class DraftRegistry:
    """Потокобезпечний реєстр чернеток із журналом подій і обмеженням памʼяті."""

    def __init__(self, max_history: int = MAX_HISTORY) -> None:
        self._max_history = max_history
        self._lock = threading.Lock()
        self.condition = threading.Condition(self._lock)
        self.items: dict[str, Draft] = {}
        self.order: deque[str] = deque()

    def create(self, request_id: str, client: str, trace_id: str | None = None) -> Draft:
        now = _timestamp()
        draft = Draft(
            draft_id=uuid.uuid4().hex[:8],
            request_id=request_id,
            client=client,
            trace_id=trace_id or uuid.uuid4().hex,
            created_at=now,
            updated_at=now,
        )
        with self.condition:
            self.items[draft.draft_id] = draft
            self.order.appendleft(draft.draft_id)
            self._prune_locked()
            self.condition.notify_all()
        return draft

    def get(self, draft_id: str) -> Draft | None:
        with self.condition:
            return self.items.get(draft_id)

    def recent(self, limit: int = 50) -> list[Draft]:
        with self.condition:
            ids = list(self.order)[:limit]
            return [self.items[did] for did in ids if did in self.items]

    def append_event(self, draft: Draft, event: str, data: dict | None = None) -> None:
        with self.condition:
            self._push_event_locked(draft, event, data or {})

    def _push_event_locked(self, draft: Draft, event: str, data: dict) -> None:
        draft.events.append({
            "id": len(draft.events) + 1,
            "event": event,
            "data": data,
        })
        draft.updated_at = _timestamp()
        self.condition.notify_all()

    def _prune_locked(self) -> None:
        if len(self.order) <= self._max_history:
            return
        kept: deque[str] = deque()
        to_drop = len(self.order) - self._max_history
        for did in reversed(self.order):
            draft = self.items.get(did)
            if to_drop > 0 and draft is not None and draft.status in TERMINAL:
                self.items.pop(did, None)
                to_drop -= 1
            else:
                kept.appendleft(did)
        self.order = kept

    def subscribe(self, draft_id: str, since: int = 0, heartbeat: float = 15.0) -> Iterator[dict | None]:
        cursor = max(0, int(since))
        while True:
            with self.condition:
                draft = self.items.get(draft_id)
                if draft is None:
                    return
                batch = draft.events[cursor:]
                if not batch:
                    if draft.status in TERMINAL:
                        return
                    self.condition.wait(timeout=heartbeat)
                    draft = self.items.get(draft_id)
                    if draft is None:
                        return
                    batch = draft.events[cursor:]
            if not batch:
                yield None
                continue
            for item in batch:
                yield item
            cursor += len(batch)

    def clear(self) -> None:
        with self.condition:
            self.items.clear()
            self.order.clear()
            self.condition.notify_all()


_registry = DraftRegistry()
_executor = ThreadPoolExecutor(max_workers=WORKER_POOL_SIZE, thread_name_prefix="draft-worker")

# Збережені посилання для сумісності з ізоляцією стану у тестах.
_drafts = _registry.items
_order = _registry.order
_changed = _registry.condition


def new_draft(request_id: str, client: str, trace_id: str | None = None) -> Draft:
    return _registry.create(request_id, client, trace_id=trace_id)


def get(draft_id: str) -> Draft | None:
    return _registry.get(draft_id)


def list_drafts(limit: int = 50) -> list[Draft]:
    return _registry.recent(limit)


def emit(draft: Draft, event: str, data: dict | None = None) -> None:
    _registry.append_event(draft, event, data)


def subscribe(draft_id: str, since: int = 0, heartbeat: float = 15.0) -> Iterator[dict | None]:
    return _registry.subscribe(draft_id, since=since, heartbeat=heartbeat)


def _execute_draft(draft: Draft, sample: dict) -> None:
    started = time.perf_counter()

    def mark_failed(kind: str, message: str, retryable: bool) -> None:
        with _registry.condition:
            if draft.status in TERMINAL:
                return
            draft.status = "failed"
            draft.elapsed["total"] = round(time.perf_counter() - started, 3)
            draft.error = {
                "kind": kind,
                "message": message,
                "retryable": retryable,
                "request_id": draft.trace_id,
            }
            _registry._push_event_locked(draft, "error", draft.error)
        _logger.warning(
            "draft_failed id=%s request=%s trace=%s kind=%s retryable=%s attempts=%d total=%.3fs",
            draft.draft_id,
            draft.request_id,
            draft.trace_id,
            kind,
            retryable,
            draft.attempts,
            draft.elapsed.get("total", 0.0),
        )

    try:
        with _registry.condition:
            if draft.cancel_event.is_set() or draft.status in TERMINAL:
                return
            draft.status = "running"
            _registry._push_event_locked(draft, "status", {"status": "running"})

        model_request = build_request(sample)

        def handle_delta(chunk_text: str) -> None:
            if not chunk_text:
                return
            with _registry.condition:
                if draft.status != "running" or draft.cancel_event.is_set():
                    return
                if "first_token" not in draft.elapsed:
                    draft.elapsed["first_token"] = round(time.perf_counter() - started, 3)
                draft.text += chunk_text
                _registry._push_event_locked(draft, "delta", {"text": chunk_text})

        def handle_status(info: dict) -> None:
            with _registry.condition:
                if draft.status in TERMINAL or draft.cancel_event.is_set():
                    return
                if info.get("status") in {"queued", "running"}:
                    draft.status = info["status"]
                if "attempt" in info and not info.get("retry") and not info.get("done"):
                    draft.attempts += 1
                if info.get("provider"):
                    draft.provider = str(info["provider"])
                if "fallback" in info:
                    draft.fallback = bool(info["fallback"])
                if info.get("reset"):
                    draft.text = ""
                    draft.elapsed.pop("first_token", None)
                _registry._push_event_locked(draft, "status", dict(info))

        result = generate(
            model_request,
            handle_delta,
            handle_status,
            draft.cancel_event.is_set,
        )
        warnings = check(result.text, sample)

        with _registry.condition:
            if draft.status in TERMINAL or draft.cancel_event.is_set():
                return
            draft.text = result.text
            draft.provider = result.provider
            draft.model = result.model
            draft.usage = result.usage
            draft.warnings = warnings
            draft.elapsed["total"] = round(time.perf_counter() - started, 3)
            draft.status = "done"
            _registry._push_event_locked(
                draft,
                "done",
                {
                    "text": draft.text,
                    "provider": draft.provider,
                    "model": draft.model,
                    "usage": draft.usage or {},
                    "elapsed": dict(draft.elapsed),
                    "attempts": draft.attempts,
                    "fallback": draft.fallback,
                    "warnings": list(draft.warnings),
                },
            )
        _logger.info(
            "draft_done id=%s request=%s trace=%s provider=%s model=%s fallback=%s attempts=%d first=%.3fs total=%.3fs",
            draft.draft_id,
            draft.request_id,
            draft.trace_id,
            draft.provider,
            draft.model,
            draft.fallback,
            draft.attempts,
            draft.elapsed.get("first_token", 0.0),
            draft.elapsed.get("total", 0.0),
        )

    except ProviderError as err:
        if err.kind == "cancelled":
            with _registry.condition:
                if draft.status not in TERMINAL:
                    draft.status = "cancelled"
                    draft.elapsed["total"] = round(time.perf_counter() - started, 3)
                    _registry._push_event_locked(draft, "cancelled", {})
            return
        mark_failed(err.kind, err.message, err.retryable)

    except Exception as exc:  # noqa: BLE001 — жоден виняток не залишає чернетку в running
        _logger.exception("unhandled draft worker exception id=%s type=%s", draft.draft_id, type(exc).__name__)
        mark_failed("internal_error", "Під час підготовки чернетки сталася внутрішня помилка.", False)


# Збережена назва внутрішньої функції для unit-тестів.
_run_draft = _execute_draft


def start(sample: dict, client: str, trace_id: str | None = None) -> Draft:
    """Зареєструвати нову чернетку й поставити генерацію у пул фонових задач."""
    request_id = str(sample.get("id", uuid.uuid4().hex))
    draft = new_draft(request_id, client, trace_id=trace_id)
    try:
        _executor.submit(_execute_draft, draft, sample)
    except RuntimeError as exc:
        with _registry.condition:
            draft.status = "failed"
            draft.error = {
                "kind": "internal_error",
                "message": "Не вдалося запланувати фонову генерацію.",
                "retryable": False,
                "request_id": draft.trace_id,
            }
            _registry._push_event_locked(draft, "error", draft.error)
        raise RuntimeError("Пул фонових задач недоступний.") from exc
    return draft


def cancel(draft_id: str) -> Draft:
    """Скасувати активну чернетку; завершену або невідому відхилити контрольовано."""
    with _registry.condition:
        draft = _registry.items.get(draft_id)
        if draft is None:
            raise DraftNotFoundError("Чернетку не знайдено.")
        if draft.status in TERMINAL:
            raise DraftConflictError(f"Чернетку у стані '{draft.status}' вже не можна скасувати.")

        draft.cancel_event.set()
        draft.status = "cancelled"
        _registry._push_event_locked(draft, "cancelled", {})
        _logger.info("draft_cancelled id=%s request=%s trace=%s", draft.draft_id, draft.request_id, draft.trace_id)
        return draft
