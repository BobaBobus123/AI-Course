"""Надійний шлюз до AI-провайдерів: таймаути, повтори, одночасність і fallback.

Шлюз ізольований від предметної області та HTTP-рівня: він приймає абстрактний
`Request` і викликає лише контракт `providers.base.Provider`.
Потокове читання кожної спроби працює через окремий потік-читач і чергу
`queue.Queue`, що дає змогу незалежно контролювати три годинники:
1) `TIMEOUT` — таймаут однієї спроби (включно з очікуванням першого фрагмента),
2) `IDLE_TIMEOUT` — таймаут бездіяльності між фрагментами після старту потоку,
3) `TOTAL_TIMEOUT` — загальний бюджет часу на весь запит (черга, спроби, паузи, fallback).
"""

from __future__ import annotations

import logging
import os
import queue
import random
import threading
import time
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv

from .providers.base import Chunk, Provider, ProviderError, Request, Result
from .providers.mock import MockProvider
from .providers.openai_compat import OpenAICompatProvider

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

_logger = logging.getLogger(__name__)

PROVIDER = os.getenv("LLM_PROVIDER", "mock")
FALLBACK = os.getenv("LLM_FALLBACK", "none")

TIMEOUT = float(os.getenv("LLM_TIMEOUT", "20"))
IDLE_TIMEOUT = float(os.getenv("LLM_IDLE_TIMEOUT", "8"))
TOTAL_TIMEOUT = float(os.getenv("LLM_TOTAL_TIMEOUT", "45"))
MAX_ATTEMPTS = int(os.getenv("LLM_MAX_ATTEMPTS", "3"))
BACKOFF_BASE = float(os.getenv("LLM_BACKOFF_BASE", "0.5"))
BACKOFF_MAX = float(os.getenv("LLM_BACKOFF_MAX", "8"))
MAX_CONCURRENT = int(os.getenv("LLM_MAX_CONCURRENT", "2"))

MODEL = os.getenv("LLM_MODEL")
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "600"))

RETRYABLE_KINDS = frozenset({"timeout", "rate_limit", "unavailable"})

_concurrency_lock = threading.Lock()
_concurrency_limit = max(1, MAX_CONCURRENT)
_concurrency_sem = threading.BoundedSemaphore(_concurrency_limit)


def _get_semaphore() -> threading.BoundedSemaphore:
    """Повернути семафор актуальної місткості (коректно реагує на зміну MAX_CONCURRENT у тестах)."""
    global _concurrency_limit, _concurrency_sem
    desired = max(1, int(MAX_CONCURRENT))
    if desired != _concurrency_limit:
        with _concurrency_lock:
            if desired != _concurrency_limit:
                _concurrency_limit = desired
                _concurrency_sem = threading.BoundedSemaphore(desired)
    return _concurrency_sem


def settings() -> dict:
    """Безпечний знімок чинних параметрів шлюзу (без API-ключа)."""
    return {
        "provider": PROVIDER,
        "fallback": FALLBACK,
        "model": MODEL,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "timeout": TIMEOUT,
        "idle_timeout": IDLE_TIMEOUT,
        "total_timeout": TOTAL_TIMEOUT,
        "max_attempts": MAX_ATTEMPTS,
        "backoff_base": BACKOFF_BASE,
        "backoff_max": BACKOFF_MAX,
        "max_concurrent": MAX_CONCURRENT,
    }


def make_provider(name: str) -> Provider:
    """Створити екземпляр провайдера: `mock`, `openai` або іншу назву моделі на тому ж API."""
    if name == "mock":
        return MockProvider()

    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY", "")
    base_url = os.getenv("LLM_BASE_URL") or os.getenv(
        "OPENAI_BASE_URL",
        "https://integrate.api.nvidia.com/v1",
    )
    selected_model = MODEL if name == "openai" else name
    if not selected_model:
        raise ProviderError(
            "bad_request",
            "Не задано модель для основного провайдера (LLM_MODEL).",
            retryable=False,
            detail="missing_model",
        )
    return OpenAICompatProvider(
        base_url=base_url,
        api_key=api_key,
        model=selected_model,
        timeout=TIMEOUT,
    )


def _cancelled_error() -> ProviderError:
    return ProviderError("cancelled", "Генерацію скасовано оператором.", retryable=False)


def _budget_error(detail: str = "total_timeout") -> ProviderError:
    return ProviderError(
        "timeout",
        "Перевищено загальний бюджет часу на запит.",
        retryable=False,
        detail=detail,
    )


def _sleep_cancellable(seconds: float, is_cancelled: Callable[[], bool]) -> None:
    target = time.monotonic() + max(0.0, seconds)
    while True:
        if is_cancelled():
            raise _cancelled_error()
        remaining = target - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(0.05, remaining))


def _acquire_concurrency_slot(
    sem: threading.BoundedSemaphore,
    total_deadline: float,
    on_status: Callable[[dict], None],
    is_cancelled: Callable[[], bool],
) -> None:
    if is_cancelled():
        raise _cancelled_error()
    if sem.acquire(blocking=False):
        return

    on_status({
        "status": "queued",
        "detail": f"Усі {max(1, int(MAX_CONCURRENT))} слоти зайняті — очікування черги…",
    })
    wait_limit = min(total_deadline, time.monotonic() + max(0.05, TIMEOUT))
    while True:
        if is_cancelled():
            raise _cancelled_error()
        now = time.monotonic()
        if now >= total_deadline:
            raise _budget_error("concurrency_wait_budget")
        if now >= wait_limit:
            raise ProviderError(
                "unavailable",
                "Сервіс зайнятий іншими запитами. Спробуйте трохи пізніше.",
                retryable=True,
                detail="concurrency_slot_timeout",
            )
        if sem.acquire(timeout=min(0.05, wait_limit - now)):
            return


def _stream_with_watchdogs(
    provider: Provider,
    request: Request,
    on_delta: Callable[[str], None],
    is_cancelled: Callable[[], bool],
    total_deadline: float,
) -> tuple[Result, bool]:
    """Прочитати одну потокову спробу з трьома незалежними таймаутами.

    Повертає `(Result, emitted_any_text)`. Якщо сталася помилка, підіймає
    `ProviderError`, причому атрибут `emitted_text` позначає, чи вже
    надходили фрагменти тексту у цій спробі.
    """
    attempt_started = time.monotonic()
    attempt_deadline = min(total_deadline, attempt_started + max(0.01, TIMEOUT))
    stop_reader = threading.Event()
    inbox: queue.Queue[tuple[str, object]] = queue.Queue()

    def should_stop() -> bool:
        return stop_reader.is_set() or is_cancelled()

    def reader() -> None:
        stream_obj = None
        try:
            stream_obj = provider.stream(request, should_stop)
            for chunk in stream_obj:
                if should_stop():
                    return
                inbox.put(("chunk", chunk))
            inbox.put(("eof", None))
        except ProviderError as err:
            inbox.put(("error", err))
        except Exception as err:  # noqa: BLE001 — ізоляція невідомих збоїв провайдера
            _logger.warning("unexpected stream reader error: %s", type(err).__name__)
            inbox.put((
                "error",
                ProviderError(
                    "unknown",
                    "Несподіваний збій під час читання потоку.",
                    retryable=False,
                    detail=type(err).__name__,
                ),
            ))
        finally:
            close_fn = getattr(stream_obj, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception as close_err:  # noqa: BLE001
                    _logger.debug("stream close ignored: %s", type(close_err).__name__)

    worker = threading.Thread(target=reader, name="gateway-stream-reader", daemon=True)
    worker.start()

    fragments: list[str] = []
    usage: dict | None = None
    finish_reason: str | None = None
    got_first_chunk = False
    emitted_text = False
    last_chunk_at = attempt_started

    try:
        while True:
            if is_cancelled():
                raise _cancelled_error()

            now = time.monotonic()
            if now >= total_deadline:
                err = _budget_error("total_timeout_in_stream")
                err.emitted_text = emitted_text  # type: ignore[attr-defined]
                raise err
            if now >= attempt_deadline:
                err = ProviderError(
                    "timeout",
                    "Перевищено час очікування однієї спроби.",
                    retryable=True,
                    detail="attempt_timeout",
                )
                err.emitted_text = emitted_text  # type: ignore[attr-defined]
                raise err

            if got_first_chunk:
                idle_deadline = last_chunk_at + max(0.01, IDLE_TIMEOUT)
                if now >= idle_deadline:
                    err = ProviderError(
                        "timeout",
                        "Потік відповіді замовк (таймаут бездіяльності).",
                        retryable=True,
                        detail="idle_timeout",
                    )
                    err.emitted_text = emitted_text  # type: ignore[attr-defined]
                    raise err
                next_deadline = min(idle_deadline, attempt_deadline, total_deadline)
            else:
                next_deadline = min(attempt_deadline, total_deadline)

            slice_wait = min(0.05, max(0.001, next_deadline - now))
            try:
                tag, payload = inbox.get(timeout=slice_wait)
            except queue.Empty:
                continue

            if tag == "eof":
                break
            if tag == "error":
                err = payload
                assert isinstance(err, ProviderError)
                err.emitted_text = emitted_text  # type: ignore[attr-defined]
                raise err

            chunk = payload
            assert isinstance(chunk, Chunk)
            got_first_chunk = True
            last_chunk_at = time.monotonic()

            if chunk.text:
                emitted_text = True
                fragments.append(chunk.text)
                on_delta(chunk.text)
            if chunk.usage is not None:
                usage = chunk.usage
            if chunk.finish_reason is not None:
                finish_reason = chunk.finish_reason

        if is_cancelled():
            raise _cancelled_error()

        return (
            Result(
                text="".join(fragments),
                provider=provider.name,
                model=getattr(provider, "model", None) or request.model or MODEL or "unknown",
                usage=usage,
                finish_reason=finish_reason or "stop",
                elapsed=round(time.monotonic() - attempt_started, 3),
            ),
            emitted_text,
        )
    finally:
        stop_reader.set()


def _compute_backoff(attempt: int, error: ProviderError, remaining_budget: float) -> float | None:
    """Обчислити паузу перед повтором. Повертає `None`, якщо пауза не вміщується в бюджет."""
    if remaining_budget <= 0:
        return None
    if error.retry_after is not None:
        if error.retry_after >= remaining_budget:
            return None
        base_wait = max(0.0, float(error.retry_after))
    else:
        exp = min(BACKOFF_MAX, BACKOFF_BASE * (2 ** (attempt - 1)))
        base_wait = exp * random.uniform(0.5, 1.5)
    if base_wait >= remaining_budget:
        return None
    return base_wait


def _provider_chain() -> list[tuple[str, bool]]:
    chain: list[tuple[str, bool]] = [(PROVIDER, False)]
    fb = (FALLBACK or "").strip()
    if fb and fb.lower() != "none" and fb != PROVIDER:
        chain.append((fb, True))
    return chain


def generate(
    request: Request,
    on_delta: Callable[[str], None],
    on_status: Callable[[dict], None],
    is_cancelled: Callable[[], bool],
) -> Result:
    """Виконати запит через шлюз із таймаутами, повторами, обмеженням одночасності та fallback."""
    started = time.monotonic()
    total_deadline = started + max(0.01, TOTAL_TIMEOUT)

    if is_cancelled():
        raise _cancelled_error()

    sem = _get_semaphore()
    _acquire_concurrency_slot(sem, total_deadline, on_status, is_cancelled)

    try:
        last_error: ProviderError | None = None
        needs_reset = False

        for provider_name, is_fallback in _provider_chain():
            if is_cancelled():
                raise _cancelled_error()
            if time.monotonic() >= total_deadline:
                raise _budget_error("total_timeout_before_provider")

            provider = make_provider(provider_name)
            max_tries = 1 if is_fallback else max(1, int(MAX_ATTEMPTS))

            if is_fallback:
                fb_status: dict = {
                    "status": "running",
                    "fallback": True,
                    "provider": provider_name,
                    "detail": "Основний провайдер не відповів — перехід на запасний варіант.",
                }
                if needs_reset:
                    fb_status["reset"] = True
                    needs_reset = False
                on_status(fb_status)

            for attempt in range(1, max_tries + 1):
                if is_cancelled():
                    raise _cancelled_error()
                if time.monotonic() >= total_deadline:
                    raise _budget_error("total_timeout_before_attempt")

                step_status: dict = {
                    "status": "running",
                    "attempt": attempt,
                    "max_attempts": max_tries,
                    "provider": provider_name,
                    "fallback": is_fallback,
                }
                if needs_reset:
                    step_status["reset"] = True
                    step_status["detail"] = "Попередня спроба обірвалася — генеруємо відповідь заново."
                    needs_reset = False
                on_status(step_status)

                try:
                    result, _ = _stream_with_watchdogs(
                        provider,
                        request,
                        on_delta,
                        is_cancelled,
                        total_deadline,
                    )
                    if result.finish_reason == "length":
                        raise ProviderError(
                            "incomplete",
                            "Модель обірвала чернетку через обмеження довжини. Чернетку не позначено готовою.",
                            retryable=False,
                            detail="finish_reason=length",
                        )

                    _logger.info(
                        "gateway ok provider=%s model=%s attempt=%d fallback=%s elapsed=%.3fs",
                        result.provider,
                        result.model,
                        attempt,
                        is_fallback,
                        result.elapsed or 0.0,
                    )
                    on_status({
                        "done": True,
                        "provider": result.provider,
                        "model": result.model,
                        "attempt": attempt,
                        "fallback": is_fallback,
                        "elapsed": result.elapsed,
                        "usage": result.usage,
                    })
                    return result

                except ProviderError as err:
                    last_error = err
                    if err.kind == "cancelled":
                        raise

                    if getattr(err, "emitted_text", False):
                        needs_reset = True

                    _logger.warning(
                        "gateway attempt_failed provider=%s attempt=%d/%d kind=%s retryable=%s retry_after=%s detail=%s",
                        provider_name,
                        attempt,
                        max_tries,
                        err.kind,
                        err.retryable,
                        err.retry_after,
                        err.detail,
                    )

                    can_retry = err.retryable and err.kind in RETRYABLE_KINDS and attempt < max_tries
                    if not can_retry:
                        break

                    remaining = total_deadline - time.monotonic()
                    delay = _compute_backoff(attempt, err, remaining)
                    if delay is None:
                        if err.retry_after is not None and err.retry_after >= remaining:
                            last_error = ProviderError(
                                "timeout",
                                "Пауза Retry-After від провайдера перевищує бюджет часу запиту.",
                                retryable=False,
                                retry_after=err.retry_after,
                                detail="retry_after_exceeds_budget",
                            )
                        else:
                            last_error = _budget_error("backoff_exceeds_budget")
                        break

                    on_status({
                        "status": "running",
                        "retry": True,
                        "attempt": attempt,
                        "provider": provider_name,
                        "fallback": is_fallback,
                        "delay": round(delay, 2),
                        "kind": err.kind,
                        "detail": f"Спроба {attempt} не вдалася ({err.kind}); повтор через {delay:.1f} с…",
                    })
                    _sleep_cancellable(delay, is_cancelled)

        if is_cancelled():
            raise _cancelled_error()
        if last_error is not None:
            raise last_error
        raise ProviderError(
            "unknown",
            "Не вдалося отримати чернетку від жодного провайдера.",
            retryable=False,
        )
    except ProviderError:
        raise
    except Exception as exc:  # noqa: BLE001
        _logger.error("gateway unexpected failure: %s", type(exc).__name__)
        raise ProviderError(
            "unknown",
            "Сталася внутрішня помилка під час генерації.",
            retryable=False,
            detail=type(exc).__name__,
        ) from exc
    finally:
        sem.release()
