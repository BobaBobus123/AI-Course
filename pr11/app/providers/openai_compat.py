"""OpenAI-сумісний провайдер для ПР11 із підтримкою streaming `usage` та `cached_tokens`."""

import time
from typing import Iterator

from .base import Chunk, ProviderError, Request, Result
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)


def _extract_usage(raw_usage) -> dict | None:
    if not raw_usage:
        return None
    usage = {
        "prompt_tokens": getattr(raw_usage, "prompt_tokens", None),
        "completion_tokens": getattr(raw_usage, "completion_tokens", None),
        "total_tokens": getattr(raw_usage, "total_tokens", None),
    }
    details = getattr(raw_usage, "prompt_tokens_details", None)
    if details is not None:
        cached = getattr(details, "cached_tokens", None)
        if cached is not None:
            usage["prompt_tokens_details"] = {"cached_tokens": cached}
    return usage


class OpenAICompatProvider:
    """Провайдер поверх OpenAI-сумісного API."""

    name = "openai"

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            max_retries=0,
        )

    def _extra_kwargs(self) -> dict:
        if "integrate.api.nvidia.com" in (self.base_url or ""):
            return {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
        return {}

    @staticmethod
    def _provider_error(error: Exception) -> ProviderError:
        if isinstance(error, (APITimeoutError,)):
            kind, retryable = "timeout", True
        elif isinstance(error, RateLimitError):
            kind, retryable = "rate_limit", True
        elif isinstance(error, (APIConnectionError, InternalServerError)):
            kind, retryable = "unavailable", True
        elif isinstance(error, AuthenticationError):
            kind, retryable = "auth", False
        elif isinstance(error, BadRequestError):
            kind, retryable = "bad_request", False
        elif isinstance(error, APIStatusError):
            status = error.status_code
            kind = (
                "rate_limit" if status == 429 else
                "timeout" if status == 408 else
                "unavailable" if status >= 500 else
                "auth" if status in (401, 403) else
                "bad_request" if status >= 400 else
                "unknown"
            )
            retryable = status in (408, 429) or status >= 500
        else:
            kind, retryable = "unknown", False
        retry_after = None
        response = getattr(error, "response", None)
        if response is not None:
            try:
                retry_after = max(0.0, float(response.headers.get("retry-after")))
            except (TypeError, ValueError):
                pass
        detail = type(error).__name__
        status = getattr(error, "status_code", None)
        if status is not None:
            detail += f", status={status}"
        return ProviderError(
            kind,
            "Під час звернення до провайдера сталася помилка.",
            retryable=retryable,
            retry_after=retry_after,
            detail=detail,
        )

    def complete(self, request: Request) -> Result:
        """Отримати відповідь цілком."""
        started = time.monotonic()
        model = request.model or self.model
        try:
            response = self.client.chat.completions.create(
                model=model,
                messages=request.messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                timeout=self.timeout,
                **self._extra_kwargs(),
            )
            choice = response.choices[0]
            usage = _extract_usage(response.usage)
            return Result(
                text=choice.message.content or "",
                provider=self.name,
                model=response.model or model,
                usage=usage,
                finish_reason=choice.finish_reason,
                elapsed=time.monotonic() - started,
            )
        except Exception as error:
            raise self._provider_error(error) from error

    def stream(self, request: Request, is_cancelled=None) -> Iterator[Chunk]:
        """Віддавати фрагменти відповіді в міру надходження."""
        is_cancelled = is_cancelled or (lambda: False)
        model = request.model or self.model
        stream = None
        try:
            stream = self.client.chat.completions.create(
                model=model,
                messages=request.messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                timeout=self.timeout,
                stream=True,
                stream_options={"include_usage": True},
                **self._extra_kwargs(),
            )
            for part in stream:
                if is_cancelled():
                    raise ProviderError("cancelled", "Запит скасовано.")
                usage = _extract_usage(part.usage)
                text = ""
                finish_reason = None
                if part.choices:
                    choice = part.choices[0]
                    text = choice.delta.content or ""
                    finish_reason = choice.finish_reason
                yield Chunk(text=text, usage=usage, finish_reason=finish_reason)
        except ProviderError:
            raise
        except Exception as error:
            raise self._provider_error(error) from error
        finally:
            if stream is not None:
                stream.close()
