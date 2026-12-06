"""Обмеження частоти запитів на клієнта за алгоритмом token bucket.

Захищає спільну квоту AI-провайдера від перевантаження одним клієнтом
(denial-of-wallet) ще на вході у веб-рівень, до запуску фонової задачі.
Кожен клієнт має власний кошик жетонів місткістю `PER_MINUTE`, який
рівномірно поповнюється протягом 60-секундного вікна.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

WINDOW_SECONDS = 60.0
PER_MINUTE = max(1, int(os.getenv("RATE_LIMIT_PER_MINUTE", "10")))


class RateLimited(Exception):
    """Ліміт звертань клієнта вичерпано; `retry_after` — чесний час очікування у секундах."""

    def __init__(self, retry_after: float) -> None:
        self.retry_after = max(0.01, float(retry_after))
        super().__init__(f"Ліміт звертань вичерпано, повторіть через {self.retry_after:.1f} с.")


@dataclass
class _ClientBucket:
    tokens: float
    updated_at: float


class TokenBucketLimiter:
    """Потокобезпечний token-bucket лімітер із прибиранням неактивних записів."""

    def __init__(self, window_seconds: float = WINDOW_SECONDS) -> None:
        self._window = float(window_seconds)
        self._lock = threading.Lock()
        self._buckets: dict[str, _ClientBucket] = {}

    def acquire(self, client: str, *, capacity: int, now: float | None = None) -> None:
        cap = max(1, int(capacity))
        rate = cap / self._window
        key = (client or "").strip() or "anonymous"
        ts = time.monotonic() if now is None else now

        with self._lock:
            self._evict_stale(ts)
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = _ClientBucket(tokens=float(cap), updated_at=ts)
                self._buckets[key] = bucket
            else:
                elapsed = max(0.0, ts - bucket.updated_at)
                bucket.tokens = min(float(cap), bucket.tokens + elapsed * rate)
                bucket.updated_at = ts

            if bucket.tokens < 1.0:
                deficit = 1.0 - bucket.tokens
                raise RateLimited(deficit / rate)

            bucket.tokens -= 1.0

    def _evict_stale(self, now: float) -> None:
        ttl = self._window * 2.0
        stale = [key for key, b in self._buckets.items() if now - b.updated_at > ttl]
        for key in stale:
            del self._buckets[key]

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


_limiter = TokenBucketLimiter(WINDOW_SECONDS)


def settings() -> dict:
    """Чинні параметри ліміту частоти для сторінки."""
    return {
        "per_minute": PER_MINUTE,
        "window_seconds": int(WINDOW_SECONDS),
        "algorithm": "token_bucket",
    }


def acquire(client: str) -> None:
    """Списати один жетон для клієнта або підняти `RateLimited`."""
    _limiter.acquire(client, capacity=PER_MINUTE)


def reset() -> None:
    """Очистити стан лічильників (для ізоляції тестів)."""
    _limiter.reset()
