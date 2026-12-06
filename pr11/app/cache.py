"""Bounded response cache keyed only by generation-affecting inputs.

The canonical SHA-256 key includes provider, model, prompt version,
messages and generation parameters, but excludes client/draft identity.
Entries are persisted atomically with a configurable TTL and size cap.
Corrupt files are quarantined and treated as an empty cache; invalid
individual entries are discarded and logged. Cache counters are process
local. The gateway decides whether to bypass the cache and does not cache
fallback results.
"""

import hashlib
import json
import logging
import math
import os
import tempfile
import threading
import time
import uuid

from dotenv import load_dotenv

from .providers.base import Request, Result

load_dotenv()

ENABLED = os.getenv("CACHE_ENABLED", "1") == "1"
TTL_SECONDS = float(os.getenv("CACHE_TTL_SECONDS", "3600"))
MAX_ENTRIES = int(os.getenv("CACHE_MAX_ENTRIES", "500"))
# Порожнє значення — кеш лише в памʼяті процесу.
CACHE_FILE = os.getenv("CACHE_FILE", "state/cache.json")
_lock = threading.RLock()
_entries: dict[str, dict] = {}
_loaded = False
_hits = 0
_misses = 0
_bypassed = 0
_log = logging.getLogger("app.cache")


def settings() -> dict:
    """Чинні налаштування — для сторінки й журналу."""
    return {
        "enabled": ENABLED,
        "ttl_seconds": TTL_SECONDS,
        "max_entries": MAX_ENTRIES,
        "file": CACHE_FILE or None,
    }


def make_key(request: Request, prompt_version: str) -> str:
    """Ключ кешу для запиту: однакові запити — однаковий ключ, будь-яка
    відмінність у тому, що впливає на відповідь, — інший."""
    provider = request.metadata.get("provider") or os.getenv("LLM_PROVIDER", "openai")
    material = {
        "provider": provider,
        "model": request.model or os.getenv("LLM_MODEL") or ("mock-1" if provider == "mock" else None),
        "prompt_version": prompt_version,
        "messages": request.messages,
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
    }
    canonical = json.dumps(material, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _load() -> None:
    global _loaded
    if _loaded:
        return
    _loaded = True
    if not CACHE_FILE or not os.path.exists(CACHE_FILE):
        return
    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, dict):
            raise ValueError("cache root must be an object")
        entries = data.get("entries")
        if not isinstance(entries, dict):
            raise ValueError("cache entries must be an object")
        valid_entries = {}
        invalid_count = 0
        for key, entry in entries.items():
            try:
                if not isinstance(entry, dict):
                    raise ValueError("entry must be an object")
                expires_at = float(entry["expires_at"])
                if not math.isfinite(expires_at):
                    raise ValueError("invalid expiry")
                Result(**entry["result"])
                valid_entries[str(key)] = entry
            except (KeyError, TypeError, ValueError):
                invalid_count += 1
        _entries.update(valid_entries)
        if invalid_count:
            _log.warning("cache.entries.discarded", extra={"count": invalid_count})
    except (OSError, ValueError, TypeError) as exc:
        if not CACHE_FILE:
            raise RuntimeError("Unable to load response cache") from exc
        backup_path = f"{CACHE_FILE}.corrupt-{time.time_ns()}-{uuid.uuid4().hex[:8]}"
        try:
            os.replace(CACHE_FILE, backup_path)
        except OSError as quarantine_error:
            _loaded = False
            _log.exception(
                "cache.quarantine.failed",
                extra={"reason": type(quarantine_error).__name__},
            )
            raise RuntimeError("Unable to recover response cache") from quarantine_error
        _entries.clear()
        _log.error(
            "cache.file.quarantined",
            extra={"reason": type(exc).__name__},
        )


def _persist() -> None:
    if not CACHE_FILE:
        return
    path = os.path.abspath(CACHE_FILE)
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=directory, delete=False
        ) as file:
            temporary_path = file.name
            json.dump({"entries": _entries}, file, ensure_ascii=False, separators=(",", ":"))
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    except OSError:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)
        raise


def _prune(now: float) -> bool:
    expired = [key for key, entry in _entries.items()
               if float(entry.get("expires_at", 0)) <= now]
    for key in expired:
        del _entries[key]
    return bool(expired)


def get(key: str) -> Result | None:
    """Результат за ключем, якщо він є й не прострочений; інакше `None`.
    Коли кеш вимкнено — завжди `None`."""
    global _hits, _misses
    if not ENABLED:
        return None
    with _lock:
        _load()
        changed = _prune(time.time())
        entry = _entries.get(key)
        if entry is None:
            _misses += 1
            if changed:
                _persist()
            return None
        try:
            result = Result(**entry["result"])
        except (KeyError, TypeError, ValueError) as exc:
            del _entries[key]
            _log.warning(
                "cache.entry.discarded",
                extra={"reason": type(exc).__name__},
            )
            _persist()
            return None
        _hits += 1
        if changed:
            _persist()
        return result


def contains(key: str) -> bool:
    """Check for a live entry without affecting operator-visible counters."""
    if not ENABLED:
        return False
    with _lock:
        _load()
        changed = _prune(time.time())
        present = key in _entries
        if changed:
            _persist()
        return present


def put(key: str, result: Result) -> None:
    """Зберегти результат. Коли кеш вимкнено — нічого не робити."""
    if not ENABLED or TTL_SECONDS <= 0 or MAX_ENTRIES <= 0:
        return
    with _lock:
        _load()
        now = time.time()
        _prune(now)
        _entries[key] = {
            "expires_at": now + TTL_SECONDS,
            "result": {
                "text": result.text,
                "provider": result.provider,
                "model": result.model,
                "usage": result.usage,
                "finish_reason": result.finish_reason,
                "elapsed": result.elapsed,
                "cost": result.cost,
                "cost_estimated": result.cost_estimated,
                "cached": False,
            },
        }
        while len(_entries) > MAX_ENTRIES:
            oldest = min(_entries, key=lambda item: _entries[item].get("expires_at", 0))
            del _entries[oldest]
        _persist()


def stats() -> dict:
    """Лічильники для `GET /api/usage` і сторінки: наприклад,
    `{"hits": 3, "misses": 7, "bypassed": 1, "entries": 6}`."""
    global _bypassed
    with _lock:
        _load()
        changed = _prune(time.time())
        if changed:
            _persist()
        return {
            "enabled": ENABLED,
            "hits": _hits,
            "misses": _misses,
            "bypassed": _bypassed,
            "entries": len(_entries),
        }


def bypassed() -> None:
    """Count a deliberate cache bypass requested by the operator."""
    global _bypassed
    with _lock:
        _bypassed += 1
