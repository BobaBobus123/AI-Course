"""Reproducible resilience evaluation for PR10 (scenarios 1-17 from eval/README.md).

Saves structured results (settings, path/events, first_token & total timings,
final status, warnings, errors) into eval/runs/scenarios-20261206.json.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from fastapi.testclient import TestClient

from app import gateway, jobs, limits, main, samples
from app.providers import mock as mock_provider


@contextmanager
def override_config(gw: dict[str, Any] | None = None, mk: dict[str, Any] | None = None, per_minute: int | None = None):
    saved_gw = {k: getattr(gateway, k) for k in (gw or {})}
    saved_mk = {k: getattr(mock_provider, k) for k in (mk or {})}
    saved_pm = limits.PER_MINUTE
    try:
        for k, v in (gw or {}).items():
            setattr(gateway, k, v)
        for k, v in (mk or {}).items():
            setattr(mock_provider, k, v)
        if per_minute is not None:
            limits.PER_MINUTE = per_minute
        jobs._registry.clear()
        limits.reset()
        yield
    finally:
        for k, v in saved_gw.items():
            setattr(gateway, k, v)
        for k, v in saved_mk.items():
            setattr(mock_provider, k, v)
        limits.PER_MINUTE = saved_pm


def wait_terminal(draft_id: str, timeout: float = 30.0) -> jobs.Draft:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        d = jobs.get(draft_id)
        if d is not None and d.status in jobs.TERMINAL:
            return d
        time.sleep(0.02)
    raise TimeoutError(f"Draft {draft_id} did not reach terminal state in {timeout}s")


def summarize_draft(d: jobs.Draft) -> dict[str, Any]:
    non_delta = [
        {"id": e["id"], "event": e["event"], "data": e["data"]}
        for e in d.events
        if e["event"] != "delta"
    ]
    delta_count = sum(1 for e in d.events if e["event"] == "delta")
    return {
        "draft_id": d.draft_id,
        "request_id": d.request_id,
        "status": d.status,
        "provider": d.provider,
        "model": d.model,
        "fallback": d.fallback,
        "attempts": d.attempts,
        "elapsed": d.elapsed,
        "usage": d.usage,
        "warnings": d.warnings,
        "error": d.error,
        "delta_count": delta_count,
        "text_preview": d.text[:140],
        "events_summary": non_delta,
    }


def run_all_scenarios() -> dict[str, Any]:
    results: dict[str, Any] = {}
    client = TestClient(main.app)

    # 1. Normal draft (mock, no failures)
    with override_config(
        gw={"PROVIDER": "mock", "FALLBACK": "none", "MAX_ATTEMPTS": 3, "TIMEOUT": 5.0, "IDLE_TIMEOUT": 2.0, "TOTAL_TIMEOUT": 15.0},
        mk={"FIRST_DELAY_MS": 150, "DELAY_MS": 10, "FAILURE_RATE": 0.0, "FAILURE_KIND": "unavailable"},
    ):
        resp = client.post("/api/drafts", json={"request_id": "d01", "client": "s01"})
        d = wait_terminal(resp.json()["draft_id"])
        results["s01_normal_mock"] = {
            "http_status": resp.status_code,
            "passed": resp.status_code == 202 and d.status == "done" and d.elapsed.get("first_token", 0) > 0 and len(d.warnings) == 0,
            "draft": summarize_draft(d),
        }

    # 2. Attempt timeout (MOCK_FIRST_DELAY_MS > LLM_TIMEOUT*1000)
    with override_config(
        gw={"PROVIDER": "mock", "FALLBACK": "none", "MAX_ATTEMPTS": 2, "TIMEOUT": 0.25, "IDLE_TIMEOUT": 0.2, "TOTAL_TIMEOUT": 3.0, "BACKOFF_BASE": 0.05, "BACKOFF_MAX": 0.1},
        mk={"FIRST_DELAY_MS": 600, "DELAY_MS": 10, "FAILURE_RATE": 0.0},
    ):
        resp = client.post("/api/drafts", json={"request_id": "d01", "client": "s02"})
        d = wait_terminal(resp.json()["draft_id"])
        results["s02_attempt_timeout"] = {
            "passed": d.status == "failed" and d.error is not None and d.error["kind"] == "timeout" and d.attempts == 2,
            "draft": summarize_draft(d),
        }

    # 3. Idle timeout (first chunk fast, MOCK_DELAY_MS > LLM_IDLE_TIMEOUT*1000)
    with override_config(
        gw={"PROVIDER": "mock", "FALLBACK": "none", "MAX_ATTEMPTS": 1, "TIMEOUT": 2.0, "IDLE_TIMEOUT": 0.15, "TOTAL_TIMEOUT": 5.0},
        mk={"FIRST_DELAY_MS": 30, "DELAY_MS": 350, "FAILURE_RATE": 0.0},
    ):
        resp = client.post("/api/drafts", json={"request_id": "d01", "client": "s03"})
        d = wait_terminal(resp.json()["draft_id"])
        results["s03_idle_timeout"] = {
            "passed": d.status == "failed" and d.error is not None and d.error["kind"] == "timeout" and d.elapsed.get("first_token") is not None,
            "draft": summarize_draft(d),
        }

    # 4. Transient failure saved by retry (MOCK_FAILURE_RATE=0.5, deterministic seed)
    with override_config(
        gw={"PROVIDER": "mock", "FALLBACK": "none", "MAX_ATTEMPTS": 3, "TIMEOUT": 2.0, "IDLE_TIMEOUT": 1.0, "TOTAL_TIMEOUT": 10.0, "BACKOFF_BASE": 0.05, "BACKOFF_MAX": 0.2},
        mk={"FIRST_DELAY_MS": 30, "DELAY_MS": 5, "FAILURE_RATE": 0.5, "FAILURE_KIND": "unavailable"},
    ):
        random.seed(42)
        saved_runs = []
        for idx in range(5):
            r = client.post("/api/drafts", json={"request_id": "d01", "client": f"s04-{idx}"})
            d = wait_terminal(r.json()["draft_id"])
            saved_runs.append({"status": d.status, "attempts": d.attempts})
        rescued = any(x["status"] == "done" and x["attempts"] >= 2 for x in saved_runs)
        results["s04_transient_retry_rescue"] = {
            "passed": rescued,
            "runs": saved_runs,
        }

    # 5. Permanent failure (MOCK_FAILURE_RATE=1, FALLBACK=none)
    with override_config(
        gw={"PROVIDER": "mock", "FALLBACK": "none", "MAX_ATTEMPTS": 3, "TIMEOUT": 2.0, "IDLE_TIMEOUT": 1.0, "TOTAL_TIMEOUT": 10.0, "BACKOFF_BASE": 0.05, "BACKOFF_MAX": 0.2},
        mk={"FIRST_DELAY_MS": 20, "DELAY_MS": 5, "FAILURE_RATE": 1.0, "FAILURE_KIND": "unavailable"},
    ):
        resp = client.post("/api/drafts", json={"request_id": "d01", "client": "s05"})
        d = wait_terminal(resp.json()["draft_id"])
        results["s05_permanent_failure"] = {
            "passed": d.status == "failed" and d.attempts == 3 and d.error is not None and d.error["retryable"] is True,
            "draft": summarize_draft(d),
        }

    # 6. Fallback activation (primary openai invalid key -> fallback mock)
    with override_config(
        gw={"PROVIDER": "openai", "FALLBACK": "mock", "MAX_ATTEMPTS": 2, "TIMEOUT": 5.0, "IDLE_TIMEOUT": 3.0, "TOTAL_TIMEOUT": 15.0},
        mk={"FIRST_DELAY_MS": 30, "DELAY_MS": 5, "FAILURE_RATE": 0.0},
    ):
        prev_key = os.environ.get("LLM_API_KEY")
        os.environ["LLM_API_KEY"] = "invalid-test-key"
        try:
            resp = client.post("/api/drafts", json={"request_id": "d02", "client": "s06"})
            d = wait_terminal(resp.json()["draft_id"])
        finally:
            if prev_key is None:
                os.environ.pop("LLM_API_KEY", None)
            else:
                os.environ["LLM_API_KEY"] = prev_key
        results["s06_fallback_after_primary_failure"] = {
            "passed": d.status == "done" and d.fallback is True and d.provider == "mock",
            "draft": summarize_draft(d),
        }

    # 7. Non-retryable failure (MOCK_FAILURE_KIND=auth)
    with override_config(
        gw={"PROVIDER": "mock", "FALLBACK": "none", "MAX_ATTEMPTS": 3, "TIMEOUT": 2.0, "IDLE_TIMEOUT": 1.0, "TOTAL_TIMEOUT": 10.0},
        mk={"FIRST_DELAY_MS": 20, "DELAY_MS": 5, "FAILURE_RATE": 1.0, "FAILURE_KIND": "auth"},
    ):
        resp = client.post("/api/drafts", json={"request_id": "d01", "client": "s07"})
        d = wait_terminal(resp.json()["draft_id"])
        results["s07_non_retryable_auth"] = {
            "passed": d.status == "failed" and d.attempts == 1 and d.error is not None and d.error["kind"] == "auth" and d.error["retryable"] is False,
            "draft": summarize_draft(d),
        }

    # 8. Provider 429 with Retry-After (both fits budget and exceeds budget)
    with override_config(
        gw={"PROVIDER": "mock", "FALLBACK": "none", "MAX_ATTEMPTS": 2, "TIMEOUT": 2.0, "IDLE_TIMEOUT": 1.0, "TOTAL_TIMEOUT": 5.0, "BACKOFF_BASE": 0.05},
        mk={"FIRST_DELAY_MS": 20, "DELAY_MS": 5, "FAILURE_RATE": 1.0, "FAILURE_KIND": "rate_limit", "RETRY_AFTER": 0.3},
    ):
        t0 = time.monotonic()
        resp = client.post("/api/drafts", json={"request_id": "d01", "client": "s08a"})
        d_fit = wait_terminal(resp.json()["draft_id"])
        el_fit = round(time.monotonic() - t0, 3)

    with override_config(
        gw={"PROVIDER": "mock", "FALLBACK": "none", "MAX_ATTEMPTS": 3, "TIMEOUT": 2.0, "IDLE_TIMEOUT": 1.0, "TOTAL_TIMEOUT": 1.0, "BACKOFF_BASE": 0.05},
        mk={"FIRST_DELAY_MS": 20, "DELAY_MS": 5, "FAILURE_RATE": 1.0, "FAILURE_KIND": "rate_limit", "RETRY_AFTER": 90.0},
    ):
        t0 = time.monotonic()
        resp = client.post("/api/drafts", json={"request_id": "d01", "client": "s08b"})
        d_over = wait_terminal(resp.json()["draft_id"])
        el_over = round(time.monotonic() - t0, 3)

    results["s08_provider_429_retry_after"] = {
        "passed": (
            d_fit.attempts == 2
            and el_fit >= 0.3
            and d_over.attempts == 1
            and d_over.error is not None
            and d_over.error["kind"] == "timeout"
            and el_over < 0.6
        ),
        "fits_budget": {"attempts": d_fit.attempts, "elapsed": el_fit, "error": d_fit.error},
        "exceeds_budget": {"attempts": d_over.attempts, "elapsed": el_over, "error": d_over.error},
    }

    # 9. Mid-stream interruption (MOCK_FAILURE_KIND=mid_stream -> reset emitted before retry)
    with override_config(
        gw={"PROVIDER": "mock", "FALLBACK": "none", "MAX_ATTEMPTS": 2, "TIMEOUT": 2.0, "IDLE_TIMEOUT": 1.0, "TOTAL_TIMEOUT": 10.0, "BACKOFF_BASE": 0.05, "BACKOFF_MAX": 0.1},
        mk={"FIRST_DELAY_MS": 20, "DELAY_MS": 5, "FAILURE_RATE": 1.0, "FAILURE_KIND": "mid_stream"},
    ):
        resp = client.post("/api/drafts", json={"request_id": "d01", "client": "s09"})
        d = wait_terminal(resp.json()["draft_id"])
        has_reset = any(e["event"] == "status" and e["data"].get("reset") for e in d.events)
        results["s09_mid_stream_reset"] = {
            "passed": d.status == "failed" and d.attempts == 2 and has_reset,
            "has_reset_event": has_reset,
            "draft": summarize_draft(d),
        }

    # 10. Total timeout budget cuts retries before MAX_ATTEMPTS
    with override_config(
        gw={"PROVIDER": "mock", "FALLBACK": "none", "MAX_ATTEMPTS": 5, "TIMEOUT": 0.25, "IDLE_TIMEOUT": 0.2, "TOTAL_TIMEOUT": 0.45, "BACKOFF_BASE": 0.05, "BACKOFF_MAX": 0.1},
        mk={"FIRST_DELAY_MS": 500, "DELAY_MS": 10, "FAILURE_RATE": 0.0},
    ):
        resp = client.post("/api/drafts", json={"request_id": "d01", "client": "s10"})
        d = wait_terminal(resp.json()["draft_id"])
        results["s10_total_budget_stops_early"] = {
            "passed": d.status == "failed" and d.attempts < 5 and d.error is not None and d.error["kind"] == "timeout",
            "draft": summarize_draft(d),
        }

    # 11. Cancel mid-stream + repeat cancel -> 409
    with override_config(
        gw={"PROVIDER": "mock", "FALLBACK": "none", "MAX_ATTEMPTS": 1, "TIMEOUT": 5.0, "IDLE_TIMEOUT": 2.0, "TOTAL_TIMEOUT": 15.0},
        mk={"FIRST_DELAY_MS": 50, "DELAY_MS": 40, "FAILURE_RATE": 0.0},
    ):
        resp = client.post("/api/drafts", json={"request_id": "d01", "client": "s11"})
        did = resp.json()["draft_id"]
        time.sleep(0.25)
        c1 = client.post(f"/api/drafts/{did}/cancel")
        c2 = client.post(f"/api/drafts/{did}/cancel")
        time.sleep(0.2)
        d = jobs.get(did)
        assert d is not None
        results["s11_cancel_mid_stream"] = {
            "passed": c1.status_code == 200 and c2.status_code == 409 and d.status == "cancelled" and len(d.text) > 0,
            "first_cancel_http": c1.status_code,
            "second_cancel_http": c2.status_code,
            "partial_text_len": len(d.text),
            "final_status_after_wait": d.status,
        }

    # 12. Cancel after done -> 409
    with override_config(
        gw={"PROVIDER": "mock", "FALLBACK": "none", "MAX_ATTEMPTS": 1, "TIMEOUT": 5.0, "IDLE_TIMEOUT": 2.0, "TOTAL_TIMEOUT": 15.0},
        mk={"FIRST_DELAY_MS": 20, "DELAY_MS": 5, "FAILURE_RATE": 0.0},
    ):
        resp = client.post("/api/drafts", json={"request_id": "d01", "client": "s12"})
        d = wait_terminal(resp.json()["draft_id"])
        c_done = client.post(f"/api/drafts/{d.draft_id}/cancel")
        results["s12_cancel_after_done"] = {
            "passed": d.status == "done" and c_done.status_code == 409 and c_done.json()["error"]["kind"] == "conflict",
            "cancel_http": c_done.status_code,
            "body": c_done.json(),
        }

    # 13. SSE replay / reconnect (equivalent to F5 reload)
    with override_config(
        gw={"PROVIDER": "mock", "FALLBACK": "none", "MAX_ATTEMPTS": 1, "TIMEOUT": 5.0, "IDLE_TIMEOUT": 2.0, "TOTAL_TIMEOUT": 15.0},
        mk={"FIRST_DELAY_MS": 20, "DELAY_MS": 5, "FAILURE_RATE": 0.0},
    ):
        resp = client.post("/api/drafts", json={"request_id": "d03", "client": "s13"})
        d = wait_terminal(resp.json()["draft_id"])
        replay = client.get(f"/api/drafts/{d.draft_id}/events")
        results["s13_reload_replay"] = {
            "passed": replay.status_code == 200 and "event: done" in replay.text and "10421" in replay.text,
            "events_count": len(d.events),
            "status": d.status,
        }

    # 14. Five concurrent requests (MAX_CONCURRENT=2, RATE_LIMIT_PER_MINUTE=3)
    with override_config(
        gw={"PROVIDER": "mock", "FALLBACK": "none", "MAX_ATTEMPTS": 1, "MAX_CONCURRENT": 2, "TIMEOUT": 5.0, "IDLE_TIMEOUT": 2.0, "TOTAL_TIMEOUT": 15.0},
        mk={"FIRST_DELAY_MS": 150, "DELAY_MS": 15, "FAILURE_RATE": 0.0},
        per_minute=3,
    ):
        with ThreadPoolExecutor(max_workers=5) as pool:
            responses = list(
                pool.map(
                    lambda _: client.post("/api/drafts", json={"request_id": "d01", "client": "s14-burst"}),
                    range(5),
                )
            )
        accepted = [r.json()["draft_id"] for r in responses if r.status_code == 202]
        limited = [r for r in responses if r.status_code == 429]
        completed = [wait_terminal(did) for did in accepted]
        saw_queued = any(
            any(e["event"] == "status" and e["data"].get("status") == "queued" for e in d.events)
            for d in completed
        )
        results["s14_five_concurrent_burst"] = {
            "passed": len(accepted) == 3 and len(limited) == 2 and all(d.status == "done" for d in completed) and saw_queued,
            "accepted": len(accepted),
            "rate_limited_429": len(limited),
            "retry_after_headers": [r.headers.get("Retry-After") for r in limited],
            "saw_concurrency_queue_status": saw_queued,
        }

    # 15. Client rate limit + honest Retry-After recovery
    limiter = limits.TokenBucketLimiter(window_seconds=2.0)
    limiter.acquire("s15", capacity=2, now=10.0)
    limiter.acquire("s15", capacity=2, now=10.0)
    try:
        limiter.acquire("s15", capacity=2, now=10.0)
        got_limited = False
        ra = 0.0
    except limits.RateLimited as exc:
        got_limited = True
        ra = round(exc.retry_after, 3)
    limiter.acquire("s15", capacity=2, now=10.0 + ra + 0.05)
    results["s15_client_rate_limit_recovery"] = {
        "passed": got_limited and ra >= 0.9,
        "retry_after_seconds": ra,
        "accepted_after_retry_after": True,
    }

    # 16. Real provider (NVIDIA NIM streaming) on 6 samples (d01..d06)
    live_runs = []
    with override_config(
        gw={"PROVIDER": "openai", "FALLBACK": "none", "MAX_ATTEMPTS": 3, "TIMEOUT": 15.0, "IDLE_TIMEOUT": 6.0, "TOTAL_TIMEOUT": 40.0, "BACKOFF_BASE": 2.0, "BACKOFF_MAX": 8.0},
        per_minute=20,
    ):
        for idx, sample_id in enumerate(("d01", "d02", "d03", "d04", "d05", "d06")):
            if idx > 0:
                time.sleep(5.0)
            print(f"[Scenario 16 live] {sample_id}...", flush=True)
            resp = client.post("/api/drafts", json={"request_id": sample_id, "client": "s16-live"})
            d = wait_terminal(resp.json()["draft_id"], timeout=45.0)
            live_runs.append(summarize_draft(d))
    first_tokens = [r["elapsed"]["first_token"] for r in live_runs if r["status"] == "done" and "first_token" in r["elapsed"]]
    totals = [r["elapsed"]["total"] for r in live_runs if r["status"] == "done" and "total" in r["elapsed"]]
    results["s16_real_provider_nvidia_nim"] = {
        "passed": len(live_runs) == 6 and all(r["status"] == "done" and r["provider"] == "openai" and not r["fallback"] for r in live_runs),
        "samples_count": len(live_runs),
        "first_token_stats_s": {
            "min": min(first_tokens) if first_tokens else None,
            "avg": round(sum(first_tokens) / len(first_tokens), 3) if first_tokens else None,
            "max": max(first_tokens) if first_tokens else None,
        },
        "total_stats_s": {
            "min": min(totals) if totals else None,
            "avg": round(sum(totals) / len(totals), 3) if totals else None,
            "max": max(totals) if totals else None,
        },
        "runs": live_runs,
    }

    # 17. Work without API key (clean subprocess with LLM_PROVIDER=mock, LLM_API_KEY="")
    env_no_key = os.environ.copy()
    env_no_key["LLM_PROVIDER"] = "mock"
    env_no_key["LLM_FALLBACK"] = "none"
    env_no_key["LLM_API_KEY"] = ""
    env_no_key["MOCK_FIRST_DELAY_MS"] = "30"
    env_no_key["MOCK_DELAY_MS"] = "5"
    env_no_key["MOCK_FAILURE_RATE"] = "0"
    sub_code = "\n".join([
        "import json, time",
        "from fastapi.testclient import TestClient",
        "from app import main, jobs",
        "c = TestClient(main.app)",
        "h = c.get('/api/health').json()",
        "r = c.post('/api/drafts', json={'request_id': 'd05', 'client': 'nokey'})",
        "did = r.json()['draft_id']",
        "end = time.monotonic() + 5",
        "while time.monotonic() < end and jobs.get(did).status not in jobs.TERMINAL:",
        "    time.sleep(0.02)",
        "d = jobs.get(did)",
        "print(json.dumps({'http': r.status_code, 'provider': h['gateway']['provider'], 'status': d.status, 'text_len': len(d.text)}, ensure_ascii=False))",
    ])
    proc = subprocess.run(
        [sys.executable, "-c", sub_code],
        cwd=str(ROOT),
        env=env_no_key,
        capture_output=True,
        text=True,
        check=True,
    )
    out17 = json.loads(proc.stdout.strip().splitlines()[-1])
    results["s17_no_api_key_mock_mode"] = {
        "passed": out17["http"] == 202 and out17["provider"] == "mock" and out17["status"] == "done" and out17["text_len"] > 20,
        **out17,
    }

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "all_passed": all(item["passed"] for item in results.values()),
        "passed_count": sum(1 for item in results.values() if item["passed"]),
        "total_count": len(results),
        "scenarios": results,
    }
    out_path = ROOT / "eval" / "runs" / "scenarios-20261206.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE: {report['passed_count']}/{report['total_count']} scenarios passed -> {out_path}")
    for name, item in results.items():
        print(f"  {'PASS' if item['passed'] else 'FAIL'}  {name}")
    return report


if __name__ == "__main__":
    run_all_scenarios()
