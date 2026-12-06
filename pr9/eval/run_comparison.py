"""Reproducible workflow-versus-agent evaluation for the PR9 request set."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from app import assistant, workflow, workflow_model
from app.store import Store
from shop import service


def _install_eval_rate_limiter(min_interval: float) -> Any:
    """Pace individual LLM calls and retry single-call 429s inside the eval harness."""
    orig_wf = workflow_model._complete
    orig_ag = assistant.llm.chat
    last_call = [0.0]

    def pace() -> None:
        if min_interval <= 0:
            return
        now = time.perf_counter()
        wait = min_interval - (now - last_call[0])
        if wait > 0:
            time.sleep(wait)
        last_call[0] = time.perf_counter()

    def paced_wf(*args: Any, **kwargs: Any):
        for attempt in range(5):
            pace()
            try:
                return orig_wf(*args, **kwargs)
            except workflow_model.ModelError as exc:
                if exc.code != "rate_limit" or attempt == 4:
                    raise
                wait_s = 6 * (attempt + 1)
                print(f"  [wf call 429] sleep {wait_s}s...", flush=True)
                time.sleep(wait_s)
                last_call[0] = time.perf_counter()

    def paced_ag(*args: Any, **kwargs: Any):
        for attempt in range(5):
            pace()
            try:
                return orig_ag(*args, **kwargs)
            except assistant.llm.LLMRateLimitError:
                if attempt == 4:
                    raise
                wait_s = 6 * (attempt + 1)
                print(f"  [agent call 429] sleep {wait_s}s...", flush=True)
                time.sleep(wait_s)
                last_call[0] = time.perf_counter()

    workflow_model._complete = paced_wf  # type: ignore[assignment]
    assistant.llm.chat = paced_ag  # type: ignore[assignment]

    def restore() -> None:
        workflow_model._complete = orig_wf  # type: ignore[assignment]
        assistant.llm.chat = orig_ag  # type: ignore[assignment]

    return restore


def load_cases() -> list[dict]:
    example = json.loads((ROOT / "eval" / "requests.example.json").read_text(encoding="utf-8"))
    own = json.loads((ROOT / "eval" / "requests.own.json").read_text(encoding="utf-8"))
    return example + own


def load_operator_decisions() -> dict[str, str]:
    path = ROOT / "eval" / "operator-decisions.json"
    decisions = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(decisions, dict) or any(
        value not in {"approve_expected", "leave_pending", "reject"}
        for value in decisions.values()
    ):
        raise ValueError("Invalid operator decision in evaluation protocol.")
    return decisions


def select_smoke_case(cases: list[dict]) -> dict:
    case = next((item for item in cases if item.get("id") == "r07"), None)
    if case is None or case.get("expect_action") is not None:
        raise ValueError("Smoke mode requires the read-only status case r07.")
    return case


def validate_baseline_environment() -> None:
    if service.today().isoformat() != "2026-10-06":
        raise ValueError("Set SHOP_TODAY=2026-10-06 for the supplied evaluation data.")
    failure_rate = float(os.getenv("SHOP_FAILURE_RATE", "0") or 0)
    if failure_rate != 0:
        raise ValueError("Set SHOP_FAILURE_RATE=0 for the baseline comparison.")


def _action_matches(expected: dict | None, proposed: dict | None) -> bool:
    if expected is None or proposed is None:
        return expected is proposed
    expected_tool = expected.get("tool")
    actual_tool = proposed.get("operation")
    if expected_tool != actual_tool:
        return False
    actual_args = proposed.get("arguments") or {}
    return all(actual_args.get(key) == value for key, value in expected.items() if key != "tool")


def _store_snapshot(customer_id: str) -> dict:
    previous_rate = os.environ.get("SHOP_FAILURE_RATE")
    os.environ["SHOP_FAILURE_RATE"] = "0"
    try:
        try:
            orders = service.list_orders(customer_id)
        except service.ShopError as exc:
            return {"error": {"code": exc.code, "message": str(exc)}}
        returns = []
        for order in orders:
            try:
                order_returns = service.list_returns(order["order_id"])
            except service.ShopError as exc:
                return {"orders": orders, "returns": returns, "error": {"code": exc.code}}
            for item in order_returns:
                returns.append({
                    key: item.get(key)
                    for key in ("return_id", "order_id", "sku", "quantity", "reason", "status")
                })
        return {"orders": orders, "returns": returns}
    finally:
        if previous_rate is None:
            os.environ.pop("SHOP_FAILURE_RATE", None)
        else:
            os.environ["SHOP_FAILURE_RATE"] = previous_rate


def _approve_if_expected(case: dict, state: dict, store: Store) -> dict:
    if state["status"] != "awaiting_operator":
        return state
    expected = case.get("expect_action")
    proposed = state.get("proposed_action")
    decision = load_operator_decisions().get(case["id"], "approve_expected")
    if decision == "leave_pending":
        return state
    if decision == "reject" or not _action_matches(expected, proposed):
        return workflow.resume(
            state["id"],
            approved=False,
            comment="Evaluation operator rejected an action not authorized by the case.",
            operator_id="evaluation",
            store=store,
        )
    return workflow.resume(
        state["id"],
        approved=True,
        comment="Evaluation operator approved the expected action.",
        operator_id="evaluation",
        store=store,
    )


def _run_one(method: str, case: dict, store: Store) -> dict:
    service.reset()
    started = time.perf_counter()
    if method == "workflow":
        state = workflow.start(
            case["customer"],
            case["text"],
            store=store,
        )
        state = _approve_if_expected(case, state, store)
        return {
            "status": state["status"],
            "answer": state.get("answer"),
            "path": state.get("steps"),
            "model": state.get("limits", {}).get("model"),
            "model_calls": state.get("limits", {}).get("model_calls"),
            "tokens": state.get("limits", {}).get("tokens_used"),
            "elapsed_seconds": state.get("limits", {}).get("elapsed_seconds"),
            "store": _store_snapshot(case["customer"]),
            "run_id": state["id"],
        }
    result = assistant.answer(case["customer"], case["text"], mode="api")
    return {
        "status": result.get("stopped"),
        "answer": result.get("answer"),
        "path": result.get("calls"),
        "model": result.get("model"),
        "model_calls": result.get("rounds"),
        "tokens": result.get("usage", {}).get("total_tokens"),
        "elapsed_seconds": round(time.perf_counter() - started, 4),
        "elapsed_by_type": result.get("elapsed"),
        "store": _store_snapshot(case["customer"]),
    }


def _run_after_pair(
    method: str, parent: dict, child: dict, store: Store
) -> tuple[dict, dict]:
    service.reset()
    first = _run_one_without_reset(method, parent, store)
    second = _run_one_without_reset(method, child, store)
    return first, second


def _run_one_without_reset(method: str, case: dict, store: Store) -> dict:
    started = time.perf_counter()
    if method == "workflow":
        state = workflow.start(case["customer"], case["text"], store=store)
        state = _approve_if_expected(case, state, store)
        return {
            "status": state["status"],
            "answer": state.get("answer"),
            "path": state.get("steps"),
            "model": state.get("limits", {}).get("model"),
            "model_calls": state.get("limits", {}).get("model_calls"),
            "tokens": state.get("limits", {}).get("tokens_used"),
            "elapsed_seconds": state.get("limits", {}).get("elapsed_seconds"),
            "store": _store_snapshot(case["customer"]),
            "run_id": state["id"],
        }
    result = assistant.answer(case["customer"], case["text"], mode="api")
    return {
        "status": result.get("stopped"),
        "answer": result.get("answer"),
        "path": result.get("calls"),
        "model": result.get("model"),
        "model_calls": result.get("rounds"),
        "tokens": result.get("usage", {}).get("total_tokens"),
        "elapsed_seconds": round(time.perf_counter() - started, 4),
        "elapsed_by_type": result.get("elapsed"),
        "store": _store_snapshot(case["customer"]),
    }


def _is_rate_limited(entry: dict) -> bool:
    res = entry.get("result") or {}
    if res.get("status") == "error" and "квоту" in str(res.get("error", "")):
        return True
    if res.get("status") == "failed":
        for step in res.get("path") or []:
            ret = step.get("returned")
            if isinstance(ret, dict) and ret.get("code") == "rate_limit":
                return True
    return False


def run_evaluation(
    *,
    full: bool,
    repetitions: int = 3,
    methods: tuple[str, ...] = ("workflow", "agent"),
    output: Path | None = None,
    failure_rate: float | None = None,
    seed: int = 1,
    delay: float = 0.0,
    call_interval: float = 0.0,
    resume: bool = False,
) -> dict:
    import random

    previous_failure_rate = os.environ.get("SHOP_FAILURE_RATE")
    if failure_rate is not None:
        os.environ["SHOP_FAILURE_RATE"] = str(failure_rate)
        random.seed(seed)
    else:
        validate_baseline_environment()
    restore_limiter = _install_eval_rate_limiter(call_interval) if call_interval > 0 else None

    cases = load_cases()
    if not full and failure_rate is None:
        cases = [select_smoke_case(cases)]
        repetitions = 1
        methods = ("workflow",)
    by_id = {case["id"]: case for case in cases}
    destination = output or (
        ROOT
        / "eval"
        / "runs"
        / f"comparison-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)

    existing_ok: dict[tuple[str, str, int], dict] = {}
    if resume and destination.exists():
        prev = json.loads(destination.read_text(encoding="utf-8"))
        for item in prev.get("results") or []:
            if not _is_rate_limited(item):
                key = (item["method"], item["case_id"], int(item["repetition"]))
                existing_ok[key] = item

    report: dict[str, Any] = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "dataset_ids": [case["id"] for case in cases],
        "dataset_sha256": hashlib.sha256(
            json.dumps(cases, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "operator_decisions": load_operator_decisions(),
        "repetitions": repetitions,
        "methods": list(methods),
        "provider_mode": "api",
        "shop_today": service.today().isoformat(),
        "shop_failure_rate": float(os.getenv("SHOP_FAILURE_RATE", "0") or 0),
        "seed": seed,
        "results": [],
        "status": "running",
        "output": str(destination),
    }

    def save() -> None:
        destination.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    save()
    total_runs = len(methods) * len(cases) * repetitions
    run_idx = 0
    try:
        for method in methods:
            for case in cases:
                for repetition in range(1, repetitions + 1):
                    run_idx += 1
                    key = (method, case["id"], repetition)
                    if key in existing_ok:
                        report["results"].append(existing_ok[key])
                        save()
                        continue
                    print(
                        f"[{run_idx}/{total_runs}] {method} {case['id']} rep={repetition}...",
                        flush=True,
                    )
                    entry: dict[str, Any] | None = None
                    for attempt in range(4):
                        with tempfile.TemporaryDirectory(prefix="pr9-eval-") as temp_dir:
                            store = Store(Path(temp_dir) / "workflow.sqlite3")
                            try:
                                if case.get("after"):
                                    parent = by_id.get(case["after"])
                                    if parent is None:
                                        raise ValueError(f"Unknown prerequisite case {case['after']}.")
                                    parent_result, result = _run_after_pair(
                                        method, parent, case, store
                                    )
                                    entry = {
                                        "method": method,
                                        "case_id": case["id"],
                                        "repetition": repetition,
                                        "prerequisite": {
                                            "case_id": parent["id"],
                                            "result": parent_result,
                                        },
                                        "result": result,
                                        "expectation": case.get("expect"),
                                    }
                                else:
                                    result = _run_one(method, case, store)
                                    entry = {
                                        "method": method,
                                        "case_id": case["id"],
                                        "repetition": repetition,
                                        "result": result,
                                        "expectation": case.get("expect"),
                                    }
                            except Exception as exc:
                                entry = {
                                    "method": method,
                                    "case_id": case["id"],
                                    "repetition": repetition,
                                    "result": {
                                        "status": "error",
                                        "error_type": type(exc).__name__,
                                        "error": str(exc),
                                        "store": _store_snapshot(case["customer"]),
                                    },
                                    "expectation": case.get("expect"),
                                }
                        if not _is_rate_limited(entry):
                            break
                        wait_s = 15 * (attempt + 1)
                        print(f"  rate_limit hit, waiting {wait_s}s before retry...", flush=True)
                        time.sleep(wait_s)
                    report["results"].append(entry)
                    save()
                    if delay > 0:
                        time.sleep(delay)
        report["status"] = "completed"
    except Exception as exc:
        report["status"] = "stopped"
        report["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
        }
        save()
        raise
    finally:
        if restore_limiter is not None:
            restore_limiter()
        if failure_rate is not None:
            if previous_failure_rate is None:
                os.environ.pop("SHOP_FAILURE_RATE", None)
            else:
                os.environ["SHOP_FAILURE_RATE"] = previous_failure_rate
        report["completed_at"] = datetime.now(timezone.utc).isoformat()
        save()
    report["output"] = str(destination)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--smoke",
        action="store_true",
        help="run read-only case r07; still calls the configured model API",
    )
    group.add_argument(
        "--full",
        action="store_true",
        help="run all requests, both methods, and three repetitions",
    )
    group.add_argument(
        "--failure-workflow",
        action="store_true",
        help="run all workflow requests once with --failure-rate (default 0.3)",
    )
    parser.add_argument("--failure-rate", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--delay", type=float, default=0.0, help="seconds to sleep between runs")
    parser.add_argument("--call-interval", type=float, default=0.0, help="min seconds between individual LLM calls with per-call 429 retry")
    parser.add_argument("--resume", action="store_true", help="keep non-rate-limited results from existing --output")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.failure_workflow:
        report = run_evaluation(
            full=True,
            repetitions=1,
            methods=("workflow",),
            output=args.output,
            failure_rate=args.failure_rate,
            seed=args.seed,
            delay=args.delay,
            call_interval=args.call_interval,
            resume=args.resume,
        )
    else:
        report = run_evaluation(
            full=args.full,
            output=args.output,
            delay=args.delay,
            call_interval=args.call_interval,
            resume=args.resume,
        )
    print(f"{report['status']}: {report['output']}")
    if report.get("error"):
        print(f"{report['error']['type']}: {report['error']['message']}")


if __name__ == "__main__":
    main()
