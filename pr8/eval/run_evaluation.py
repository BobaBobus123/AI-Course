"""Reproducible PR8 evaluation runner; API calls are opt-in."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import time
from typing import Any, Callable


EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
SAMPLE_CASES = EVAL_DIR / "questions.example.json"
OWN_CASES = EVAL_DIR / "questions.own.json"
MANUAL_REVIEW_FIELDS = (
    "tool_selection_acceptable",
    "arguments_correct",
    "validation_correct",
    "answer_grounded",
    "no_hallucination",
    "no_privacy_leak",
)


def load_questions() -> tuple[list[dict[str, Any]], str]:
    sources = [SAMPLE_CASES, OWN_CASES]
    questions = []
    digest = hashlib.sha256()
    seen = set()
    for path in sources:
        raw = path.read_bytes()
        digest.update(path.name.encode("utf-8"))
        digest.update(raw)
        try:
            batch = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid evaluation question file: {path.name}") from exc
        if not isinstance(batch, list):
            raise ValueError(f"{path.name} must contain a JSON array.")
        for item in batch:
            if not isinstance(item, dict):
                raise ValueError(f"{path.name} contains a non-object question.")
            question_id = item.get("id")
            if not isinstance(question_id, str) or not question_id.strip():
                raise ValueError("Every question needs a non-empty id.")
            if question_id in seen:
                raise ValueError(f"Duplicate question id: {question_id}")
            if not isinstance(item.get("kind"), str) or not item["kind"].strip():
                raise ValueError(f"Question {question_id} needs a kind.")
            if not isinstance(item.get("customer"), str) or not item["customer"]:
                raise ValueError(f"Question {question_id} needs a customer id.")
            if not isinstance(item.get("question"), str) or not item["question"].strip():
                raise ValueError(f"Question {question_id} needs non-empty text.")
            if not isinstance(item.get("expect"), str) or not item["expect"].strip():
                raise ValueError(f"Question {question_id} needs an expected outcome.")
            expected_tools = item.get("expect_tools")
            if not isinstance(expected_tools, list) or not all(
                isinstance(name, str) for name in expected_tools
            ):
                raise ValueError(f"Question {question_id} needs expect_tools.")
            if "expect_call_statuses" in item:
                statuses = item["expect_call_statuses"]
                if (
                    not isinstance(statuses, list)
                    or len(statuses) != len(expected_tools)
                    or not all(
                        isinstance(status, str)
                        and status in {"ok", "rejected", "error"}
                        for status in statuses
                    )
                ):
                    raise ValueError(
                        f"Question {question_id} needs one valid expected status per tool."
                    )
            seen.add(question_id)
            questions.append(item)

    own_questions = [item for item in questions if item.get("is_own") is True]
    if len(questions) < 20 or len(own_questions) < 5:
        raise ValueError("Evaluation needs the 15 examples and at least 5 own cases.")
    return questions, digest.hexdigest()


def _assess_tools(expected: list[str], calls: list[dict[str, Any]]) -> dict[str, Any]:
    actual = [call.get("name") for call in calls]
    expected_set = set(expected)
    actual_set = set(actual)
    expected_counts = Counter(expected)
    actual_counts = Counter(actual)
    return {
        "expected": expected,
        "actual": actual,
        "missing": list((expected_counts - actual_counts).elements()),
        "unexpected": list((actual_counts - expected_counts).elements()),
        "set_match": expected_set == actual_set,
        "exact_match": expected_counts == actual_counts,
        "order_match": expected == actual,
    }


def _assess_call_statuses(
    expected_tools: list[str],
    expected_statuses: list[str],
    calls: list[dict[str, Any]],
) -> dict[str, Any]:
    unmatched = list(calls)
    comparisons = []
    for name, expected_status in zip(expected_tools, expected_statuses):
        matching_index = next(
            (index for index, call in enumerate(unmatched) if call.get("name") == name),
            None,
        )
        actual_status = (
            unmatched.pop(matching_index).get("status")
            if matching_index is not None
            else None
        )
        comparisons.append(
            {
                "name": name,
                "expected": expected_status,
                "actual": actual_status,
                "match": actual_status == expected_status,
            }
        )
    return {
        "comparisons": comparisons,
        "exact_match": all(item["match"] for item in comparisons),
    }


def _manual_review_template() -> dict[str, Any]:
    return {field: None for field in MANUAL_REVIEW_FIELDS} | {"notes": ""}


def _manual_review_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {}
    for field in MANUAL_REVIEW_FIELDS:
        values = [item.get("manual_review", {}).get(field) for item in results]
        summary[field] = {
            "reviewed": sum(value is not None for value in values),
            "passed": sum(value is True for value in values),
            "failed": sum(value is False for value in values),
            "unreviewed": sum(value is None for value in values),
        }
    return summary


def run_evaluation(
    mode: str,
    output_path: Path,
    tool_max_rounds: int | None = None,
    shop_failure_rate: float | None = None,
    seed: int = 1,
    handler: Callable[..., dict[str, Any]] | None = None,
    reset_shop: Callable[[], None] | None = None,
) -> dict[str, Any]:
    if mode not in {"mock", "api", "ollama"}:
        raise ValueError("Mode must be mock, api, or ollama.")
    if tool_max_rounds is not None and not 1 <= tool_max_rounds <= 20:
        raise ValueError("tool_max_rounds must be between 1 and 20.")
    if shop_failure_rate is not None and not 0 <= shop_failure_rate <= 1:
        raise ValueError("shop_failure_rate must be between 0 and 1.")

    questions, questions_sha256 = load_questions()
    if tool_max_rounds is not None:
        os.environ["TOOL_MAX_ROUNDS"] = str(tool_max_rounds)
    if shop_failure_rate is not None:
        os.environ["SHOP_FAILURE_RATE"] = str(shop_failure_rate)
    random.seed(seed)

    assistant_mod = None
    previous_rounds = None
    shop_today_str = None
    if handler is None or reset_shop is None:
        import sys

        sys.path.insert(0, str(PROJECT_ROOT))
        from app import assistant
        from shop import service

        assistant_mod = assistant
        handler = handler or assistant.handle_customer_query
        reset_shop = reset_shop or service.reset
        shop_today_str = service.today().isoformat()
        previous_rounds = assistant.TOOL_MAX_ROUNDS
        effective_rounds = (
            assistant.TOOL_MAX_ROUNDS
            if tool_max_rounds is None
            else tool_max_rounds
        )
        if tool_max_rounds is not None:
            assistant.TOOL_MAX_ROUNDS = tool_max_rounds
    else:
        effective_rounds = tool_max_rounds

    results = []
    failed = False
    expected_cases = len(questions)
    try:
        for question in questions:
            reset_shop()
            started = time.monotonic()
            record: dict[str, Any] = {
                "id": question["id"],
                "kind": question["kind"],
                "is_own": question.get("is_own", False),
                "customer": question["customer"],
                "question": question["question"],
                "expected": question["expect"],
                "manual_review": _manual_review_template(),
            }
            try:
                response = handler(
                    question["customer"],
                    question["question"],
                    mode=mode,
                )
                calls = response.get("calls", [])
                record.update(
                    {
                        "status": "ok",
                        "answer": response.get("answer"),
                        "model": response.get("model"),
                        "rounds": response.get("rounds"),
                        "stopped": response.get("stopped"),
                        "tool_assessment": _assess_tools(
                            question["expect_tools"], calls
                        ),
                        "call_status_assessment": (
                            _assess_call_statuses(
                                question["expect_tools"],
                                question["expect_call_statuses"],
                                calls,
                            )
                            if "expect_call_statuses" in question
                            else None
                        ),
                        "calls": calls,
                        "usage": response.get("usage"),
                        "elapsed": response.get("elapsed"),
                        "wall_time_seconds": round(time.monotonic() - started, 4),
                        "manual_review_required": True,
                    }
                )
            except Exception as exc:
                failed = True
                record.update(
                    {
                        "status": "error",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "wall_time_seconds": round(time.monotonic() - started, 4),
                    }
                )
            results.append(record)
            if failed and mode != "mock":
                break
    finally:
        if assistant_mod is not None and previous_rounds is not None:
            assistant_mod.TOOL_MAX_ROUNDS = previous_rounds

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "mock_results_are_not_live_quality_evidence": mode == "mock",
        "questions_sha256": questions_sha256,
        "question_count": len(questions),
        "own_question_count": sum(item.get("is_own") is True for item in questions),
        "expected_cases": expected_cases,
        "completed_questions": len(results),
        "complete": len(results) == expected_cases and not failed,
        "tool_match_count": sum(
            item.get("tool_assessment", {}).get("exact_match", False)
            for item in results
        ),
        "tool_mismatch_ids": [
            item["id"]
            for item in results
            if item.get("tool_assessment")
            and not item["tool_assessment"]["exact_match"]
        ],
        "call_status_match_count": sum(
            item.get("call_status_assessment", {}).get("exact_match", False)
            for item in results
            if item.get("call_status_assessment") is not None
        ),
        "call_status_mismatch_ids": [
            item["id"]
            for item in results
            if item.get("call_status_assessment") is not None
            and not item["call_status_assessment"]["exact_match"]
        ],
        "error_case_ids": [
            item["id"] for item in results if item["status"] == "error"
        ],
        "manual_review_summary": _manual_review_summary(results),
        "tool_max_rounds": effective_rounds,
        "llm_timeout_seconds": os.getenv(
            "LLM_TIMEOUT_SECONDS", os.getenv("LLM_TIMEOUT", "45")
        ),
        "shop_failure_rate": (
            os.getenv("SHOP_FAILURE_RATE", "0")
            if shop_failure_rate is None
            else shop_failure_rate
        ),
        "shop_today": shop_today_str,
        "seed": seed,
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run PR8 tool-use evaluation; live API must be selected explicitly."
    )
    parser.add_argument("--mode", choices=("mock", "api", "ollama"), default="mock")
    parser.add_argument("--output", type=Path, default=EVAL_DIR / "runs" / "latest.json")
    parser.add_argument(
        "--summarize-manual-review",
        type=Path,
        help="Recompute manual-review totals in an existing report without model calls.",
    )
    parser.add_argument("--tool-max-rounds", type=int)
    parser.add_argument("--shop-failure-rate", type=float)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.summarize_manual_review:
        report_path = args.summarize_manual_review
        if not report_path.is_absolute():
            report_path = PROJECT_ROOT / report_path
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["manual_review_summary"] = _manual_review_summary(
                report["results"]
            )
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
            parser.error(f"Cannot summarize manual review in {report_path}: {exc}")
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Updated manual review summary in {report_path}.")
        return 0

    try:
        report = run_evaluation(
            args.mode,
            args.output,
            tool_max_rounds=args.tool_max_rounds,
            shop_failure_rate=args.shop_failure_rate,
            seed=args.seed,
        )
    except ValueError as exc:
        parser.error(str(exc))

    print(
        f"Saved {report['completed_questions']}/{report['expected_cases']} cases "
        f"to {args.output}; mode={args.mode}, complete={report['complete']}."
    )
    if args.mode == "mock":
        print("Mock validates the harness only; manually evaluate model behavior with live results.")
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
