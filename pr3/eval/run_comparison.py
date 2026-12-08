"""Reproducible live comparison for the PR3 support assistant."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES = PROJECT_ROOT / "eval" / "expected.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "eval" / "comparison_results.json"
CONTEXT_FILE = PROJECT_ROOT / "context.md"

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cases(path: Path) -> list[dict[str, Any]]:
    try:
        cases = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read valid evaluation cases from {path}") from exc

    if not isinstance(cases, list) or not cases:
        raise ValueError("Evaluation cases must be a non-empty JSON array.")

    seen_ids = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Every evaluation case must be a JSON object.")
        case_id = case.get("id")
        query = case.get("query")
        keywords = case.get("expected_keywords")
        answerable = case.get("should_answer_from_rules")
        match_mode = case.get("keyword_match", "all")
        if not isinstance(case_id, (str, int)) or not str(case_id).strip():
            raise ValueError("Every evaluation case needs a non-empty id.")
        if case_id in seen_ids:
            raise ValueError(f"Duplicate evaluation case id: {case_id}")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"Case {case_id} needs a non-empty query.")
        if not isinstance(keywords, list) or not keywords or not all(
            isinstance(keyword, str) and keyword.strip() for keyword in keywords
        ):
            raise ValueError(f"Case {case_id} needs non-empty expected_keywords.")
        if not isinstance(answerable, bool):
            raise ValueError(
                f"Case {case_id} needs boolean should_answer_from_rules."
            )
        if match_mode not in {"all", "any"}:
            raise ValueError(f"Case {case_id} keyword_match must be 'all' or 'any'.")
        seen_ids.add(case_id)

    return cases


def assess_answer(answer: str, case: dict[str, Any]) -> dict[str, Any]:
    normalized_answer = " ".join(answer.casefold().split())
    checks = [
        {
            "keyword": keyword,
            "matched": " ".join(keyword.casefold().split()) in normalized_answer,
        }
        for keyword in case["expected_keywords"]
    ]
    matches = [item["matched"] for item in checks]
    keyword_match = (
        all(matches) if case.get("keyword_match", "all") == "all" else any(matches)
    )
    return {
        "keyword_match": keyword_match,
        "keyword_checks": checks,
        "expected_answer_from_rules": case["should_answer_from_rules"],
        "manual_review_required": True,
    }


def run(
    cases_path: Path,
    output_path: Path,
    temperatures: list[float],
    continue_on_error: bool = False,
) -> dict[str, Any]:
    cases = load_cases(cases_path)
    if not CONTEXT_FILE.is_file():
        raise ValueError(f"Rules file is missing: {CONTEXT_FILE}")

    # Import after checking the data files; the application loads provider settings here.
    sys.path.insert(0, str(PROJECT_ROOT))
    from app.inference import MODEL_NAME, generate_support_response

    report: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": MODEL_NAME,
        "cases_file": str(cases_path.name),
        "cases_sha256": _sha256(cases_path),
        "context_sha256": _sha256(CONTEXT_FILE),
        "temperatures": temperatures,
        "case_count": len(cases),
        "expected_call_count": len(cases) * len(temperatures),
        "completed_call_count": 0,
        "complete": True,
        "results": [],
    }

    stop = False
    for temperature in temperatures:
        for case in cases:
            started = time.monotonic()
            record: dict[str, Any] = {
                "case_id": case["id"],
                "query": case["query"],
                "temperature": temperature,
                "should_answer_from_rules": case["should_answer_from_rules"],
            }
            try:
                result = generate_support_response(case["query"], temperature)
                answer = result["response"]
                record.update(
                    {
                        "status": "ok",
                        "answer": answer,
                        "model": result["model"],
                        "elapsed_seconds": result["execution_time_seconds"],
                        "assessment": assess_answer(answer, case),
                    }
                )
            except Exception as exc:
                elapsed = round(time.monotonic() - started, 4)
                status_code = getattr(exc, "status_code", None)
                record.update(
                    {
                        "status": "error",
                        "http_status": status_code,
                        "error_type": type(exc).__name__,
                        "elapsed_seconds": elapsed,
                    }
                )
                logger.error(
                    "Case %s at temperature %.2f failed (%s, HTTP %s).",
                    case["id"],
                    temperature,
                    type(exc).__name__,
                    status_code or "unknown",
                )
                report["complete"] = False
                stop = not continue_on_error
            report["results"].append(record)
            report["completed_call_count"] += 1
            if stop:
                break
        if stop:
            break

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare PR3 model responses on the prepared support queries."
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--temperatures",
        type=float,
        nargs="+",
        default=[0.1, 1.0],
        help="One or more temperatures from 0 to 2 (default: 0.1 1.0).",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue after provider errors; may consume more requests.",
    )
    args = parser.parse_args()
    if any(not 0 <= value <= 2 for value in args.temperatures):
        parser.error("Temperatures must be between 0 and 2.")
    if len(set(args.temperatures)) != len(args.temperatures):
        parser.error("Temperatures must not contain duplicates.")
    return args


def main() -> int:
    args = parse_args()
    try:
        report = run(
            args.cases,
            args.output,
            args.temperatures,
            continue_on_error=args.continue_on_error,
        )
    except ValueError as exc:
        logger.error("%s", exc)
        return 2

    print(
        f"Saved {report['completed_call_count']}/"
        f"{report['expected_call_count']} results to {args.output}"
    )
    if not report["complete"]:
        print("Evaluation is incomplete; fix provider access and rerun.")
        return 1
    print("Every answer is flagged for manual review before drawing conclusions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
