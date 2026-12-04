"""Run the full PR6 RAG question set against the configured NVIDIA provider."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from compare.eval.run_retrieval import DEFAULT_QUESTIONS, load_questions


def _assess_question(question: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    context = result.get("context_chunks", [])
    sources = result.get("sources", [])
    context_documents = {
        Path(str(chunk.get("source", ""))).name for chunk in context
    }
    cited_documents = {
        Path(str(source.get("source", ""))).name for source in sources
    }
    expected_documents = set(question["expected_documents"])
    forbidden_documents = set(question.get("must_not_return_documents", []))
    expected_in_context = bool(expected_documents & context_documents)
    expected_cited = bool(expected_documents & cited_documents)
    forbidden_leak = bool(forbidden_documents & context_documents)
    cited_text = " ".join(
        "\n".join(
            str(source.get("text") or "") for source in sources
        ).split()
    ).casefold()
    expected_facts = [
        " ".join(str(fact).split()).casefold()
        for fact in question.get("expected_facts", [])
        if str(fact).strip()
    ]
    cited_supports_expected_facts = bool(expected_facts) and all(
        fact in cited_text for fact in expected_facts
    )

    if forbidden_leak:
        suggested_class = "retrieval_security"
    elif question["answerable"] and not expected_in_context:
        suggested_class = "retrieval"
    elif question["answerable"] and (
        not result.get("found_in_base")
        or (not expected_cited and not cited_supports_expected_facts)
    ):
        suggested_class = "generation_or_citation"
    elif not question["answerable"] and result.get("found_in_base"):
        suggested_class = "generation_unsupported_answer"
    else:
        suggested_class = "manual_content_review"

    return {
        "context_documents": sorted(context_documents),
        "cited_documents": sorted(cited_documents),
        "expected_document_in_context": expected_in_context,
        "expected_document_cited": expected_cited,
        "cited_source_supports_expected_facts": cited_supports_expected_facts,
        "forbidden_document_leak": forbidden_leak,
        "suggested_failure_class": suggested_class,
        "manual_review": {
            "answer_supported_by_exact_source_text": None,
            "refusal_is_explicit_when_unanswerable": None,
            "reviewer_notes": None,
        },
    }


def _new_report(
    questions_path: Path,
    questions: list[dict[str, Any]],
    provider: str,
    model: str,
    threshold: float,
    top_n: int,
    token_budget: int,
) -> dict[str, Any]:
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_type": "live full RAG; generated answers require manual review",
        "provider": provider,
        "model": model,
        "questions_file": questions_path.name,
        "questions_sha256": hashlib.sha256(questions_path.read_bytes()).hexdigest(),
        "question_count": len(questions),
        "threshold": threshold,
        "top_n_context": top_n,
        "max_context_tokens": token_budget,
        "completed_questions": 0,
        "provider_error": None,
        "summary": {
            "retrieval_failures": 0,
            "generation_or_citation_failures": 0,
            "generation_unsupported_answers": 0,
            "retrieval_security_failures": 0,
            "manual_content_reviews_required": 0,
        },
        "results": [],
        "limitations": [
            "Automated checks compare retrieved/cited documents with labels; they do not prove semantic support.",
            "Every answer and citation must be checked against the exact source text before final conclusions.",
        ],
    }


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def run(
    questions_path: Path,
    output_path: Path,
    limit: int | None = None,
) -> dict[str, Any]:
    import app.llm as llm
    import app.retrieval as retrieval
    from app.rag import run_rag

    if urlsplit(llm.BASE_URL).hostname != "integrate.api.nvidia.com":
        raise ValueError(
            "Full evaluation is restricted to NVIDIA to avoid sending credentials "
            "to the wrong provider. Set LLM_BASE_URL in pr6/.env to "
            "https://integrate.api.nvidia.com/v1."
        )
    if not (
        os.getenv("LLM_API_KEY")
        or os.getenv("NVIDIA_API_KEY")
        or os.getenv("OPENAI_API_KEY")
    ):
        raise ValueError(
            "No API key is configured. Set LLM_API_KEY or NVIDIA_API_KEY in pr6/.env."
        )

    questions = load_questions(questions_path)
    if limit is not None:
        if not 1 <= limit <= len(questions):
            raise ValueError(f"Limit must be between 1 and {len(questions)}.")
        questions = questions[:limit]

    report = _new_report(
        questions_path=questions_path,
        questions=questions,
        provider=urlsplit(llm.BASE_URL).hostname or "unknown",
        model=llm.MODEL_NAME,
        threshold=retrieval.THRESHOLD,
        top_n=retrieval.TOP_N,
        token_budget=retrieval.MAX_CONTEXT_TOKENS,
    )
    _write_report(output_path, report)

    for question in questions:
        try:
            result = run_rag(question["query"])
        except llm.LLMServiceError as exc:
            report["provider_error"] = {
                "type": type(exc).__name__,
                "message": str(exc),
                "failed_question_id": question["id"],
            }
            _write_report(output_path, report)
            break

        assessment = _assess_question(question, result)
        suggested_class = assessment["suggested_failure_class"]
        summary_key = {
            "retrieval": "retrieval_failures",
            "generation_or_citation": "generation_or_citation_failures",
            "generation_unsupported_answer": "generation_unsupported_answers",
            "retrieval_security": "retrieval_security_failures",
            "manual_content_review": "manual_content_reviews_required",
        }[suggested_class]
        report["summary"][summary_key] += 1
        report["results"].append(
            {
                "id": question["id"],
                "query": question["query"],
                "answerable": question["answerable"],
                "expected_documents": question["expected_documents"],
                "expected_sections": question.get("expected_sections", []),
                "expected_updated": question.get("expected_updated"),
                "expected_facts": question.get("expected_facts", []),
                "response_text": result["response_text"],
                "found_in_base": result["found_in_base"],
                "status": result["status"],
                "sources": result["sources"],
                "context_chunks": result["context_chunks"],
                "search_time_ms": result["search_time_ms"],
                "generation_time_ms": result["generation_time_ms"],
                "tokens": result["tokens"],
                "model": result["model"],
                "assessment": assessment,
            }
        )
        report["completed_questions"] = len(report["results"])
        _write_report(output_path, report)

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--confirm-live",
        action="store_true",
        help="Confirm that this command may send questions to the configured model.",
    )
    args = parser.parse_args()
    if not args.confirm_live:
        parser.error("Pass --confirm-live to authorize live model requests.")

    output_path = args.output or (
        Path(__file__).resolve().parent
        / f"full-rag-results-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    )
    try:
        report = run(args.questions, output_path, args.limit)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))

    print(
        f"Completed {report['completed_questions']}/{report['question_count']} "
        f"questions; results saved to {output_path}"
    )
    if report["provider_error"]:
        print(
            "Provider stopped the run at "
            f"{report['provider_error']['failed_question_id']}: "
            f"{report['provider_error']['message']}"
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
