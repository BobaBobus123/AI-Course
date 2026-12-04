"""Run the PR6 retrieval-only benchmark without calling the language model."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_QUESTIONS = Path(__file__).resolve().parent / "questions.json"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "retrieval-results.json"


def load_questions(path: Path) -> list[dict[str, Any]]:
    try:
        questions = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read valid questions from {path}") from exc

    if not isinstance(questions, list) or not 12 <= len(questions) <= 15:
        raise ValueError("The PR6 evaluation set must contain 12–15 questions.")

    seen_ids = set()
    for question in questions:
        if not isinstance(question, dict):
            raise ValueError("Every question must be a JSON object.")
        question_id = question.get("id")
        if not isinstance(question_id, str) or not question_id.strip():
            raise ValueError("Every question needs a non-empty string id.")
        if question_id in seen_ids:
            raise ValueError(f"Duplicate question id: {question_id}")
        if not isinstance(question.get("query"), str) or not question["query"].strip():
            raise ValueError(f"Question {question_id} needs a non-empty query.")
        if not isinstance(question.get("answerable"), bool):
            raise ValueError(f"Question {question_id} needs boolean answerable.")
        expected_documents = question.get("expected_documents")
        if not isinstance(expected_documents, list) or not all(
            isinstance(name, str) and name for name in expected_documents
        ):
            raise ValueError(
                f"Question {question_id} needs a list of expected_documents."
            )
        if question["answerable"] != bool(expected_documents):
            raise ValueError(
                f"Question {question_id}: answerable must match expected_documents."
            )
        seen_ids.add(question_id)
    return questions


def run(
    questions_path: Path,
    output_path: Path,
    threshold: float | None = None,
) -> dict[str, Any]:
    questions = load_questions(questions_path)
    if threshold is not None and not -1.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between -1 and 1.")

    import app.retrieval as retrieval
    from app.embeddings import MODEL_NAME as EMBEDDING_MODEL_NAME

    effective_threshold = retrieval.THRESHOLD if threshold is None else threshold
    docs_at_3 = 0
    sections_at_3 = 0
    dates_at_3 = 0
    results = []
    answerable_hits_at_1 = 0
    answerable_hits_at_3 = 0
    answerable_count = 0
    unanswerable_no_results = 0
    forbidden_document_leaks = 0

    original_threshold = retrieval.THRESHOLD
    try:
        retrieval.THRESHOLD = effective_threshold
        for question in questions:
            chunks = retrieval.retrieve_and_filter_chunks(question["query"])
            ranked = [
                {
                    "document": Path(str(chunk.get("source", ""))).name,
                    "section": chunk.get("section"),
                    "updated": (chunk.get("metadata") or {}).get("updated"),
                    "score": round(float(chunk.get("score", 0.0)), 6),
                }
                for chunk in chunks[:3]
            ]
            context_documents = [
                Path(str(chunk.get("source", ""))).name
                for chunk in chunks[: retrieval.TOP_N]
            ]
            expected_documents = set(question["expected_documents"])
            retrieved_documents = [item["document"] for item in ranked]
            hit_at_1 = bool(
                question["answerable"]
                and retrieved_documents
                and retrieved_documents[0] in expected_documents
            )
            hit_at_3 = bool(
                question["answerable"]
                and expected_documents.intersection(retrieved_documents)
            )
            matching_source_entries = [
                item for item in ranked if item["document"] in expected_documents
            ]
            docs_at_3 += int(bool(matching_source_entries))
            matching_sections = [
                item for item in matching_source_entries
                if any(
                    str(item["section"] or "").endswith(expected_section)
                    for expected_section in question.get("expected_sections", [])
                )
            ]
            sections_at_3 += int(bool(matching_sections))
            dates_at_3 += int(
                any(
                    item["updated"] == question.get("expected_updated")
                    for item in matching_sections
                )
            )
            forbidden = set(question.get("must_not_return_documents", []))
            leaked = bool(forbidden.intersection(context_documents))

            if question["answerable"]:
                answerable_count += 1
                answerable_hits_at_1 += int(hit_at_1)
                answerable_hits_at_3 += int(hit_at_3)
            elif not retrieved_documents:
                unanswerable_no_results += 1
            forbidden_document_leaks += int(leaked)

            results.append(
                {
                    "id": question["id"],
                    "query": question["query"],
                    "answerable": question["answerable"],
                    "expected_documents": question["expected_documents"],
                    "expected_sections": question.get("expected_sections", []),
                    "expected_updated": question.get("expected_updated"),
                    "expected_facts": question.get("expected_facts", []),
                    "ranked_results": ranked,
                    "context_documents": context_documents,
                    "hit_at_1": hit_at_1,
                    "hit_at_3": hit_at_3,
                    "expected_document_found_at_3": bool(matching_source_entries),
                    "expected_section_found_at_3": bool(matching_sections),
                    "expected_date_matches_at_3": any(
                        item["updated"] == question.get("expected_updated")
                        for item in matching_sections
                    ),
                    "no_results_for_unanswerable": (
                        not question["answerable"] and not retrieved_documents
                    ),
                    "forbidden_document_leak": leaked,
                    "generation_and_citation_review_required": True,
                }
            )
    finally:
        retrieval.THRESHOLD = original_threshold

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_type": "local retrieval-only; no LLM generation",
        "questions_file": questions_path.name,
        "questions_sha256": hashlib.sha256(questions_path.read_bytes()).hexdigest(),
        "embedding_model": EMBEDDING_MODEL_NAME,
        "threshold": effective_threshold,
        "top_k": retrieval.TOP_K,
        "top_n_context": retrieval.TOP_N,
        "max_context_tokens": retrieval.MAX_CONTEXT_TOKENS,
        "answerable_question_count": answerable_count,
        "hit_at_1": {
            "hits": answerable_hits_at_1,
            "total": answerable_count,
            "rate": answerable_hits_at_1 / answerable_count if answerable_count else 0,
        },
        "hit_at_3": {
            "hits": answerable_hits_at_3,
            "total": answerable_count,
            "rate": answerable_hits_at_3 / answerable_count if answerable_count else 0,
        },
        "expected_document_at_3": {
            "matches": docs_at_3,
            "total": answerable_count,
        },
        "expected_section_at_3": {
            "matches": sections_at_3,
            "total": answerable_count,
        },
        "expected_date_at_3": {
            "matches": dates_at_3,
            "total": answerable_count,
        },
        "unanswerable_question_count": len(questions) - answerable_count,
        "unanswerable_no_results": unanswerable_no_results,
        "forbidden_document_leaks_in_model_context": forbidden_document_leaks,
        "results": results,
        "limitations": [
            "This run measures retrieval only, not generated answer quality.",
            "Expected document labels require manual review against the source documents.",
            "A retrieved source does not prove that the generated answer is supported.",
        ],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate local PR6 retrieval without a live LLM call."
    )
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--threshold",
        type=float,
        help="Override the configured similarity threshold for a one-change run.",
    )
    args = parser.parse_args()
    try:
        report = run(args.questions, args.output, args.threshold)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))

    print(
        f"Retrieval-only results: hit@1 "
        f"{report['hit_at_1']['hits']}/{report['hit_at_1']['total']}, "
        f"hit@3 {report['hit_at_3']['hits']}/{report['hit_at_3']['total']}; "
        f"threshold={report['threshold']}"
    )
    print(f"Saved {args.output}; inspect citations and generated answers separately.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
