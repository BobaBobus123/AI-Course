"""Compare semantic retrieval and BM25 on the labeled PR5 query set."""

import argparse
import datetime
import json
import math
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from app.index import search_vector  # noqa: E402
from app.keyword import search_bm25  # noqa: E402
from app.main import DEFAULT_THRESHOLD  # noqa: E402


def _metrics(results: list[dict[str, Any]], expected_source: str) -> dict[str, Any]:
    sources = [result["source"] for result in results]
    return {
        "hit_at_1": bool(sources and sources[0] == expected_source),
        "hit_at_3": expected_source in sources[:3],
        "rank": sources.index(expected_source) + 1 if expected_source in sources else None,
    }


def _threshold_f1(
    rows: list[tuple[list[dict[str, Any]], str]], threshold: float
) -> float:
    true_positive = false_positive = false_negative = 0
    for results, expected_source in rows:
        selected = [
            item for item in results[:3] if item["score"] >= threshold
        ]
        relevant = sum(item["source"] == expected_source for item in selected)
        true_positive += relevant
        false_positive += len(selected) - relevant
        false_negative += int(
            not any(item["source"] == expected_source for item in selected)
        )
    denominator = 2 * true_positive + false_positive + false_negative
    return 2 * true_positive / denominator if denominator else 0.0


def _load_cases(path: Path) -> list[dict[str, Any]]:
    try:
        cases = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Cannot read query set {path}: {exc}") from exc
    if not isinstance(cases, list) or not cases:
        raise SystemExit("Query set must be a non-empty JSON list")
    ids = set()
    for case in cases:
        if (
            not isinstance(case, dict)
            or not case.get("id")
            or case["id"] in ids
            or case.get("split") not in {"development", "validation"}
            or not isinstance(case.get("query"), str)
            or not case["query"].strip()
            or not case.get("expected_source")
            or not isinstance(case.get("filters", {}), dict)
        ):
            raise SystemExit(f"Invalid or duplicate query case: {case!r}")
        ids.add(case["id"])
    if len(cases) < 12:
        raise SystemExit("At least 12 labeled queries are required")
    if not any(case["split"] == "development" for case in cases):
        raise SystemExit("At least one development query is required")
    if not any(case["split"] == "validation" for case in cases):
        raise SystemExit("At least one validation query is required")
    return cases


def evaluate(cases: list[dict[str, Any]], configured_threshold: float) -> dict[str, Any]:
    retrievals = []
    vector_development = []
    for case in cases:
        vector = search_vector(
            case["query"],
            top_k=100,
            threshold=-1.0,
            filters=case.get("filters"),
        )
        keyword = search_bm25(
            case["query"], top_k=100, filters=case.get("filters")
        )
        retrievals.append({"case": case, "vector": vector, "keyword": keyword})
        if case["split"] == "development":
            vector_development.append((vector, case["expected_source"]))

    candidates = sorted({
        round(float(item["score"]), 4)
        for results, _ in vector_development
        for item in results[:3]
    })
    if not candidates:
        raise SystemExit("No vector results for development queries; check the index")
    selected_threshold = max(
        candidates,
        key=lambda value: (
            _threshold_f1(vector_development, value),
            value,
        ),
    )

    rows = []
    for retrieval in retrievals:
        case = retrieval["case"]
        semantic = retrieval["vector"]
        keyword = retrieval["keyword"]
        thresholded_semantic = [
            item for item in semantic if item["score"] >= selected_threshold
        ]
        configured_semantic = [
            item for item in semantic if item["score"] >= configured_threshold
        ]
        rows.append({
            "id": case["id"],
            "split": case["split"],
            "query": case["query"],
            "expected_source": case["expected_source"],
            "filters": case.get("filters", {}),
            "semantic": {
                "top_1": semantic[:1],
                "top_3": semantic[:3],
                "hit_at_1": _metrics(semantic, case["expected_source"])["hit_at_1"],
                "hit_at_3": _metrics(semantic, case["expected_source"])["hit_at_3"],
                "configured_threshold_hit_at_3": _metrics(
                    configured_semantic, case["expected_source"]
                )["hit_at_3"],
                "calibrated_threshold_hit_at_3": _metrics(
                    thresholded_semantic, case["expected_source"]
                )["hit_at_3"],
            },
            "keyword": {
                "top_1": keyword[:1],
                "top_3": keyword[:3],
                "hit_at_1": _metrics(keyword, case["expected_source"])["hit_at_1"],
                "hit_at_3": _metrics(keyword, case["expected_source"])["hit_at_3"],
            },
        })

    def summary(split: str, mode: str) -> dict[str, Any]:
        selected = (
            rows if split == "all"
            else [row for row in rows if row["split"] == split]
        )
        prefix = "semantic" if mode == "semantic" else "keyword"
        h1 = sum(row[prefix]["hit_at_1"] for row in selected)
        h3 = sum(row[prefix]["hit_at_3"] for row in selected)
        return {
            "queries": len(selected),
            "hit_at_1": h1,
            "hit_at_3": h3,
            "hit_at_1_rate": round(h1 / len(selected), 4) if selected else None,
            "hit_at_3_rate": round(h3 / len(selected), 4) if selected else None,
        }

    validation = [row for row in rows if row["split"] == "validation"]
    calibrated_hits = sum(
        row["semantic"]["calibrated_threshold_hit_at_3"] for row in validation
    )
    configured_hits = sum(
        row["semantic"]["configured_threshold_hit_at_3"] for row in validation
    )
    return {
        "meta": {
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "query_count": len(cases),
            "configured_threshold": configured_threshold,
            "selected_threshold": selected_threshold,
            "threshold_selection": (
                "maximize development-set F1 over top-3 semantic results; "
                "validation set was not used to select threshold"
            ),
            "bm25_filter_order": "filter eligible chunks before BM25 ranking",
        },
        "summary": {
            "development": {
                "semantic": summary("development", "semantic"),
                "keyword": summary("development", "keyword"),
                "semantic_f1_at_3_selected_threshold": round(
                    _threshold_f1(vector_development, selected_threshold), 4
                ),
            },
            "validation": {
                "semantic": summary("validation", "semantic"),
                "keyword": summary("validation", "keyword"),
                "semantic_hit_at_3_configured_threshold": (
                    f"{configured_hits}/{len(validation)}"
                ),
                "semantic_hit_at_3_selected_threshold": (
                    f"{calibrated_hits}/{len(validation)}"
                ),
            },
            "all": {
                "semantic": summary("all", "semantic"),
                "keyword": summary("all", "keyword"),
            },
        },
        "results": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--queries",
        type=Path,
        default=Path(__file__).with_name("queries.json"),
    )
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not -1.0 <= args.threshold <= 1.0 or math.isnan(args.threshold):
        raise SystemExit("--threshold must be between -1 and 1")
    cases = _load_cases(args.queries)
    report = evaluate(cases, args.threshold)
    out = args.out or (
        Path(__file__).parent
        / f"results-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"meta": report["meta"], "summary": report["summary"], "out": str(out)},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
