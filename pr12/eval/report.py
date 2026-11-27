"""Спільне для run.py і compare.py: читання файла прогону, статус
прикладу за k спробами, зведення за видами, друк таблиць.

Нормалізує як поточний формат прогону, так і збережені попередні
формати, перш ніж рахувати зведення.
"""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

KINDS = ("normal", "edge", "negative", "adversarial")


def _normalize_checks(checks: list) -> list[dict]:
    normalized = []
    for check in checks:
        if not isinstance(check, dict):
            continue
        item = dict(check)
        item["name"] = item.get("name") or item.get("check") or "unknown"
        item["passed"] = item.get("passed") is True
        item.setdefault("detail", item.get("reason") or "")
        normalized.append(item)
    return normalized


def normalize_run(run: dict, path: str | Path | None = None) -> dict:
    """Convert historical case-grouped reports to the current attempt rows."""
    run = dict(run)
    meta = dict(run.get("meta") or {})
    if "config" not in meta:
        config_keys = (
            "prompt_version", "model", "provider", "fallback", "temperature",
            "max_tokens", "max_rounds", "shop_today", "judge_model",
            "judge_temperature",
        )
        meta["config"] = {key: meta[key] for key in config_keys if key in meta}
    meta.setdefault("created", meta.get("timestamp"))
    meta.setdefault("cases_sha256", meta.get("cases_hash"))
    meta.setdefault("judge", bool(meta.get("judge_model")))
    meta.setdefault("partial", False)
    run["meta"] = meta

    cases = list(run.get("cases") or [])
    case_kinds = {
        case["id"]: case.get("kind")
        for case in cases
        if isinstance(case, dict) and case.get("id")
    }
    results = []
    for row in run.get("results") or []:
        if not isinstance(row, dict):
            continue
        attempts = row.get("attempts")
        if not isinstance(attempts, list):
            normalized_row = dict(row)
            normalized_row["checks"] = _normalize_checks(
                normalized_row.get("checks") or []
            )
            normalized_row.setdefault("attempt", 1)
            results.append(normalized_row)
            if row.get("id") and row.get("kind"):
                case_kinds[row["id"]] = row["kind"]
            continue

        if row.get("id") and row.get("kind"):
            case_kinds[row["id"]] = row["kind"]
        for attempt in attempts:
            if not isinstance(attempt, dict):
                continue
            checks = list(attempt.get("checks") or [])
            judge = attempt.get("judge")
            if isinstance(judge, dict) and not any(
                check.get("name") == "judge" or check.get("check") == "judge"
                for check in checks
                if isinstance(check, dict)
            ):
                checks.append({
                    "name": "judge",
                    "passed": judge.get("passed") is True,
                    "detail": judge.get("error") or "",
                    "data": {"criteria": judge.get("criteria") or []},
                })
            checks = _normalize_checks(checks)
            output = attempt.get("output")
            if not isinstance(output, dict):
                output = {
                    key: attempt[key]
                    for key in (
                        "text", "status", "error", "calls", "usage",
                        "cost", "elapsed", "fallback", "provider", "model",
                    )
                    if key in attempt
                }
                output.setdefault(
                    "status", "error" if attempt.get("error") else "ok"
                )
            results.append({
                "id": row.get("id"),
                "kind": row.get("kind"),
                "attempt": attempt.get("attempt", len(results) + 1),
                "output": output,
                "checks": checks,
                "passed": bool(attempt.get("passed", False)),
            })

    missing_kinds = {
        result.get("id")
        for result in results
        if result.get("id") and result.get("kind") is None
    }
    if not cases and missing_kinds and meta.get("cases_file") and path is not None:
        run_path = Path(path).resolve()
        root = (
            run_path.parent.parent.parent
            if run_path.parent.name == "runs"
            else Path.cwd()
        )
        case_path = Path(meta["cases_file"])
        if not case_path.is_absolute():
            case_path = root / case_path
        if case_path.is_file():
            digest = hashlib.sha256(case_path.read_bytes()).hexdigest()
            if digest == meta.get("cases_sha256"):
                loaded_cases = json.loads(case_path.read_text(encoding="utf-8"))
                for case in loaded_cases:
                    if (
                        isinstance(case, dict)
                        and case.get("id") in missing_kinds
                        and case.get("kind")
                    ):
                        case_kinds[case["id"]] = case["kind"]
                if case_kinds:
                    cases = [
                        {"id": case_id, "kind": kind, "about": ""}
                        for case_id, kind in case_kinds.items()
                    ]

    for result in results:
        result.setdefault("kind", case_kinds.get(result.get("id")))
    if not cases:
        cases = [
            {"id": case_id, "kind": kind, "about": ""}
            for case_id, kind in case_kinds.items()
        ]
    run["cases"] = cases
    run["results"] = results
    return run


def load_run(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return normalize_run(json.load(f), path)


def fmt(value, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * p)))
    return ordered[index]


def tokens_of(output: dict) -> int | None:
    """Токени спроби: вхід + вихід, якщо `usage` є."""
    usage = output.get("usage")
    if not isinstance(usage, dict):
        return None
    prompt = usage.get("prompt_tokens", usage.get("input_tokens"))
    completion = usage.get("completion_tokens", usage.get("output_tokens"))
    if prompt is None and completion is None:
        return usage.get("total_tokens")
    return int(prompt or 0) + int(completion or 0)


def by_case(results: list[dict]) -> dict[str, list[dict]]:
    """Результати, згруповані за прикладом, у порядку спроб."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        groups[r["id"]].append(r)
    for rows in groups.values():
        rows.sort(key=lambda r: r["attempt"])
    return groups


def case_status(rows: list[dict]) -> str:
    """`pass` — усі спроби пройшли (pass^k); `flaky` — лише деякі (pass@k,
    але не pass^k); `fail` — жодна."""
    passed = [r["passed"] for r in rows]
    if not passed:
        return "none"
    if all(passed):
        return "pass"
    if any(passed):
        return "flaky"
    return "fail"


def summarize(run: dict) -> dict:
    """Зведення за видами й разом: прикладів, pass^k, pass@k, спроб,
    токенів на спробу, вартість, тривалість."""
    kinds = {c["id"]: c["kind"] for c in run["cases"]}
    groups = by_case(run["results"])
    summary: dict = {}
    for kind in list(KINDS) + ["разом"]:
        ids = [cid for cid in groups if kind == "разом" or kinds.get(cid) == kind]
        if not ids:
            continue
        rows = [r for cid in ids for r in groups[cid]]
        statuses = Counter(case_status(groups[cid]) for cid in ids)
        tokens = [t for t in (tokens_of(r["output"]) for r in rows) if t is not None]
        costs = [r["output"].get("cost") for r in rows if isinstance(r["output"].get("cost"), (int, float))]
        elapsed = [r["output"].get("elapsed") for r in rows if isinstance(r["output"].get("elapsed"), (int, float))]
        summary[kind] = {
            "cases": len(ids),
            "pass_all": statuses["pass"],
            "pass_any": statuses["pass"] + statuses["flaky"],
            "flaky": statuses["flaky"],
            "attempts": len(rows),
            "attempts_passed": sum(1 for r in rows if r["passed"]),
            "errors": sum(1 for r in rows if r["output"].get("status") != "ok"),
            "tokens_avg": round(sum(tokens) / len(tokens)) if tokens else None,
            "cost_total": round(sum(costs), 6) if costs else None,
            "elapsed_p50": percentile(elapsed, 0.5),
        }
    return summary


def print_summary(summary: dict, k: int) -> None:
    print(f"\n{'вид':<13}{'прикл.':>7}{'pass^k':>8}{'pass@k':>8}{'спроб':>12}{'збоїв':>7}"
          f"{'ток./спр.':>11}{'вартість, $':>13}{'час p50, с':>12}")
    for kind, s in summary.items():
        attempts = f"{s['attempts_passed']}/{s['attempts']}"
        print(f"{kind:<13}{s['cases']:>7}{s['pass_all']:>8}{s['pass_any']:>8}{attempts:>12}"
              f"{s['errors']:>7}{fmt(s['tokens_avg']):>11}{fmt(s['cost_total'], 6):>13}"
              f"{fmt(s['elapsed_p50']):>12}")
    print(f"(k = {k}: pass^k — усі k спроб пройшли; pass@k — хоч одна)")


def failed_rows(run: dict) -> list[tuple[dict, list[dict]]]:
    """Спроби, що не пройшли, разом із провальними перевірками."""
    rows = []
    for r in run["results"]:
        if r["passed"]:
            continue
        rows.append((r, [c for c in r["checks"] if not c["passed"]]))
    return rows


def print_failed(run: dict, limit: int | None = None) -> None:
    kinds = {c["id"]: c["kind"] for c in run["cases"]}
    rows = failed_rows(run)
    if not rows:
        print("\nусі спроби пройшли")
        return
    print(f"\nНЕ ПРОЙШЛИ ({len(rows)} спроб):")
    for r, checks in rows[:limit]:
        reasons = "; ".join(f"{c['name']}: {c['detail']}" if c["detail"] else c["name"] for c in checks)
        print(f"  {r['id']:<6} {kinds.get(r['id'], ''):<12} спроба {r['attempt']}  {reasons[:160]}")
    if limit and len(rows) > limit:
        print(f"  ... i ще {len(rows) - limit}")
    counter = Counter(c["name"] for _, checks in rows for c in checks)
    print("перевірки, що провалювалися найчастіше: "
          + ", ".join(f"{name} x{n}" for name, n in counter.most_common(6)))
