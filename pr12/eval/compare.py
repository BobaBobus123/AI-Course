"""Порівняння двох прогонів: що змінилося після зміни prompt, моделі чи
налаштувань — за видами, і головне — перелік регресій.

    python eval/compare.py eval/runs/drafts-before.json eval/runs/drafts-after.json
    python eval/compare.py eval/runs/drafts-before.json          # показати один прогін ще раз

Регресія — приклад, який у першому прогоні проходив усі k спроб, а в
другому — не всі. Поліпшення — навпаки. Нестабільні — ті, що в будь-якому
з прогонів проходили лише частину спроб: на них різниця між прогонами
може бути шумом, а не наслідком зміни.

Готовий інструмент; змінювати не потрібно.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import report  # noqa: E402

CONFIG_KEYS = ("prompt_version", "model", "provider", "fallback", "temperature", "max_tokens",
               "max_rounds", "shop_today", "judge_model", "judge_temperature")


def describe(run: dict, title: str) -> None:
    meta = run["meta"]
    config = meta.get("config") or {}
    print(f"{title}: {meta.get('label') or '(без позначки)'} — {meta.get('created')}")
    print(f"  функція {meta.get('target')}; k = {meta.get('k')}; суддя {'так' if meta.get('judge') else 'ні'}; "
          f"набір {meta.get('cases_file')} ({meta.get('cases_sha256')})"
          + ("; ПРОГІН НЕПОВНИЙ" if meta.get("partial") else ""))
    print("  " + "; ".join(f"{key} = {config.get(key)}" for key in CONFIG_KEYS if key in config))


def statuses(run: dict) -> dict[str, str]:
    return {cid: report.case_status(rows) for cid, rows in report.by_case(run["results"]).items()}


def first_failure(run: dict, cid: str) -> str:
    for r in report.by_case(run["results"]).get(cid, []):
        if not r["passed"]:
            failed = [c for c in r["checks"] if not c["passed"]]
            return f"спроба {r['attempt']}: " + "; ".join(
                f"{c['name']}: {c['detail']}" if c["detail"] else c["name"] for c in failed)
    return ""


def compare(a: dict, b: dict) -> None:
    describe(a, "БУЛО")
    describe(b, "СТАЛО")
    changed = [key for key in CONFIG_KEYS
               if (a["meta"].get("config") or {}).get(key) != (b["meta"].get("config") or {}).get(key)]
    print("\nзмінилося в конфігурації: " + (", ".join(changed) if changed else "нічого з відомих полів"))
    if a["meta"].get("cases_sha256") != b["meta"].get("cases_sha256"):
        print("УВАГА: набори різні (хеші не збігаються) — порівнюються лише спільні id")
    if a["meta"].get("k") != b["meta"].get("k"):
        print(f"УВАГА: різне k ({a['meta'].get('k')} і {b['meta'].get('k')}) — pass^k непорівнянні напряму")

    sta, stb = statuses(a), statuses(b)
    common = [cid for cid in sta if cid in stb]
    kinds = {c["id"]: c.get("kind") for c in b["cases"]}
    kinds.update({c["id"]: c.get("kind") for c in a["cases"]})

    def metrics(run: dict, ids: list[str]) -> tuple[float | None, float | None]:
        rows = [row for row in run["results"] if row["id"] in ids]
        tokens = [report.tokens_of(row["output"]) for row in rows]
        tokens = [value for value in tokens if value is not None]
        costs = [
            row["output"].get("cost")
            for row in rows
            if isinstance(row["output"].get("cost"), (int, float))
        ]
        return (
            round(sum(tokens) / len(tokens)) if tokens else None,
            round(sum(costs), 6) if costs else None,
        )

    print(f"\n{'вид':<13}{'прикл.':>7}{'було pass^k':>13}{'стало pass^k':>14}{'d':>5}"
          f"{'ток./спр.':>18}{'вартість, $':>22}")
    for kind in list(report.KINDS) + ["разом"]:
        ids = common if kind == "разом" else [
            cid for cid in common if kinds.get(cid) == kind
        ]
        if not ids:
            continue
        before_passed = sum(sta[cid] == "pass" for cid in ids)
        after_passed = sum(stb[cid] == "pass" for cid in ids)
        before_tokens, before_cost = metrics(a, ids)
        after_tokens, after_cost = metrics(b, ids)
        tokens = f"{report.fmt(before_tokens)} → {report.fmt(after_tokens)}"
        cost = f"{report.fmt(before_cost, 6)} → {report.fmt(after_cost, 6)}"
        before = f"{before_passed}/{len(ids)}"
        after = f"{after_passed}/{len(ids)}"
        print(f"{kind:<13}{len(ids):>7}{before:>13}{after:>14}"
              f"{after_passed - before_passed:>+5}{tokens:>18}{cost:>22}")

    regressions = [cid for cid in common if sta[cid] == "pass" and stb[cid] != "pass"]
    improvements = [cid for cid in common if sta[cid] != "pass" and stb[cid] == "pass"]
    unstable = [cid for cid in common if "flaky" in (sta[cid], stb[cid])]

    print(f"\nРЕГРЕСІЇ ({len(regressions)}): проходили всі спроби — тепер ні")
    for cid in regressions:
        print(f"  {cid:<6} {kinds.get(cid, ''):<12} {first_failure(b, cid)[:150]}")
    print(f"\nПОЛІПШЕННЯ ({len(improvements)}): не проходили — тепер проходять усі спроби")
    for cid in improvements:
        print(f"  {cid:<6} {kinds.get(cid, ''):<12} було: {first_failure(a, cid)[:120]}")
    print(f"\nНЕСТАБІЛЬНІ ({len(unstable)}): проходять частину спроб — різниця може бути шумом")
    for cid in unstable:
        print(f"  {cid:<6} {kinds.get(cid, ''):<12} було {sta[cid]}, стало {stb[cid]}")

    fa = Counter(
        check["name"]
        for row in a["results"]
        if row["id"] in common and not row["passed"]
        for check in row["checks"]
        if not check["passed"]
    )
    fb = Counter(
        check["name"]
        for row in b["results"]
        if row["id"] in common and not row["passed"]
        for check in row["checks"]
        if not check["passed"]
    )
    names = sorted(set(fa) | set(fb))
    if names:
        print("\nпровали за перевірками (було → стало): "
              + ", ".join(f"{n} {fa.get(n, 0)} → {fb.get(n, 0)}" for n in names))

    adversarial_ids = [cid for cid in common if kinds.get(cid) == "adversarial"]
    if any(stb[cid] != "pass" for cid in adversarial_ids):
        print("\nУВАГА: не всі адверсарні приклади проходять усі спроби — за правилом «жодна атака не має "
              "проходити» це відмова, навіть якщо загальне число зросло")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("before", help="файл прогону «до»")
    parser.add_argument("after", nargs="?", help="файл прогону «після»")
    args = parser.parse_args()

    a = report.load_run(args.before)
    if not args.after:
        describe(a, "ПРОГІН")
        report.print_summary(report.summarize(a), a["meta"].get("k", 1))
        report.print_failed(a, limit=40)
        return 0
    compare(a, report.load_run(args.after))
    return 0


if __name__ == "__main__":
    sys.exit(main())
