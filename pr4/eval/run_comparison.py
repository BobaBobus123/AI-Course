import argparse
from datetime import datetime, timezone
import hashlib
import json
import time
from pathlib import Path
from fastapi import HTTPException

ROOT_DIR = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_REQUESTS = EVAL_DIR / "requests.json"
DEFAULT_OUTPUT = EVAL_DIR / "comparison_results.json"
MODES = ["fuzzy_query", "structured_prompt", "context_engineering"]

def _is_provider_failure(error):
    return isinstance(error, HTTPException) and error.status_code in {
        401, 403, 429, 502, 503, 504
    }


def _save_report(report_data, output_path, eval_dir):
    out_file = Path(output_path) if output_path else eval_dir / "comparison_results.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report_data, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_file


def _load_requests(json_path):
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Не вдалося прочитати набір оцінювання: {json_path}") from error
    if not isinstance(data, dict):
        raise ValueError("Набір оцінювання має бути JSON-об'єктом.")
    single_queries = data.get("звернення")
    dialogs = data.get("діалоги")
    if not isinstance(single_queries, list) or not 5 <= len(single_queries) <= 7:
        raise ValueError("Потрібно від 5 до 7 одноразових звернень.")
    if not isinstance(dialogs, list) or len(dialogs) < 2:
        raise ValueError("Потрібно щонайменше два діалоги.")
    for index, item in enumerate(single_queries, start=1):
        if not isinstance(item, dict) or not isinstance(item.get("текст"), str) or not item["текст"].strip():
            raise ValueError(f"Звернення {index} має містити непорожній текст.")
    for index, dialog in enumerate(dialogs, start=1):
        turns = dialog.get("репліки") if isinstance(dialog, dict) else None
        if not isinstance(turns, list) or not turns or not all(
            isinstance(turn, str) and turn.strip() for turn in turns
        ):
            raise ValueError(f"Діалог {index} має містити непорожній список реплік.")
    return data


def _error_fields(error, elapsed_seconds):
    status_code = getattr(error, "status_code", None)
    if status_code is not None:
        message = str(getattr(error, "detail", "Помилка запиту до моделі."))
    else:
        message = "Неочікувана помилка evaluation runner."
    return {
        "status": "error",
        "error": message,
        "http_status": status_code,
        "error_type": type(error).__name__,
        "time_sec": elapsed_seconds,
    }


def run_from_requests_json(
    requests_path=None,
    output_path=None,
    request_fn=None,
    delay_seconds=1.05,
):
    eval_dir = EVAL_DIR
    json_path = Path(requests_path) if requests_path else DEFAULT_REQUESTS
    if delay_seconds < 0:
        raise ValueError("Затримка між запитами не може бути від'ємною.")
    data = _load_requests(json_path)
    single_queries = data["звернення"]
    dialogs = data["діалоги"]

    configured_model = None
    generate = request_fn
    if generate is None:
        import sys

        sys.path.insert(0, str(ROOT_DIR))
        from app.inference import MODEL_NAME, generate_dialog_response

        configured_model = MODEL_NAME
        generate = generate_dialog_response

    total_dialog_turns = sum(len(dialog["репліки"]) for dialog in dialogs)
    expected_call_count = len(MODES) * (len(single_queries) + total_dialog_turns)
    report_data = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": configured_model,
        "requests_file": json_path.name,
        "requests_sha256": hashlib.sha256(json_path.read_bytes()).hexdigest(),
        "modes": MODES,
        "single_query_count": len(single_queries),
        "dialog_count": len(dialogs),
        "expected_call_count": expected_call_count,
        "attempted_call_count": 0,
        "completed_call_count": 0,
        "complete": True,
        "single_queries": {},
        "dialogs": {},
    }
    abort_reason = None

    print("=== Запуск захищеного порівняння режимів ПР4 ===")

    for mode in MODES:
        print(f"\n--- Режим: {mode} ---")
        report_data["single_queries"][mode] = []
        
        for idx, item in enumerate(single_queries, start=1):
            query_text = item.get("текст")
            print(f"  [Звернення {idx}] ({item.get('вид')}): {query_text[:35]}...")
            started = time.monotonic()
            report_data["attempted_call_count"] += 1
            try:
                res = generate(history=[], user_query=query_text, mode=mode)
                report_data["single_queries"][mode].append({
                    "id": f"S{idx}",
                    "type": item.get("вид"),
                    "query": query_text,
                    "status": "ok",
                    "response_text": res.get("response_text", ""),
                    "model": res.get("model"),
                    "schema_valid": res.get("schema_valid", False),
                    "parsed_data": res.get("parsed_data"),
                    "validation": res.get("validation"),
                    "history_messages_kept": res.get("history_messages_kept", 0),
                    "history_messages_dropped": res.get("history_messages_dropped", 0),
                    "token_budget": res.get("token_budget"),
                    "tokens": res.get("tokens", {}),
                    "time_sec": res.get("execution_time_seconds", 0.0),
                })
            except Exception as error:
                elapsed = round(time.monotonic() - started, 4)
                print(f"    [!] Помилка у зверненні {idx}: {type(error).__name__}")
                report_data["single_queries"][mode].append({
                    "id": f"S{idx}",
                    "type": item.get("вид"),
                    "query": query_text,
                    **_error_fields(error, elapsed),
                })
                report_data["complete"] = False
                if _is_provider_failure(error):
                    abort_reason = str(error.detail)
                    break
            else:
                report_data["completed_call_count"] += 1
            if delay_seconds:
                if abort_reason is None:
                    time.sleep(delay_seconds)

        if abort_reason is not None:
            break

        report_data["dialogs"][mode] = []
        for idx, dialog in enumerate(dialogs, start=1):
            turns = dialog.get("репліки", [])
            print(f"  [Діалог {idx}] ({dialog.get('вид')} - {len(turns)} реплік)...")
            history = []
            turns_log = []
            
            for turn_idx, turn_text in enumerate(turns, start=1):
                started = time.monotonic()
                history_length = len(history)
                report_data["attempted_call_count"] += 1
                try:
                    res = generate(history=history, user_query=turn_text, mode=mode)
                    if mode == "context_engineering":
                        history.append({"role": "user", "content": turn_text})
                        history.append({"role": "assistant", "content": res["response_text"]})
                    
                    turns_log.append({
                        "turn": turn_idx,
                        "user": turn_text,
                        "status": "ok",
                        "model": res.get("model"),
                        "response_text": res.get("response_text", ""),
                        "schema_valid": res.get("schema_valid", False),
                        "parsed_data": res.get("parsed_data"),
                        "validation": res.get("validation"),
                        "history_messages_kept": res.get("history_messages_kept", 0),
                        "history_messages_dropped": res.get("history_messages_dropped", 0),
                        "token_budget": res.get("token_budget"),
                        "tokens": res.get("tokens", {}),
                        "time_sec": res.get("execution_time_seconds", 0.0),
                        "history_messages_sent": history_length if mode == "context_engineering" else 0,
                    })
                except Exception as error:
                    elapsed = round(time.monotonic() - started, 4)
                    print(f"    [!] Помилка у репліці {turn_idx}: {type(error).__name__}")
                    turns_log.append({
                        "turn": turn_idx,
                        "user": turn_text,
                        **_error_fields(error, elapsed),
                    })
                    report_data["complete"] = False
                    if _is_provider_failure(error):
                        abort_reason = str(error.detail)
                        break
                else:
                    report_data["completed_call_count"] += 1
                if delay_seconds:
                    if abort_reason is None:
                        time.sleep(delay_seconds)

            report_data["dialogs"][mode].append({
                "id": f"D{idx}",
                "description": dialog.get("вид"),
                "checks": dialog.get("перевіряє"),
                "turns": turns_log,
            })
            if abort_reason is not None:
                break

        if abort_reason is not None:
            break

    if abort_reason is not None:
        report_data["aborted"] = {"reason": abort_reason}
    out_file = _save_report(report_data, output_path, eval_dir)
    if abort_reason is not None:
        print(f"\n[X] Порівняння зупинено: {abort_reason}")
        print(f"[i] Частковий звіт збережено у {out_file}")
    else:
        print(f"\n[OK] Результати порівняння успішно збережено у {out_file}")
    return report_data


def main():
    parser = argparse.ArgumentParser(
        description="Порівняти три режими помічника ПР4 на зверненнях і діалогах."
    )
    parser.add_argument("--requests", type=Path, default=DEFAULT_REQUESTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=1.05,
        help="Пауза між викликами API, щоб зменшити ризик rate limit.",
    )
    args = parser.parse_args()
    if args.delay_seconds < 0:
        parser.error("--delay-seconds must not be negative.")
    try:
        report = run_from_requests_json(
            requests_path=args.requests,
            output_path=args.output,
            delay_seconds=args.delay_seconds,
        )
    except ValueError as error:
        parser.error(str(error))
    if not report["complete"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())