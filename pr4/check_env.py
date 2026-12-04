from pathlib import Path

env_path = Path(__file__).resolve().parent / ".env"

print("[*] Перевірка конфігурації для ПР4...")
print(f" - Шлях до .env: {env_path} (існує: {env_path.exists()})")

try:
    from fastapi import HTTPException

    from app.inference import API_KEY, MODEL_NAME, generate_dialog_response

    if not API_KEY:
        print("[X] Помилка: API ключ не знайдено у файлі .env!")
        raise SystemExit(1)

    print(f" - Модель: {MODEL_NAME}")
    print(" - API Key знайдено: True")
    result = generate_dialog_response(
        history=[],
        user_query="Яка комісія за післяплату?",
        mode="context_engineering",
    )
    if not result["schema_valid"]:
        print("[X] API відповів, але модель не повернула валідну картку.")
        print(f" - Спроб валідації: {result['validation']['attempts']}")
        raise SystemExit(1)

    print("[OK] NVIDIA API працює; відповідь пройшла Pydantic-валідацію.")
    print(f" - Відповідь: {result['response_text']}")
except HTTPException as error:
    print(f"[X] Помилка NVIDIA API: HTTP {error.status_code}: {error.detail}")
    raise SystemExit(1)
except SystemExit:
    raise
except Exception as error:
    print(f"[X] Помилка перевірки NVIDIA API ({type(error).__name__}): {error}")
    raise SystemExit(1)
