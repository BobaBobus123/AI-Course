import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from sentence_transformers import SentenceTransformer

env_path = Path(__file__).resolve().parent / '.env'
load_dotenv(dotenv_path=env_path)

API_KEY = (
    os.getenv("LLM_API_KEY")
    or os.getenv("NVIDIA_API_KEY")
    or os.getenv("OPENAI_API_KEY")
)
BASE_URL = os.getenv("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")
MODEL_NAME = os.getenv(
    "LLM_MODEL_NAME", "nvidia/nemotron-3.5-lightning-30b-a3b"
)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL_NAME", "intfloat/multilingual-e5-small")

print(f"[*] Перевірка конфігурації для ПР6...")
print(f" - Шлях до .env: {env_path} (існує: {env_path.exists()})")
print(f" - LLM Модель: {MODEL_NAME}")
print(f" - Модель ембедінгів: {EMBEDDING_MODEL}")
print(f" - API Key знайдено: {bool(API_KEY)}")

if not API_KEY:
    print("[X] Помилка: API ключ не знайдено у файлі .env!")
    exit(1)

try:
    print("[*] Завантаження моделі ембедінгів для перевірки...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    test_vec = model.encode(["Тестовий запит для RAG"])
    print(f"[OK] Ембедінг успішно створено. Розмірність: {len(test_vec[0])}")
except Exception as e:
    print(f"[X] Помилка моделі ембедінгів: {e}")
    exit(1)

try:
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=20.0)
    completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": "Привіт! Відпиши одним словом: 'Працює'"}],
        max_tokens=10,
        timeout=20.0,
        **(
            {
                "extra_body": {
                    "chat_template_kwargs": {"enable_thinking": False},
                }
            }
            if BASE_URL.rstrip("/") == "https://integrate.api.nvidia.com/v1"
            and MODEL_NAME.startswith("nvidia/nemotron-3.5-")
            else {}
        ),
    )
    answer = completion.choices[0].message.content.strip()
    print(f"[OK] З'єднання з LLM API успішне! Відповідь моделі: {answer}")
except OpenAIError as e:
    status_code = getattr(e, "status_code", None)
    print(f"[X] Помилка підключення до LLM API: {type(e).__name__} (HTTP {status_code})")
    raise SystemExit(1) from e