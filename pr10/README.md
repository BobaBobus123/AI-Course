# ПР10. Надійний AI-сервіс і AI UX

FastAPI-застосунок для створення чернеток відповідей клієнтам. ПР10 демонструє абстракцію AI-провайдера, контрольовані повтори та таймаути, обмеження частоти й паралельності, фонову генерацію з SSE, скасування та fallback.

## Запуск демонстрації без API-ключа

Потрібен Python 3.10 або новіший. У Windows PowerShell:

```powershell
cd pr10
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python -m uvicorn app.main:app --reload
```

Відкрийте <http://127.0.0.1:8000>. За замовчуванням `.env.example` обирає `LLM_PROVIDER=mock`: застосунок запускається без мережевого доступу до AI-провайдера й без ключа, а текст береться з демонстраційних прикладів у `pr10/samples/requests.json`.

Для macOS/Linux використайте `python3`, активуйте середовище командою `source .venv/bin/activate`, скопіюйте файл командою `cp .env.example .env`, після чого запустіть ту саму команду Uvicorn.

## Справжній OpenAI-сумісний API (NVIDIA NIM / інший сумісний провайдер)

Для генерації відповідей справжньою моделлю (у роботі перевірено на NVIDIA NIM, `nvidia/nemotron-3.5-super-vl-120b-a12b`):

1. Отримайте API-ключ у свого провайдера (наприклад, NVIDIA API Catalog — `build.nvidia.com`) або перенесіть ключ із ПР7–ПР9.
2. У локальному `pr10/.env` встановіть `LLM_PROVIDER=openai`, `LLM_BASE_URL=https://integrate.api.nvidia.com/v1`, `LLM_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b` і запишіть ключ у `LLM_API_KEY`.
3. Для резервного режиму залиште `LLM_FALLBACK=mock` (або вкажіть резервну модель / `none`).
4. Перевірте середовище командою `python check_env.py` і перезапустіть сервер.

API-ключ не потрібен для запуску `mock`-режиму. Не додавайте `.env` до Git і не публікуйте ключ. При тимчасових `429`/`5xx` шлюз обмежено повторює запит із наростаючою паузою та випадковим розкидом (шануючи `Retry-After` у межах бюджету), а далі переходить на `fallback`, якщо його ввімкнено. Чернетка з `mock` або `fallback` явно позначається бейджем на сторінці.

## Що перевірити та результати перевірок

- **Автоматичні тести без API:** `python -m unittest discover -s tests -v` — **`20/20 OK`**.
- **Сценарії стійкості (1–17):** `python eval/run_scenarios.py` — **`17/17 PASS`** (звіт у `eval/runs/scenarios-20261206.json`), включно із 6 live-замірами streaming на NVIDIA NIM (`d01`–`d06`: TTFT `0.54–1.46 с`, разом `1.27–2.11 с` без ретраїв; `0` хибних попереджень).
- **Інтерфейс у браузері (сценарії 1, 11, 13, 14, 18):** перевірено SSE streaming, скасування під час генерації зі збереженням часткового тексту, F5-перезавантаження й відтворення історії, «надіслати 5 поспіль» (`429` + `Retry-After` + черга `MAX_CONCURRENT`) і `confirm()`-захист від втрати ручних правок.
- Детальні таблиці й відповіді на питання — в [`eval/findings.md`](eval/findings.md).

Інші API: `/api/health`, `/api/requests`, `/api/drafts`, `/api/drafts/{id}`, `/api/drafts/{id}/events`, `/api/drafts/{id}/cancel`.

## Структура проєкту

- `pr10/app/providers/` — контракт (`base.py`), OpenAI-сумісний (`openai_compat.py`, єдиний модуль з імпортом SDK `openai`) і підставний (`mock.py`) провайдери.
- `pr10/app/gateway.py` — потоковий шлюз на `queue.Queue` із трьома незалежними таймаутами (`LLM_TIMEOUT=15`, `LLM_IDLE_TIMEOUT=6`, `LLM_TOTAL_TIMEOUT=40`), повторами з мультиплікативним jitter, перевіркою `Retry-After` проти бюджету, семафором `LLM_MAX_CONCURRENT` із видимим статусом черги й `fallback`.
- `pr10/app/jobs.py` — `DraftRegistry` з обмеженням памʼяті (`DRAFTS_MAX_HISTORY`), пул потоків `ThreadPoolExecutor`, незмінні термінальні стани й SSE-підписка.
- `pr10/app/limits.py` — `TokenBucketLimiter` на клієнта з чесним `Retry-After` і прибиранням неактивних записів.
- `pr10/app/main.py` — FastAPI-ендпоінти, `X-Request-ID`, єдиний формат помилок і SSE-потік.
- `pr10/app/drafting.py` — промпт за фактами та перевірка числових тверджень/дат у чернетці.
- `pr10/samples/` — 8 прикладів звернень і еталонних відповідей для `mock`.
- `pr10/eval/` — опис сценаріїв (`README.md`), відтворюваний скрипт (`run_scenarios.py`), збережені результати (`runs/`) і висновки (`findings.md`).

Стан задач і ліміти зберігаються в пам'яті процесу; це навчальна демонстрація, не production-сховище.
