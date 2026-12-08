"""Verify PR3 environment configuration without printing secrets."""

import os
from pathlib import Path
from dotenv import load_dotenv


def main() -> int:
    root = Path(__file__).resolve().parent
    env_path = root / ".env"
    load_dotenv(dotenv_path=env_path)

    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv(
        "LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    model_name = os.getenv("LLM_MODEL_NAME", "gemini-2.5-flash")
    context_path = root / "context.md"

    checks = [
        (".env file present or env vars set", bool(api_key)),
        ("context.md present and non-empty", context_path.is_file() and bool(context_path.read_text(encoding="utf-8").strip())),
        ("LLM_BASE_URL configured", bool(base_url.strip())),
        ("LLM_MODEL_NAME configured", bool(model_name.strip())),
    ]

    ok = True
    for label, passed in checks:
        print(f"[{'OK' if passed else 'FAIL'}] {label}")
        if not passed:
            ok = False

    print(f"Configured base URL: {base_url}")
    print(f"Configured model: {model_name}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
