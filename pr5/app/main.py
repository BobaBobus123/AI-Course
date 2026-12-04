import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Any, AsyncGenerator, Callable

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from dotenv import load_dotenv

from app.embeddings import EMBEDDING_BACKEND
from app.index import load_index, search_vector
from app.keyword import search_bm25


logger = logging.getLogger(__name__)
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=ENV_PATH)
SEARCH_PARAMETERS = {
    "q",
    "top_k",
    "threshold",
    "category",
    "audience",
    "status",
    "product",
}


def _configured_similarity_threshold(value: str | None = None) -> float:
    raw_value = value if value is not None else os.getenv("SIMILARITY_THRESHOLD", "0.5")
    try:
        threshold = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError("SIMILARITY_THRESHOLD must be a number from -1 to 1") from exc
    if not -1.0 <= threshold <= 1.0:
        raise ValueError("SIMILARITY_THRESHOLD must be between -1 and 1")
    return threshold


def _configured_top_k(value: str | None = None) -> int:
    raw_value = value if value is not None else os.getenv("TOP_K", "5")
    try:
        top_k = int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError("TOP_K must be an integer from 1 to 100") from exc
    if not 1 <= top_k <= 100:
        raise ValueError("TOP_K must be between 1 and 100")
    return top_k


DEFAULT_THRESHOLD = _configured_similarity_threshold()
DEFAULT_TOP_K = _configured_top_k()

templates_dir = Path(__file__).resolve().parent / "templates"
templates = Jinja2Templates(directory=str(templates_dir))


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    try:
        load_index()
    except (FileNotFoundError, ValueError) as exc:
        logger.warning("Індекс поки недоступний: %s", exc)
    yield


app = FastAPI(title="Knowledge Base Search API (PR5)", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
async def index_page(request: Request):
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "default_threshold": DEFAULT_THRESHOLD,
            "default_top_k": DEFAULT_TOP_K,
            "embedding_backend": EMBEDDING_BACKEND,
        },
    )


def _timed_search(
    search_function: Callable[..., list[dict[str, Any]]], *args: Any, **kwargs: Any
) -> tuple[list[dict[str, Any]], float]:
    start = perf_counter()
    results = search_function(*args, **kwargs)
    return results, round((perf_counter() - start) * 1000, 2)


@app.get("/search")
async def search_endpoint(
    request: Request,
    q: str = Query(..., min_length=1, description="Пошуковий запит"),
    top_k: int = Query(
        DEFAULT_TOP_K, ge=1, le=100, description="Кількість результатів"
    ),
    threshold: float = Query(
        DEFAULT_THRESHOLD, ge=-1.0, le=1.0, description="Поріг схожості"
    ),
    category: str | None = None,
    audience: str | None = None,
    status: str | None = None,
    product: str | None = None,
):
    unknown_parameters = set(request.query_params.keys()) - SEARCH_PARAMETERS
    if unknown_parameters:
        unknown = ", ".join(sorted(unknown_parameters))
        raise HTTPException(
            status_code=422,
            detail=(
                f"Невідомий параметр пошуку: {unknown}. "
                "Дозволені фільтри: category, audience, status, product."
            ),
        )

    q = q.strip()
    if not q:
        raise HTTPException(
            status_code=422,
            detail="Пошуковий запит не може бути порожнім.",
        )

    filters = {
        key: value.strip()
        for key, value in {
            "category": category,
            "audience": audience,
            "status": status,
            "product": product,
        }.items()
        if value and value.strip()
    }

    try:
        vector_result, keyword_result = await asyncio.gather(
            asyncio.to_thread(
                _timed_search,
                search_vector,
                q,
                top_k=top_k,
                threshold=threshold,
                filters=filters,
            ),
            asyncio.to_thread(
                _timed_search,
                search_bm25,
                q,
                top_k=top_k,
                filters=filters,
            ),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    vector_results, vector_time = vector_result
    bm25_results, bm25_time = keyword_result
    return {
        "query": q,
        "vector_search": {"time_ms": vector_time, "results": vector_results},
        "keyword_search": {"time_ms": bm25_time, "results": bm25_results},
    }
