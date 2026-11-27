import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Any, AsyncGenerator, Callable

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.embeddings import EMBEDDING_BACKEND
from app.index import load_index, search_vector
from app.keyword import search_bm25


logger = logging.getLogger(__name__)
SEARCH_PARAMETERS = {
    "q",
    "top_k",
    "threshold",
    "category",
    "audience",
    "status",
    "product",
}
DEFAULT_THRESHOLD = 0.0 if EMBEDDING_BACKEND == "mock" else 0.5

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
    top_k: int = Query(5, ge=1, le=100, description="Кількість результатів"),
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
