"""The web service: ask about a product, search for one, health and metrics."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import OrderedDict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from .answer import Answer, Assistant
from .catalog import Catalog
from .evidence import EvidencePicker
from .llm import LanguageModel
from .search import Embedder, ProductSearch, Reranker

log = logging.getLogger("support_rag")

REPLIES = Counter("support_replies_total", "Replies by status", ["status"])
FAILED_CHECKS = Counter("support_failed_checks_total", "Sentences replaced, by check", ["check"])
SECONDS = Histogram(
    "support_seconds",
    "Time per request",
    ["route"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30),
)


@dataclass(frozen=True)
class Config:
    data: Path = Path(os.environ.get("DATA_DIR", "data"))
    reranker: str = os.environ.get("RERANKER_DIR", "models/reranker")  # empty turns it off
    model_url: str = os.environ.get("MODEL_URL", "http://localhost:11434/v1")
    model_name: str = os.environ.get("MODEL_NAME", "gemma4:e2b")
    model_timeout: float = float(os.environ.get("MODEL_TIMEOUT", "20"))
    max_waiting: int = int(os.environ.get("MAX_WAITING", "8"))
    cache_size: int = int(os.environ.get("CACHE_SIZE", "2000"))


class Question(BaseModel):
    product_id: int = Field(ge=0, le=2**31)
    question: str = Field(min_length=2, max_length=300)


class Reply(BaseModel):
    status: str
    text: str
    source: str | None
    needs_person: bool


class Hit(BaseModel):
    product_id: int
    name: str
    score: float


class Service:
    """Everything a request needs, loaded once at startup."""

    def __init__(
        self,
        catalog: Catalog,
        assistant: Assistant,
        search: ProductSearch,
        model: LanguageModel,
        config: Config,
    ) -> None:
        self.catalog = catalog
        self.assistant = assistant
        self.search = search
        self.model = model
        self.config = config
        self.waiting = threading.BoundedSemaphore(config.max_waiting)
        self.cache: OrderedDict[tuple[int, str], Answer] = OrderedDict()
        self.cache_lock = threading.Lock()

    @classmethod
    def load(cls, config: Config) -> Service:
        embedder = Embedder(config.data / "models" / "embedder")
        catalog = Catalog(config.data / "catalog.db")
        picker = EvidencePicker.load(embedder, config.data / "spec_names.npz")
        model = LanguageModel(config.model_url, config.model_name, config.model_timeout)
        search = ProductSearch.load(
            embedder,
            Reranker(Path(config.reranker)) if config.reranker else None,
            config.data / "catalog.db",
            config.data / "index",
        )
        return cls(catalog, Assistant(catalog, picker, model), search, model, config)

    def ask(self, product_id: int, question: str) -> Answer:
        product = self.catalog.product(product_id)
        if product is None:
            raise HTTPException(404, "No such product")
        key = (product_id, " ".join(question.lower().split()))
        with self.cache_lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
        # Better to turn a customer away quickly than to let everyone time out.
        if not self.waiting.acquire(blocking=False):
            raise HTTPException(503, "Busy, try again shortly", {"Retry-After": "5"})
        try:
            answer = self.assistant.answer(product, question)
        finally:
            self.waiting.release()
        if answer.status != "unavailable":
            with self.cache_lock:
                self.cache[key] = answer
                while len(self.cache) > self.config.cache_size:
                    self.cache.popitem(last=False)
        return answer


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not hasattr(app.state, "service"):  # tests put their own in place
        app.state.service = Service.load(Config())
    yield


app = FastAPI(title="Product support assistant", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def page() -> FileResponse:
    return FileResponse(Path(__file__).with_name("page.html"))


@app.post("/ask")
def ask(body: Question, request: Request) -> Reply:
    start = time.perf_counter()
    answer = request.app.state.service.ask(body.product_id, body.question)
    seconds = time.perf_counter() - start
    REPLIES.labels(answer.status).inc()
    SECONDS.labels("ask").observe(seconds)
    for check in answer.failed_checks:
        FAILED_CHECKS.labels(check).inc()
    # The question itself stays out of the log: customers write personal things in it.
    log.info(
        json.dumps(
            {
                "event": "ask",
                "product_id": body.product_id,
                "status": answer.status,
                "failed_checks": answer.failed_checks,
                "seconds": round(seconds, 3),
            }
        )
    )
    return Reply(
        status=answer.status,
        text=answer.text,
        source=answer.source.text if answer.source else None,
        needs_person=answer.needs_person,
    )


@app.get("/search")
def search(
    request: Request,
    q: str = Query(min_length=2, max_length=200),
    limit: int = Query(default=10, ge=1, le=50),
) -> list[Hit]:
    service = request.app.state.service
    with SECONDS.labels("search").time():
        hits = service.search.search(q, limit)
    return [
        Hit(product_id=pid, name=service.catalog.product(pid).name, score=round(score, 4))
        for pid, score in hits
    ]


@app.get("/health/live")
def live() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/ready")
def ready(request: Request, response: Response) -> dict[str, bool]:
    model = request.app.state.service.model.ready()
    if not model:
        response.status_code = 503
    return {"language_model": model}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
