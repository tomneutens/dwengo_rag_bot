"""HTTP API.

    POST /v1/chat            chat turn; Server-Sent Events by default, JSON with stream=false
    POST /v1/feedback        thumbs up/down on an answer
    POST /v1/admin/reindex   rebuild the index from the content repositories (admin key)
    GET  /health, /version

Run: ``uvicorn --factory dwengo_rag.api:app --host 0.0.0.0 --port 8064`` (one worker: the
retrieval models live in-process).
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from . import __version__
from .chat import ChatService
from .config import Settings, get_settings
from .index import DenseEncoder, build_index, load_current_index, publish_index
from .llm import LLMClient, LLMError
from .retrieve import Reranker, Retriever

LOG = logging.getLogger("dwengo_rag")


# ---------------------------------------------------------------- schemas


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=20_000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=40)
    role: Literal["student", "teacher"] = "student"
    language: Literal["nl", "en", "fr", "de"] | None = None
    stream: bool = True

    @field_validator("messages")
    @classmethod
    def last_is_user(cls, value: list[Message]) -> list[Message]:
        if value[-1].role != "user":
            raise ValueError("the last message must come from the user")
        return value


class FeedbackRequest(BaseModel):
    interaction_id: str = Field(min_length=8, max_length=64, pattern=r"^[0-9a-f]+$")
    rating: Literal[-1, 1]
    comment: str = Field(default="", max_length=2000)


# ---------------------------------------------------------------- helpers


class RateLimiter:
    """Sliding one-minute window per client address, kept in memory only."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> bool:
        if self.per_minute <= 0:
            return True
        now = time.monotonic()
        hits = self._hits[key]
        while hits and now - hits[0] > 60.0:
            hits.popleft()
        if len(hits) >= self.per_minute:
            return False
        hits.append(now)
        if len(self._hits) > 10_000:  # forget idle clients
            for stale in [k for k, v in self._hits.items() if not v or now - v[-1] > 60.0]:
                del self._hits[stale]
        return True


class JsonlLog:
    """Append-only log of interactions, for evaluation. Holds no address or user identifier."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._lock = asyncio.Lock()

    async def write(self, name: str, record: dict[str, Any]) -> None:
        line = json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **record}, ensure_ascii=False)
        async with self._lock:
            await asyncio.to_thread(self._append, name, line)

    def _append(self, name: str, line: str) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        with open(self.directory / f"{name}.jsonl", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def sse(event: dict[str, Any]) -> str:
    """One Server-Sent Event. The payload is JSON, so newlines in text survive the framing."""
    return f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"


def client_key(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


# ---------------------------------------------------------------- app


def build_service(settings: Settings) -> ChatService:
    index = load_current_index(settings)
    encoder = DenseEncoder(settings) if (settings.dense_enabled and index.dense is not None) else None
    reranker = Reranker(settings) if settings.rerank_enabled else None
    LOG.info("Index %s: %s", index.manifest.get("version"), index.manifest.get("by_kind"))
    return ChatService(settings, Retriever(index, settings, encoder, reranker), LLMClient(settings))


def create_app(settings: Settings | None = None, service: ChatService | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = service or await asyncio.to_thread(build_service, settings)
        yield
        await app.state.service.llm.aclose()

    app = FastAPI(title="Dwengo RAG", version=__version__, lifespan=lifespan)
    limiter = RateLimiter(settings.rate_limit_per_minute)
    log = JsonlLog(settings.log_dir)
    reindex_lock = asyncio.Lock()

    def get_service(request: Request) -> ChatService:
        return request.app.state.service

    def rate_limited(request: Request) -> None:
        if not limiter.check(client_key(request)):
            raise HTTPException(429, "Too many requests; try again in a minute.")

    def admin(request: Request) -> None:
        if not settings.admin_api_key:
            raise HTTPException(403, "Admin endpoints are disabled: RAG_ADMIN_API_KEY is not set.")
        given = request.headers.get("x-api-key", "")
        if not secrets.compare_digest(given, settings.admin_api_key):
            raise HTTPException(401, "Invalid API key")

    @app.get("/health")
    async def health(svc: ChatService = Depends(get_service)) -> dict[str, Any]:
        manifest = svc.retriever.index.manifest
        return {"status": "ok", "version": __version__, "index": manifest.get("version"), "chunks": manifest.get("chunks")}

    @app.get("/version")
    async def version(svc: ChatService = Depends(get_service)) -> dict[str, Any]:
        return {
            "version": __version__,
            "llm": settings.llm_model,
            "retrieval": {
                "dense": settings.embed_model if svc.retriever.encoder else None,
                "reranker": settings.rerank_model if svc.retriever.reranker else None,
            },
            "index": svc.retriever.index.manifest,
        }

    @app.post("/v1/chat")
    async def chat(body: ChatRequest, svc: ChatService = Depends(get_service), _: None = Depends(rate_limited)):
        if len(body.messages[-1].content) > settings.max_question_chars:
            raise HTTPException(422, f"Question is longer than {settings.max_question_chars} characters.")
        turn = await svc.prepare([m.model_dump() for m in body.messages], body.role, body.language)

        def record(answer: str, cited: list[int], latency_ms: int, error: bool = False) -> dict[str, Any]:
            return {
                "interaction_id": turn.interaction_id,
                "role": turn.role,
                "language": turn.language,
                "question": turn.question,
                "query": turn.query,
                "confident": turn.retrieval.confident,
                "best_score": round(turn.retrieval.best_score, 4),
                "retrieved": [h.doc["id"] for h in turn.retrieval.hits],
                "cited": cited,
                "answer": answer,
                "latency_ms": latency_ms,
                "error": error,
            }

        if not body.stream:
            try:
                result = await svc.answer(turn)
            except LLMError as exc:
                LOG.error("Generation failed: %s", exc)
                await log.write("interactions", record("", [], 0, error=True))
                raise HTTPException(502, "The language model is not available right now.") from exc
            await log.write("interactions", record(result["answer"], result["cited"], result["latency_ms"]))
            result.pop("type")
            return result

        async def events() -> AsyncIterator[str]:
            async for event in svc.stream(turn):
                if event["type"] == "done":
                    await log.write("interactions", record(event["answer"], event["cited"], event["latency_ms"]))
                    event = {k: v for k, v in event.items() if k != "answer"}  # already streamed
                elif event["type"] == "error":
                    await log.write("interactions", record("", [], 0, error=True))
                yield sse(event)

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},  # no nginx buffering
        )

    @app.post("/v1/feedback")
    async def feedback(body: FeedbackRequest, _: None = Depends(rate_limited)) -> dict[str, str]:
        await log.write("feedback", body.model_dump())
        return {"status": "ok"}

    @app.post("/v1/admin/reindex")
    async def reindex(sync: bool = True, svc: ChatService = Depends(get_service), _: None = Depends(admin)) -> dict[str, Any]:
        if reindex_lock.locked():
            raise HTTPException(409, "A reindex is already running.")
        async with reindex_lock:
            build_settings = settings.model_copy(update={"sync_repos": sync})

            def rebuild():
                index = build_index(build_settings, encoder=svc.retriever.encoder)
                publish_index(index, settings.index_dir)
                return index

            index = await asyncio.to_thread(rebuild)
            # Swap in one assignment; requests in flight keep the retriever they started with.
            svc.retriever = Retriever(index, settings, svc.retriever.encoder, svc.retriever.reranker)
        return {"status": "reindexed", **index.manifest}

    return app


def app() -> FastAPI:  # uvicorn --factory dwengo_rag.api:app
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return create_app()
