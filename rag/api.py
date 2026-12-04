"""FastAPI service: POST /query and GET /documents.

Status codes:
  200  answered, or refused (``refused: true``): a refusal is a valid outcome, not an error
  400  body is not valid JSON
  415  Content-Type is not application/json
  422  question missing, not a string, empty/too short, or longer than the configured limit
  503  index not built, or the LLM server/model is unavailable
  504  the request exceeded api.request_timeout_s (the body still says what happened)
  500  unexpected failure, returned as JSON without a stack trace
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError, field_validator

from .config import load_config
from .llm import LLMUnavailable
from .service import Services, load_services

log = logging.getLogger("rag.api")
CONFIG = load_config()


class QueryRequest(BaseModel):
    question: str

    @field_validator("question")
    @classmethod
    def _check_question(cls, v: str) -> str:
        v = v.strip()
        if len(v) < CONFIG.api.min_question_chars:
            raise ValueError(f"question must be at least {CONFIG.api.min_question_chars} characters")
        if len(v) > CONFIG.api.max_question_chars:
            raise ValueError(f"question must be at most {CONFIG.api.max_question_chars} characters")
        return v


class AppState:
    services: Services | None = None
    not_ready_reason: str = "starting"
    llm_ready: bool = False
    llm_reason: str = ""
    semaphore: asyncio.Semaphore | None = None


def _warmup(services: Services) -> None:
    try:
        services.llm.complete("Reply with OK.", "OK?", max_tokens=2)
    except Exception as exc:  # noqa: BLE001 - warm-up is best effort
        log.warning("LLM warm-up failed: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    st = AppState()
    st.semaphore = asyncio.Semaphore(CONFIG.api.max_concurrent)
    try:
        st.services = load_services(cfg=CONFIG)  # graph compiled once, here
        st.not_ready_reason = ""
    except FileNotFoundError as exc:
        st.not_ready_reason = str(exc)
    except Exception as exc:  # noqa: BLE001
        st.not_ready_reason = f"startup failed: {type(exc).__name__}: {exc}"
        log.exception("startup failed")
    if st.services is not None:
        try:
            st.services.llm.ping()
            st.llm_ready = True
            if CONFIG.api.warmup:
                threading.Thread(target=_warmup, args=(st.services,), daemon=True).start()
        except LLMUnavailable as exc:
            st.llm_reason = str(exc)
    app.state.rag = st
    yield


app = FastAPI(title="Python docs RAG assistant", version="1.0.0", lifespan=lifespan)


def _error(status: int, detail: str, request_id: str | None = None, **extra) -> JSONResponse:
    body = {"detail": detail, **extra}
    if request_id:
        body["request_id"] = request_id
    return JSONResponse(status_code=status, content=body)


@app.exception_handler(Exception)
async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
    log.exception("unhandled error")
    return _error(500, "Internal error. See server logs.")


@app.post("/query")
async def query(request: Request) -> JSONResponse:
    request_id = str(uuid.uuid4())
    st: AppState = request.app.state.rag

    ctype = request.headers.get("content-type", "")
    if not ctype.lower().startswith("application/json"):
        return _error(415, "Content-Type must be application/json", request_id)
    try:
        payload = json.loads(await request.body())
    except (json.JSONDecodeError, UnicodeDecodeError):
        return _error(400, "Request body is not valid JSON", request_id)
    if not isinstance(payload, dict):
        return _error(422, "Request body must be a JSON object with a 'question' field", request_id)
    try:
        req = QueryRequest.model_validate(payload)
    except ValidationError as exc:
        errors = [{"field": ".".join(map(str, e["loc"])), "message": e["msg"]} for e in exc.errors()]
        return _error(422, "Invalid request", request_id, errors=errors)

    if st.services is None:
        return _error(503, f"Service not ready: {st.not_ready_reason}", request_id)
    if not st.llm_ready:
        try:  # the model server may have come up after startup
            st.services.llm.ping()
            st.llm_ready = True
        except LLMUnavailable as exc:
            return _error(503, f"Language model unavailable: {exc}", request_id)

    timeout = CONFIG.api.request_timeout_s
    try:
        async with st.semaphore:
            result = await asyncio.wait_for(asyncio.to_thread(st.services.ask, req.question), timeout)
    except asyncio.TimeoutError:
        return _error(504, f"Request exceeded {timeout:.0f}s and was abandoned", request_id,
                      termination="timeout", refused=True)
    except LLMUnavailable as exc:
        st.llm_ready = False
        return _error(503, f"Language model unavailable: {exc}", request_id)

    result.pop("trace", None)
    return JSONResponse(status_code=200, content={**result, "request_id": request_id})


@app.get("/documents")
async def documents(request: Request) -> JSONResponse:
    st: AppState = request.app.state.rag
    if st.services is None:
        return _error(503, f"Service not ready: {st.not_ready_reason}")
    store = st.services.store
    return JSONResponse(content={
        "documents": [{"name": d["doc"], "chunk_count": d["chunk_count"],
                       "ingested_at": store.manifest["ingested_at"], "version": d["version"],
                       "source_url": d["url"]} for d in store.documents()],
        "embedding_model": store.manifest.get("embedding_model"),
    })
