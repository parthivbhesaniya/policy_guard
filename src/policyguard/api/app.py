"""FastAPI wrapper around the LangGraph orchestrator.

Endpoints:
    POST /ask      -- ask a question; may come back as answered, cannot_answer, or
                       needs_review (paused for human-in-the-loop, see /resolve).
    POST /resolve  -- resume a thread paused by /ask with a human decision.
    GET  /health   -- liveness check.

Setup (Chroma connection, BM25 index, LLM, checkpointer, graph compilation) happens once at
startup via the lifespan handler and is reused across requests, mirroring the CLI's
interactive mode (policyguard.orchestration.ask). The SQLite checkpointer is what lets a
thread paused for review in one request be resumed by a later, unrelated request.

Endpoints call the compiled graph's blocking `.invoke()` directly rather than `await`ing it;
FastAPI runs sync `def` path functions in a worker thread pool, so this doesn't block the
event loop.
"""

from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from policyguard import observability
from policyguard.api.schemas import (
    AskRequest,
    AskResponse,
    CitationOut,
    HealthResponse,
    ResolveRequest,
)
from policyguard.ingestion.vectorstore import PolicyVectorStore
from policyguard.orchestration.graph import build_graph, initial_state
from policyguard.orchestration.streaming import StageEvent, stream_graph
from policyguard.retrieval.reranker import CohereReranker

PERSIST_DIR = Path("./chroma_db")
CHECKPOINT_DB = Path("./checkpoints.sqlite")


def _extract_interrupt_payload(item: Any) -> dict:
    if isinstance(item, dict):
        return item.get("value", item)
    return getattr(item, "value", item)


def _to_response(result: dict, thread_id: str) -> AskResponse:
    if "__interrupt__" in result and result["__interrupt__"]:
        raw_item = result["__interrupt__"][0]
        payload = _extract_interrupt_payload(raw_item)
        return AskResponse(
            thread_id=thread_id,
            status="needs_review",
            answer=payload.get("draft_answer") or payload.get("answer") or "",
            invalid_citations=[CitationOut(**c) for c in payload.get("invalid_citations", [])],
        )

    status = "answered" if result.get("grounded") else "cannot_answer"
    return AskResponse(
        thread_id=thread_id,
        status=status,
        answer=result.get("answer"),
        citations=[CitationOut(**c) for c in result.get("citations", [])],
        invalid_citations=[CitationOut(**c) for c in result.get("invalid_citations", [])],
        human_reviewed=result.get("human_reviewed", False),
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv()

    store = PolicyVectorStore(PERSIST_DIR)
    reranker = CohereReranker()

    with SqliteSaver.from_conn_string(str(CHECKPOINT_DB)) as checkpointer:
        app.state.graph = build_graph(store, checkpointer=checkpointer, reranker=reranker)
        yield


app = FastAPI(title="PolicyGuard API", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse()


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    thread_id = request.thread_id or str(uuid.uuid4())
    config = observability.run_config("api", thread_id)
    history = [turn.model_dump() for turn in request.history]
    result = app.state.graph.invoke(initial_state(request.question, history=history), config=config)
    observability.record_outcome(config["run_id"], result)
    return _to_response(result, thread_id)


@app.post("/ask/stream")
def ask_stream(request: AskRequest) -> StreamingResponse:
    thread_id = request.thread_id or str(uuid.uuid4())
    history = [turn.model_dump() for turn in request.history]
    init_state = initial_state(request.question, history=history)

    def event_generator():
        def sse(event: dict) -> str:
            return f"data: {json.dumps(event)}\n\n"

        config = observability.run_config("api", thread_id)
        yield sse({"type": "status", "content": "Analyzing question..."})

        # No answer text is sent while the graph runs -- drafts can still fail verification
        # and be revised. Progress goes out as `status` events; the answer only after the end.
        result: dict = {}
        try:
            for event in stream_graph(app.state.graph, init_state, config):
                if isinstance(event, StageEvent):
                    yield sse({"type": "status", "content": event.label})
                else:
                    result = event.result
        except Exception as exc:
            yield sse({"type": "error", "content": str(exc)})
            return

        observability.record_outcome(config["run_id"], result)
        response_obj = _to_response(result, thread_id)
        # The finished answer goes out as one `token` event, so clients that build the answer
        # from tokens keep working. A needs_review draft is unverified, so it's only in `final`.
        if response_obj.status != "needs_review" and response_obj.answer:
            yield sse({"type": "token", "content": response_obj.answer})
        yield sse({"type": "final", "data": response_obj.model_dump()})

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/resolve", response_model=AskResponse)
def resolve(request: ResolveRequest) -> AskResponse:
    if request.action == "edit" and not request.answer:
        raise HTTPException(status_code=400, detail="action 'edit' requires 'answer'")

    config = {"configurable": {"thread_id": request.thread_id}}
    state = app.state.graph.get_state(config)
    if not state.next:
        raise HTTPException(status_code=404, detail=f"No pending review found for thread {request.thread_id!r}")

    decision = {"action": request.action}
    if request.action == "edit":
        decision["answer"] = request.answer

    resume_config = observability.run_config("api", request.thread_id)
    result = app.state.graph.invoke(Command(resume=decision), config=resume_config)
    observability.record_outcome(resume_config["run_id"], result)
    return _to_response(result, request.thread_id)
