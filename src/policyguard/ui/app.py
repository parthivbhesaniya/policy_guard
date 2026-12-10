"""Self-contained Streamlit UI for PolicyGuard.

Runs the LangGraph orchestrator directly in-process (build_graph + .invoke/.stream) instead of
calling a separate FastAPI backend -- this is the single file to deploy on Streamlit Community
Cloud: no second service to host, no POLICYGUARD_API_URL to wire up.

Required secrets (Streamlit Cloud: App settings -> Secrets, or a local .env for `streamlit run`):
    GROQ_API_KEY        -- required
    COHERE_API_KEY      -- optional; reranking is skipped automatically if unset
    HUGGINGFACE_API_KEY -- optional; falls back to Chroma's local default embedder if unset
    LANGSMITH_TRACING, LANGSMITH_API_KEY, LANGSMITH_PROJECT -- optional; turn on LangSmith tracing
                           and the 👍/👎 buttons (see policyguard.observability)
    POLICYGUARD_ENV     -- optional; labels this deployment's traces, e.g. "demo" (default "local")

The vector store and checkpoint state live only in this process's memory/disk and are rebuilt
from data/policies/ on every cold start -- Streamlit Cloud's filesystem is ephemeral, so nothing
here assumes chroma_db/ or prior conversation state survives a restart.
"""

from __future__ import annotations

import os
import re
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()
try:
    for _key, _value in st.secrets.items():
        os.environ.setdefault(_key, str(_value))
except Exception:
    pass

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from policyguard import observability
from policyguard.ingestion.ingest import ingest as ingest_policies
from policyguard.ingestion.vectorstore import PolicyVectorStore
from policyguard.orchestration.graph import build_graph, initial_state
from policyguard.orchestration.streaming import StageEvent, stream_graph
from policyguard.retrieval.reranker import CohereReranker
from policyguard.ui.errors import friendly_error_message

REPO_ROOT = Path(__file__).resolve().parents[3]
PERSIST_DIR = REPO_ROOT / "chroma_db"
POLICIES_DIR = REPO_ROOT / "data" / "policies"

MAX_HISTORY_TURNS = 6
TYPE_OUT_SECONDS = 1.5


@st.cache_resource(show_spinner="Setting up PolicyGuard (this only happens once per restart)...")
def get_graph():
    store = PolicyVectorStore(PERSIST_DIR)

    _ids, documents, _metadatas = store.get_all_children()
    if not documents:
        ingest_policies(POLICIES_DIR, PERSIST_DIR)

    reranker = CohereReranker() if os.environ.get("COHERE_API_KEY") else None
    return build_graph(store, checkpointer=InMemorySaver(), reranker=reranker)


graph = get_graph()

st.set_page_config(page_title="PolicyGuard", page_icon="📄")
st.title("PolicyGuard")
st.caption("Ask a question about company HR/IT policy. Answers are grounded in retrieved policy excerpts with citations.")
if observability.tracing_enabled():
    st.caption("Questions, answers, and 👍/👎 ratings are logged to LangSmith to monitor answer quality.")

if st.sidebar.button("Clear Conversation"):
    st.session_state.history = []
    st.session_state.pending = None
    st.rerun()

if "history" not in st.session_state:
    st.session_state.history = []  # list of {"question": str, "response": dict}
if "pending" not in st.session_state:
    st.session_state.pending = None  # {"thread_id": str, "question": str, "response": dict} awaiting review


def render_response(response: dict) -> None:
    if response.get("status") == "error":
        st.error(response["answer"])
        return

    st.write(response.get("answer") or "*(no answer)*")

    citations = response.get("citations") or []
    if citations:
        st.caption("Sources: " + ", ".join(f"{c['doc_id']} · {c['section']}" for c in citations))

    invalid = response.get("invalid_citations") or []
    if invalid:
        st.warning(
            "Model cited sources not present in the retrieved context: "
            + ", ".join(f"{c['doc_id']} · {c['section']}" for c in invalid)
        )

    if response.get("status") == "cannot_answer":
        st.info("No relevant policy documents were found for this question.")
    if response.get("human_reviewed"):
        st.caption("Reviewed by a human before being returned.")

    feedback_widget(response.get("run_id"))


def feedback_widget(run_id) -> None:
    """Thumbs up/down under an answer, sent to LangSmith as feedback on that answer's trace."""
    if run_id is None or not observability.tracing_enabled():
        return
    key = f"feedback_{run_id}"

    def on_change():
        choice = st.session_state.get(key)
        if choice is not None:
            observability.record_user_feedback(run_id, thumbs_up=choice == 1)

    st.feedback("thumbs", key=key, on_change=on_change)


def _history_payload() -> list[dict]:
    # Failed turns hold an error message, not a policy answer, so the LLM shouldn't see them.
    turns = [t for t in st.session_state.history if t["response"].get("status") != "error"]
    return [{"question": t["question"], "answer": t["response"]["answer"]} for t in turns[-MAX_HISTORY_TURNS:]]


def _extract_interrupt_payload(item):
    if isinstance(item, dict):
        return item.get("value", item)
    return getattr(item, "value", item)


def _result_to_dict(result: dict, thread_id: str) -> dict:
    if result.get("__interrupt__"):
        payload = _extract_interrupt_payload(result["__interrupt__"][0])
        return {
            "thread_id": thread_id,
            "status": "needs_review",
            "answer": payload.get("draft_answer") or payload.get("answer") or "",
            "citations": [],
            "invalid_citations": payload.get("invalid_citations", []),
            "human_reviewed": False,
        }

    return {
        "thread_id": thread_id,
        "status": "answered" if result.get("grounded") else "cannot_answer",
        "answer": result.get("answer"),
        "citations": result.get("citations", []),
        "invalid_citations": result.get("invalid_citations", []),
        "human_reviewed": result.get("human_reviewed", False),
    }


def _type_out(text: str) -> Iterator[str]:
    """Reveals an already-verified answer word by word, purely for feel. Capped at about
    TYPE_OUT_SECONDS in total so a long answer doesn't take noticeably longer to read."""
    words = re.split(r"(\s+)", text)
    delay = min(0.02, TYPE_OUT_SECONDS / max(len(words), 1))
    for word in words:
        yield word
        time.sleep(delay)


def ask(question: str) -> None:
    thread_id = str(uuid.uuid4())
    config = observability.run_config("ui", thread_id)
    init_state = initial_state(question, history=_history_payload())

    status_box = st.status("Analyzing question...", expanded=True)
    message_placeholder = st.empty()

    # Only progress labels are shown while the graph runs. Answer text appears once the graph
    # has finished, so a draft that fails verification (and gets revised) is never displayed.
    result: dict = {}
    try:
        for event in stream_graph(graph, init_state, config):
            if isinstance(event, StageEvent):
                status_box.update(label=event.label, state="running")
            else:
                result = event.result
    except Exception as exc:
        status_box.update(label="Error", state="error")
        # Stored in history (not just st.error'd) so it survives the st.rerun() after ask().
        message = friendly_error_message(exc)
        st.session_state.history.append({"question": question, "response": {"status": "error", "answer": message}})
        return

    observability.record_outcome(config["run_id"], result)
    final_data = _result_to_dict(result, thread_id)
    final_data["run_id"] = config["run_id"]

    if final_data["status"] == "needs_review":
        # Unverified: not typed out as an answer. After the rerun it's shown in the review box,
        # labelled as a draft pending human review.
        status_box.update(label="Needs human review", state="complete", expanded=False)
        st.session_state.pending = {"thread_id": final_data["thread_id"], "question": question, "response": final_data}
        return

    status_box.update(label="Complete", state="complete", expanded=False)
    with message_placeholder.container():
        st.write_stream(_type_out(final_data.get("answer") or "*(no answer)*"))
    # The full response (sources, warnings, feedback buttons) is drawn from history after the
    # st.rerun() that follows ask().
    st.session_state.history.append({"question": question, "response": final_data})


def resolve(action: str, answer: str | None = None) -> None:
    pending = st.session_state.pending
    decision = {"action": action}
    if answer is not None:
        decision["answer"] = answer

    # The resume is its own LangSmith trace (own run id), labelled with the same thread id.
    config = observability.run_config("ui", pending["thread_id"])
    try:
        result = graph.invoke(Command(resume=decision), config=config)
    except Exception as exc:
        # Shown above the review buttons after the st.rerun(); the draft stays pending for a retry.
        st.session_state.resolve_error = friendly_error_message(exc)
        return

    observability.record_outcome(config["run_id"], result)
    final_data = _result_to_dict(result, pending["thread_id"])
    final_data["run_id"] = config["run_id"]
    st.session_state.history.append({"question": pending["question"], "response": final_data})
    st.session_state.pending = None


for turn in st.session_state.history:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        render_response(turn["response"])

if st.session_state.pending:
    pending = st.session_state.pending
    with st.chat_message("user"):
        st.write(pending["question"])
    with st.chat_message("assistant"):
        st.write("Draft answer (unverified, pending human review):")
        st.write(pending["response"]["answer"])
        if pending["response"].get("invalid_citations"):
            st.warning(
                "Cited sources not present in the retrieved context: "
                + ", ".join(f"{c['doc_id']} · {c['section']}" for c in pending["response"]["invalid_citations"])
            )
        if st.session_state.get("resolve_error"):
            st.error(st.session_state.pop("resolve_error"))

        col1, col2, col3 = st.columns(3)
        if col1.button("Approve"):
            resolve("approve")
            st.rerun()
        if col3.button("Reject"):
            resolve("reject")
            st.rerun()

        edited = st.text_area("Edit answer instead", key="edit_answer")
        if col2.button("Submit edit"):
            if edited.strip():
                resolve("edit", answer=edited.strip())
                st.rerun()
            else:
                st.error("Enter a replacement answer before submitting.")
else:
    question = st.chat_input("Ask a policy question...")
    if question:
        ask(question)
        st.rerun()
