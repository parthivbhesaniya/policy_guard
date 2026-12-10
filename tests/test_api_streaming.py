import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import policyguard.api.app as api_app
from policyguard.api.app import app

DRAFT = "Interns get 10 days of leave."
VERIFIED = "Full-time employees get 21 days. [source: sample-policy, Annual Leave]"


class FakeReranker:
    def rerank(self, query, matches, top_k):
        return matches[:top_k]


def _fake_stream_with_one_retry(state, config=None, stream_mode=None):
    """Node updates as graph.stream(stream_mode="updates") yields them: the first draft fails
    verification and is revised."""
    yield {"rewrite_query": {"rewritten_query": "intern leave"}}
    yield {"retrieve": {"documents": [{}]}}
    yield {"grade_documents": {"graded_documents": [{}]}}
    yield {"generate": {"answer": DRAFT, "retry_count": 1}}
    yield {"verify_answer": {"grounded": False, "needs_human_review": False}}
    yield {"generate": {"answer": VERIFIED, "retry_count": 2}}
    yield {"verify_answer": {"grounded": True, "needs_human_review": False}}


@pytest.fixture
def client(monkeypatch):
    # The app's startup builds a real CohereReranker and ChatGroq, which need API keys. Neither is
    # called here (graph.stream is faked), so a fake reranker and a dummy Groq key suffice.
    monkeypatch.setattr(api_app, "CohereReranker", FakeReranker)
    monkeypatch.setenv("GROQ_API_KEY", "test-dummy-key")
    with TestClient(app) as client:
        yield client


def _events(client) -> list[dict]:
    response = client.post("/ask/stream", json={"question": "how much leave do interns get"})
    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    lines = response.text.strip().split("\n\n")
    return [json.loads(line.removeprefix("data: ")) for line in lines if line.startswith("data: ")]


def test_ask_stream_sends_only_the_verified_answer(client, monkeypatch):
    monkeypatch.setattr(app.state.graph, "stream", _fake_stream_with_one_retry)
    final_values = {"grounded": True, "answer": VERIFIED, "citations": [], "invalid_citations": []}
    monkeypatch.setattr(app.state.graph, "get_state", lambda cfg: SimpleNamespace(next=(), values=final_values))

    events = _events(client)

    # The rejected draft is never sent, in any event.
    assert DRAFT not in json.dumps(events)
    # The retry is reported as a status...
    statuses = [e["content"] for e in events if e["type"] == "status"]
    assert any("revising (attempt 2" in s for s in statuses)
    # ...and the verified answer arrives as a single token event, right before `final`.
    assert [e["type"] for e in events[-2:]] == ["token", "final"]
    assert events[-2]["content"] == VERIFIED
    assert [e for e in events if e["type"] == "token"] == [events[-2]]
    assert events[-1]["data"]["status"] == "answered"


def test_ask_stream_needs_review_sends_no_token(client, monkeypatch):
    monkeypatch.setattr(app.state.graph, "stream", _fake_stream_with_one_retry)
    payload = {"draft_answer": DRAFT, "invalid_citations": []}
    paused = SimpleNamespace(next=("escalate_to_human",), tasks=[SimpleNamespace(interrupts=[SimpleNamespace(value=payload)])])
    monkeypatch.setattr(app.state.graph, "get_state", lambda cfg: paused)

    events = _events(client)

    # An unverified draft only travels inside `final`, marked needs_review -- never as a token.
    assert "token" not in [e["type"] for e in events]
    assert events[-1]["type"] == "final"
    assert events[-1]["data"]["status"] == "needs_review"
    assert events[-1]["data"]["answer"] == DRAFT


def test_ask_stream_reports_graph_errors(client, monkeypatch):
    def failing_stream(state, config=None, stream_mode=None):
        yield {"rewrite_query": {"rewritten_query": "q"}}
        raise RuntimeError("groq is down")

    monkeypatch.setattr(app.state.graph, "stream", failing_stream)

    events = _events(client)

    assert events[-1] == {"type": "error", "content": "groq is down"}
    assert "final" not in [e["type"] for e in events]
