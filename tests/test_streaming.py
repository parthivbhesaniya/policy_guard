from langgraph.checkpoint.memory import InMemorySaver
from test_orchestration import (
    GRADE_ALL,
    GROUNDED,
    NOT_GROUNDED,
    FakeLLM,
    _build_test_store,
    rewrite_reply,
)

from policyguard.orchestration import nodes
from policyguard.orchestration.graph import build_graph, initial_state
from policyguard.orchestration.streaming import ResultEvent, StageEvent, stage_label, stream_graph

REJECTED_DRAFT = "Interns get 10 days of leave. [source: sample-policy, Annual Leave]"
VERIFIED_ANSWER = "Full-time employees get 21 days. [source: sample-policy, Annual Leave]"


def _events(tmp_path, llm, question="how much leave do interns get"):
    """Runs a real graph (temporary Chroma store, scripted LLM) through stream_graph."""
    app = build_graph(_build_test_store(tmp_path), llm=llm, checkpointer=InMemorySaver())
    return list(stream_graph(app, initial_state(question), {"configurable": {"thread_id": "t"}}))


# --- stage_label ----------------------------------------------------------------------------


def test_stage_label_after_generate_says_checking():
    assert stage_label("generate", {"retry_count": 1}, attempts=1) == "Checking the answer against the policy..."


def test_stage_label_failed_verification_says_revising_with_attempt_number():
    label = stage_label("verify_answer", {"grounded": False, "needs_human_review": False}, attempts=1)
    assert label == f"Answer didn't pass the check, revising (attempt 2 of {nodes.MAX_RETRIES})..."


def test_stage_label_exhausted_verification_says_human_review():
    label = stage_label("verify_answer", {"grounded": False, "needs_human_review": True}, attempts=2)
    assert "human review" in label


def test_stage_label_passed_verification_is_silent():
    assert stage_label("verify_answer", {"grounded": True}, attempts=1) is None


def test_stage_label_after_rewrite_depends_on_intent():
    assert stage_label("rewrite_query", {"intent": "policy_question"}, attempts=0) == "Searching policy documents..."
    assert stage_label("rewrite_query", {"intent": "out_of_scope"}, attempts=0) is None


def test_stage_label_nothing_relevant_is_silent():
    assert stage_label("grade_documents", {"graded_documents": []}, attempts=0) is None


def test_stage_label_requery_says_searching_again():
    label = stage_label("requery", {"search_query": "x", "requery_count": 1}, attempts=0)
    assert label == "No relevant excerpts found, searching again with different wording..."


# --- stream_graph over a real graph ---------------------------------------------------------


def test_rejected_draft_never_appears_in_any_event_before_the_result(tmp_path):
    llm = FakeLLM(
        [
            rewrite_reply("how much leave do interns get"),  # rewrite_query
            GRADE_ALL,  # grade_documents
            REJECTED_DRAFT,  # generate (attempt 1) -- fails verification
            NOT_GROUNDED,  # verify_answer
            VERIFIED_ANSWER,  # generate (attempt 2)
            GROUNDED,  # verify_answer
        ]
    )

    events = _events(tmp_path, llm)

    stages, result = events[:-1], events[-1]
    assert all(isinstance(e, StageEvent) for e in stages)
    assert isinstance(result, ResultEvent)
    # Progress events are labels only -- no draft text leaks through them.
    assert not any("Interns get 10 days" in e.label for e in stages)
    # The retry shows up as a "revising" step...
    assert any("revising (attempt 2" in e.label for e in stages)
    # ...and the only answer handed to the caller is the verified one.
    assert result.result["answer"] == VERIFIED_ANSWER
    assert result.result["grounded"] is True


def test_stage_labels_follow_the_graph_in_order(tmp_path):
    llm = FakeLLM([rewrite_reply("how much leave do I get"), GRADE_ALL, VERIFIED_ANSWER, GROUNDED])

    events = _events(tmp_path, llm)

    assert [e.label for e in events if isinstance(e, StageEvent)] == [
        "Searching policy documents...",
        "Checking which excerpts are relevant...",
        "Writing answer...",
        "Checking the answer against the policy...",
    ]


def test_escalation_yields_interrupt_result(tmp_path):
    llm = FakeLLM([rewrite_reply("rewritten"), GRADE_ALL, "draft 1", NOT_GROUNDED, "draft 2", NOT_GROUNDED])

    events = _events(tmp_path, llm)

    assert any("human review" in e.label for e in events if isinstance(e, StageEvent))
    result = events[-1].result
    assert result["__interrupt__"][0]["value"]["draft_answer"] == "draft 2"


def test_greeting_yields_responding_then_result(tmp_path):
    events = _events(tmp_path, FakeLLM([]), question="hi")

    # No "Searching policy documents..." -- a greeting never searches.
    assert [e.label for e in events if isinstance(e, StageEvent)] == ["Responding..."]
    assert "PolicyGuard" in events[-1].result["answer"]
