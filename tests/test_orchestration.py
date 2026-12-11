import json
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from policyguard.ingestion.chunker import chunk_document
from policyguard.ingestion.loader import PolicyDocument
from policyguard.ingestion.vectorstore import PolicyVectorStore
from policyguard.orchestration import nodes
from policyguard.orchestration.graph import build_graph, initial_state

SAMPLE_BODY = """# Sample Policy

## Annual Leave

Full-time employees accrue 21 days of annual leave per year.

### Carryover Rules

Employees may carry over up to 5 unused days into the next year.
"""


def _sample_doc() -> PolicyDocument:
    return PolicyDocument(
        doc_id="sample-policy",
        department="HR",
        effective_date="2026-01-01",
        version="1.0",
        body=SAMPLE_BODY,
        source_path=Path("sample.md"),
    )


# Scripted rewrite/grader/verifier replies, in the JSON format those nodes expect.
def rewrite_reply(query: str, intent: str = "policy_question") -> str:
    return json.dumps({"intent": intent, "rewritten_query": query})


GRADE_ALL = '{"relevant": [0, 1]}'
GRADE_NONE = '{"relevant": []}'
GROUNDED = '{"grounded": true, "unsupported_claims": []}'
NOT_GROUNDED = '{"grounded": false, "unsupported_claims": ["Interns get 10 days of leave"]}'


class FakeLLM:
    """Returns canned responses in order. Records the messages it was called with, so tests can
    assert on prompt content (e.g. that conversation history reached the prompt) without caring
    about it for tests that don't."""

    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.call_count = 0
        self.received_messages: list = []

    def invoke(self, messages):
        self.received_messages.append(messages)
        response = self._responses[self.call_count]
        self.call_count += 1

        class _Response:
            def __init__(self, content: str):
                self.content = content

        return _Response(response)


# --- conversation history -----------------------------------------------------------------


def test_format_history_empty_returns_empty_string():
    assert nodes._format_history([]) == ""


def test_format_history_formats_qa_pairs_oldest_first():
    history = [
        {"question": "what is the leave policy", "answer": "Employees get 18 earned leaves."},
        {"question": "how many public holidays", "answer": "There are 10 public holidays."},
    ]
    formatted = nodes._format_history(history)

    assert formatted.startswith("Conversation so far:")
    assert formatted.index("what is the leave policy") < formatted.index("how many public holidays")
    assert "Employees get 18 earned leaves." in formatted


def test_initial_state_defaults_history_to_empty_list():
    assert initial_state("a question")["history"] == []


def test_initial_state_accepts_history():
    history = [{"question": "q1", "answer": "a1"}]
    assert initial_state("a question", history=history)["history"] == history


def test_rewrite_query_without_history_omits_conversation_block():
    llm = FakeLLM([rewrite_reply("rewritten")])
    state = initial_state("what is the leave policy")

    nodes.rewrite_query(state, llm=llm)

    user_message = llm.received_messages[0][1]
    assert "Conversation so far" not in user_message.content
    assert "Latest question: what is the leave policy" in user_message.content


def test_rewrite_query_includes_history_in_prompt():
    llm = FakeLLM([rewrite_reply("rewritten")])
    history = [{"question": "what is the leave policy", "answer": "Employees get 18 earned leaves."}]
    state = initial_state("does this apply to interns", history=history)

    nodes.rewrite_query(state, llm=llm)

    user_message = llm.received_messages[0][1]
    assert "Conversation so far" in user_message.content
    assert "what is the leave policy" in user_message.content
    assert "Latest question: does this apply to interns" in user_message.content


# --- pure parsing/routing helpers ---------------------------------------------------------


def test_parse_relevant_indices_valid_json():
    assert nodes.parse_relevant_indices('{"relevant": [0, 2]}', n=3) == [0, 2]


def test_parse_relevant_indices_empty_list():
    assert nodes.parse_relevant_indices('{"relevant": []}', n=3) == []


def test_parse_relevant_indices_tolerates_code_fence():
    assert nodes.parse_relevant_indices('```json\n{"relevant": [1]}\n```', n=3) == [1]


def test_parse_relevant_indices_accepts_bare_array():
    assert nodes.parse_relevant_indices("[0, 2]", n=3) == [0, 2]


def test_parse_relevant_indices_fails_open_on_garbage():
    assert nodes.parse_relevant_indices("sure, all of them are relevant!", n=3) == [0, 1, 2]


def test_parse_relevant_indices_fails_open_on_wrong_shape():
    assert nodes.parse_relevant_indices('{"relevant": "all of them"}', n=3) == [0, 1, 2]


def test_parse_relevant_indices_drops_out_of_range():
    assert nodes.parse_relevant_indices('{"relevant": [0, 5, 1]}', n=2) == [0, 1]


def test_parse_verification_grounded():
    result = nodes.parse_verification('{"grounded": true, "unsupported_claims": []}')
    assert result.grounded is True
    assert result.unsupported_claims == []


def test_parse_verification_not_grounded_keeps_claims():
    result = nodes.parse_verification('{"grounded": false, "unsupported_claims": ["Interns get 10 days"]}')
    assert result.grounded is False
    assert result.unsupported_claims == ["Interns get 10 days"]


def test_parse_verification_fails_closed_on_garbage():
    # The old string-matching parser would have called this grounded, since it doesn't say NOT_GROUNDED.
    result = nodes.parse_verification("Looks fine to me!")
    assert result.grounded is False
    assert result.unsupported_claims == []


def test_parse_verification_fails_closed_on_truncated_json():
    assert nodes.parse_verification('{"grounded": tr').grounded is False


def test_parse_verification_contradiction_is_not_grounded():
    result = nodes.parse_verification('{"grounded": true, "unsupported_claims": ["Interns get 10 days"]}')
    assert result.grounded is False


def test_build_revision_note_lists_each_problem():
    note = nodes.build_revision_note("Interns get 10 days.", ["Interns get 10 days", "Cited a missing source"])
    assert "Previous answer:\nInterns get 10 days." in note
    assert "- Interns get 10 days" in note
    assert "- Cited a missing source" in note


def test_build_revision_note_without_feedback_uses_generic_problem():
    note = nodes.build_revision_note("some draft", [])
    assert f"- {nodes.GENERIC_REVISION_PROBLEM}" in note


def test_route_after_grading_no_documents_searches_again_first():
    state = {"graded_documents": [], "requery_count": 0}
    assert nodes.route_after_grading(state) == "requery"


def test_route_after_grading_no_documents_after_requery_goes_to_cannot_answer():
    state = {"graded_documents": [], "requery_count": nodes.MAX_REQUERIES}
    assert nodes.route_after_grading(state) == "cannot_answer"


def test_requery_prompt_includes_question_failed_query_and_sections():
    llm = FakeLLM(['"earned leave entitlement"'])
    state = {
        "rewritten_query": "how many vacation days do I get",
        "search_query": "",
        "requery_count": 0,
        "documents": [{"doc_id": "d", "section": "Office Hours", "text": "t"}],
    }

    result = nodes.requery(state, llm=llm)

    prompt = llm.received_messages[0][1].content
    assert "Question: how many vacation days do I get" in prompt
    # With no earlier search_query, the failed query is the rewritten question itself.
    assert "Search query that found nothing relevant: how many vacation days do I get" in prompt
    assert "Office Hours" in prompt
    assert result == {"search_query": "earned leave entitlement", "requery_count": 1}


def test_retrieve_searches_with_search_query_but_reranks_against_the_question():
    class SpyRetriever:
        def retrieve(self, query, k):
            self.query = query
            return ["candidate"]

    class SpyReranker:
        def rerank(self, query, matches, top_k):
            self.query = query
            return []  # nothing survives, so no real chunk objects are needed downstream

    retriever, reranker = SpyRetriever(), SpyReranker()
    state = {"rewritten_query": "vacation days", "search_query": "earned leave"}
    nodes.retrieve(state, retriever, reranker=reranker)
    assert retriever.query == "earned leave"
    assert reranker.query == "vacation days"

    # Without a search_query (first search, or callers like the evals), the question is searched.
    nodes.retrieve({"rewritten_query": "vacation days"}, retriever, reranker=reranker)
    assert retriever.query == "vacation days"


def test_route_after_grading_with_documents_goes_to_generate():
    state = {"graded_documents": [{"doc_id": "d", "section": "s", "text": "t"}]}
    assert nodes.route_after_grading(state) == "generate"


def test_route_after_verification_grounded_ends():
    state = {"grounded": True, "needs_human_review": False}
    assert nodes.route_after_verification(state) == "end"


def test_route_after_verification_needs_review_escalates():
    state = {"grounded": False, "needs_human_review": True}
    assert nodes.route_after_verification(state) == "escalate_to_human"


def test_route_after_verification_retries_when_not_grounded_and_not_exhausted():
    state = {"grounded": False, "needs_human_review": False}
    assert nodes.route_after_verification(state) == "retry_with_feedback"


def test_cannot_answer_returns_standard_message():
    result = nodes.cannot_answer({})
    assert "don't have enough information" in result["answer"]
    assert result["citations"] == []


def test_apply_human_decision_approve_keeps_state_unchanged_besides_flags():
    result = nodes._apply_human_decision({"action": "approve"})
    assert result == {"needs_human_review": False, "human_reviewed": True}


def test_apply_human_decision_edit_replaces_answer():
    result = nodes._apply_human_decision({"action": "edit", "answer": "Custom answer."})
    assert result["answer"] == "Custom answer."
    assert result["needs_human_review"] is False
    assert result["human_reviewed"] is True


def test_apply_human_decision_reject_returns_cannot_answer_message():
    result = nodes._apply_human_decision({"action": "reject"})
    assert "don't have enough information" in result["answer"]
    assert result["citations"] == []
    assert result["human_reviewed"] is True


def test_apply_human_decision_unknown_action_defaults_to_approve():
    result = nodes._apply_human_decision({})
    assert result == {"needs_human_review": False, "human_reviewed": True}


# --- full graph, with a fake LLM standing in for the Groq API --------------------------------


def _build_test_store(tmp_path: Path) -> PolicyVectorStore:
    store = PolicyVectorStore(tmp_path / "chroma_db")
    parent_chunks, child_chunks = chunk_document(_sample_doc())
    store.add_chunks(parent_chunks, child_chunks)
    return store


def test_graph_passes_history_into_rewrite_query_prompt(tmp_path):
    store = _build_test_store(tmp_path)
    llm = FakeLLM(
        [
            rewrite_reply("does the annual leave policy apply to interns"),  # rewrite_query
            GRADE_NONE,  # grade_documents: nothing relevant, keeps the test short
            "intern leave entitlement",  # requery
            GRADE_NONE,  # grade_documents (second search): still nothing
        ]
    )
    app = build_graph(store, llm=llm)
    history = [{"question": "how much annual leave do I get", "answer": "21 days a year."}]

    app.invoke(initial_state("does this apply to interns", history=history))

    rewrite_call_messages = llm.received_messages[0]
    user_message = rewrite_call_messages[1]
    assert "how much annual leave do I get" in user_message.content
    assert "Latest question: does this apply to interns" in user_message.content


def test_graph_happy_path_ends_grounded(tmp_path):
    store = _build_test_store(tmp_path)
    llm = FakeLLM(
        [
            rewrite_reply("how much annual leave and carryover is allowed"),  # rewrite_query
            GRADE_ALL,  # grade_documents: keep everything
            "Employees carry over up to 5 days. [source: sample-policy, Annual Leave]",  # generate
            GROUNDED,  # verify_answer
        ]
    )
    app = build_graph(store, llm=llm)

    result = app.invoke(initial_state("how many carryover days do I get"))

    assert result["grounded"] is True
    assert result["needs_human_review"] is False
    assert result["retry_count"] == 1
    assert "carry over" in result["answer"]
    assert result["invalid_citations"] == []


def test_graph_no_relevant_documents_routes_to_cannot_answer(tmp_path):
    store = _build_test_store(tmp_path)
    llm = FakeLLM(
        [
            rewrite_reply("unrelated rewritten query"),  # rewrite_query
            GRADE_NONE,  # grade_documents: nothing relevant
            "quantum computing usage rules",  # requery
            GRADE_NONE,  # grade_documents (second search): still nothing
        ]
    )
    app = build_graph(store, llm=llm)

    result = app.invoke(initial_state("what is the policy for quantum computing"))

    assert "don't have enough information" in result["answer"]
    assert result["graded_documents"] == []
    assert result["requery_count"] == 1  # searched again exactly once before giving up
    assert llm.call_count == 4  # generate/verify never invoked


def test_graph_requery_finds_relevant_excerpts_then_answers(tmp_path):
    store = _build_test_store(tmp_path)
    llm = FakeLLM(
        [
            rewrite_reply("how many vacation days roll over"),  # rewrite_query
            GRADE_NONE,  # grade_documents: first search found nothing relevant
            "annual leave carryover rules",  # requery
            GRADE_ALL,  # grade_documents (second search)
            "Up to 5 days carry over. [source: sample-policy, Annual Leave]",  # generate
            GROUNDED,  # verify_answer
        ]
    )
    app = build_graph(store, llm=llm)

    result = app.invoke(initial_state("how many vacation days roll over"))

    assert result["grounded"] is True
    assert result["requery_count"] == 1
    assert result["search_query"] == "annual leave carryover rules"
    # Grading and generation still work from the user's question, not the alternative search.
    second_grade_prompt = llm.received_messages[3][1].content
    generate_prompt = llm.received_messages[4][1].content
    assert "Question: how many vacation days roll over" in second_grade_prompt
    assert "Question: how many vacation days roll over" in generate_prompt
    assert "annual leave carryover rules" not in generate_prompt


def test_graph_retries_generation_after_failed_verification_then_succeeds(tmp_path):
    store = _build_test_store(tmp_path)
    llm = FakeLLM(
        [
            rewrite_reply("rewritten query"),  # rewrite_query
            GRADE_ALL,  # grade_documents
            "an ungrounded first answer",  # generate (attempt 1)
            NOT_GROUNDED,  # verify_answer (attempt 1)
            "a corrected, grounded answer [source: sample-policy, Annual Leave]",  # generate (attempt 2)
            GROUNDED,  # verify_answer (attempt 2)
        ]
    )
    app = build_graph(store, llm=llm)

    result = app.invoke(initial_state("how many carryover days do I get"))

    assert result["retry_count"] == 2
    assert result["grounded"] is True
    assert result["needs_human_review"] is False
    assert "corrected" in result["answer"]
    assert result["verifier_feedback"] == []  # cleared once the answer passes


def test_retry_prompt_contains_previous_answer_and_verifier_feedback(tmp_path):
    store = _build_test_store(tmp_path)
    llm = FakeLLM(
        [
            rewrite_reply("rewritten query"),  # rewrite_query
            GRADE_ALL,  # grade_documents
            "Interns get 10 days of leave. [source: sample-policy, Intern Leave]",  # generate (attempt 1)
            NOT_GROUNDED,  # verify_answer (attempt 1)
            "Full-time employees get 21 days. [source: sample-policy, Annual Leave]",  # generate (attempt 2)
            GROUNDED,  # verify_answer (attempt 2)
        ]
    )
    app = build_graph(store, llm=llm)

    app.invoke(initial_state("how much leave do interns get"))

    first_generate_prompt = llm.received_messages[2][1].content
    retry_generate_prompt = llm.received_messages[4][1].content
    # First attempt is a plain prompt; only the retry gets the revision note.
    assert "failed a fact-check" not in first_generate_prompt
    assert "failed a fact-check" in retry_generate_prompt
    assert "Previous answer:\nInterns get 10 days of leave." in retry_generate_prompt
    # The verifier's unsupported claim...
    assert "- Interns get 10 days of leave" in retry_generate_prompt
    # ...and the made-up citation (no "Intern Leave" section was retrieved) are both fed back.
    assert "Cited [source: sample-policy, Intern Leave]" in retry_generate_prompt


def test_garbled_verifier_reply_does_not_pass_the_answer(tmp_path):
    store = _build_test_store(tmp_path)
    llm = FakeLLM(
        [
            rewrite_reply("rewritten query"),  # rewrite_query
            GRADE_ALL,  # grade_documents
            "answer attempt 1",  # generate
            "Looks fine to me!",  # verify: unparseable -> treated as NOT grounded
            "answer attempt 2",  # generate (retry, with the generic revision note)
            GROUNDED,  # verify
        ]
    )
    app = build_graph(store, llm=llm)

    result = app.invoke(initial_state("how many carryover days do I get"))

    assert result["retry_count"] == 2  # the garbled reply forced a retry instead of passing
    assert result["answer"] == "answer attempt 2"
    retry_generate_prompt = llm.received_messages[4][1].content
    assert nodes.GENERIC_REVISION_PROBLEM in retry_generate_prompt


def test_graph_pauses_for_human_review_after_exhausting_retries(tmp_path):
    store = _build_test_store(tmp_path)
    llm = FakeLLM(
        [
            rewrite_reply("rewritten query"),  # rewrite_query
            GRADE_ALL,  # grade_documents
            "answer attempt 1",  # generate
            NOT_GROUNDED,  # verify
            "answer attempt 2",  # generate
            NOT_GROUNDED,  # verify -- retry_count now at MAX_RETRIES
        ]
    )
    app = build_graph(store, llm=llm, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "review-thread"}}

    result = app.invoke(initial_state("how many carryover days do I get"), config=config)

    assert "__interrupt__" in result
    payload = result["__interrupt__"][0].value
    assert payload["retry_count"] == nodes.MAX_RETRIES
    assert payload["draft_answer"] == "answer attempt 2"
    # The reviewer sees why the draft failed.
    assert payload["verifier_feedback"] == ["Interns get 10 days of leave"]

    # graph state itself isn't finalized yet -- it's paused mid-way through escalate_to_human
    state = app.get_state(config)
    assert state.next == ("escalate_to_human",)


def test_resume_approve_keeps_draft_answer(tmp_path):
    store = _build_test_store(tmp_path)
    llm = FakeLLM(
        [
            rewrite_reply("rewritten query"),
            GRADE_ALL,
            "answer attempt 1",
            NOT_GROUNDED,
            "answer attempt 2",
            NOT_GROUNDED,
        ]
    )
    app = build_graph(store, llm=llm, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "approve-thread"}}
    app.invoke(initial_state("how many carryover days do I get"), config=config)

    result = app.invoke(Command(resume={"action": "approve"}), config=config)

    assert result["answer"] == "answer attempt 2"
    assert result["needs_human_review"] is False
    assert result["human_reviewed"] is True


def test_resume_edit_replaces_answer(tmp_path):
    store = _build_test_store(tmp_path)
    llm = FakeLLM(
        [
            rewrite_reply("rewritten query"),
            GRADE_ALL,
            "answer attempt 1",
            NOT_GROUNDED,
            "answer attempt 2",
            NOT_GROUNDED,
        ]
    )
    app = build_graph(store, llm=llm, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "edit-thread"}}
    app.invoke(initial_state("how many carryover days do I get"), config=config)

    result = app.invoke(
        Command(resume={"action": "edit", "answer": "You may carry over up to 5 days."}), config=config
    )

    assert result["answer"] == "You may carry over up to 5 days."
    assert result["human_reviewed"] is True


def test_resume_reject_returns_cannot_answer_message(tmp_path):
    store = _build_test_store(tmp_path)
    llm = FakeLLM(
        [
            rewrite_reply("rewritten query"),
            GRADE_ALL,
            "answer attempt 1",
            NOT_GROUNDED,
            "answer attempt 2",
            NOT_GROUNDED,
        ]
    )
    app = build_graph(store, llm=llm, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "reject-thread"}}
    app.invoke(initial_state("how many carryover days do I get"), config=config)

    result = app.invoke(Command(resume={"action": "reject"}), config=config)

    assert "don't have enough information" in result["answer"]
    assert result["human_reviewed"] is True


def test_is_greeting():
    assert nodes.is_greeting("hi") is True
    assert nodes.is_greeting("Hello!") is True
    assert nodes.is_greeting("good morning") is True
    assert nodes.is_greeting("thanks") is True
    assert nodes.is_greeting("what is the WFH policy?") is False


def test_is_greeting_recognizes_self_introduction():
    assert nodes.is_greeting("my name is harshil") is True
    assert nodes.is_greeting("hi, my name is harshil") is True
    assert nodes.is_greeting("I am John Smith") is True
    assert nodes.is_greeting("I'm Alex") is True
    assert nodes.is_greeting("call me Sam") is True
    # Not every "I am ..." / "my name is ..." should be swallowed -- only bare introductions.
    assert nodes.is_greeting("I am on probation, what leave can I take") is False
    assert nodes.is_greeting("my name is on the leave form") is False


def test_extract_name_introduction():
    assert nodes.extract_name_introduction("my name is harshil") == "Harshil"
    assert nodes.extract_name_introduction("I am John Smith") == "John Smith"
    assert nodes.extract_name_introduction("what is the WFH policy?") is None


def test_graph_handles_greeting_without_retrieval(tmp_path):
    store = _build_test_store(tmp_path)
    llm = FakeLLM(["hi"])
    app = build_graph(store, llm=llm)
    result = app.invoke(initial_state("hi"))

    assert "PolicyGuard" in result["answer"]
    assert result["grounded"] is True
    assert result["citations"] == []


def test_graph_greets_user_by_name_without_retrieval(tmp_path):
    store = _build_test_store(tmp_path)
    llm = FakeLLM(["my name is harshil"])
    app = build_graph(store, llm=llm)
    result = app.invoke(initial_state("my name is harshil"))

    assert "Hi Harshil!" in result["answer"]
    assert result["grounded"] is True
    assert result["citations"] == []


def test_out_of_scope_routing(tmp_path):
    store = _build_test_store(tmp_path)
    llm = FakeLLM([rewrite_reply("what is the capital of France", intent="out_of_scope")])
    app = build_graph(store, llm=llm)
    result = app.invoke(initial_state("what is the capital of France"))

    assert "specialized in company HR and IT policies" in result["answer"]
    assert result["grounded"] is True
    assert result["citations"] == []


def test_ambiguity_clarification_routing(tmp_path):
    store = _build_test_store(tmp_path)
    llm = FakeLLM(["tell me the policy"])
    app = build_graph(store, llm=llm)
    result = app.invoke(initial_state("tell me the policy"))

    assert "question is very broad" in result["answer"]
    assert result["grounded"] is True
    assert result["citations"] == []


# --- intent routing: regex shortcuts + one LLM call --------------------------------------


def test_fast_intent_shortcuts_greetings_and_exact_vague_phrases():
    assert nodes.fast_intent("hi") == "greeting"
    assert nodes.fast_intent("my name is harshil") == "greeting"
    assert nodes.fast_intent("policy") == "clarification"
    assert nodes.fast_intent("help") == "clarification"


def test_fast_intent_leaves_everything_else_to_the_llm():
    # Off-topic questions no longer have a regex shortcut -- the LLM classifies them.
    assert nodes.fast_intent("what is the capital of France") is None
    assert nodes.fast_intent("hey, how many sick days do I get") is None
    assert nodes.fast_intent("can I watch a movie during office hours") is None


def test_parse_rewrite_valid():
    result = nodes.parse_rewrite('{"intent": "out_of_scope", "rewritten_query": "poem about cats"}', "q")
    assert result.intent == "out_of_scope"
    assert result.rewritten_query == "poem about cats"


def test_parse_rewrite_garbage_falls_back_to_policy_question_with_original_wording():
    result = nodes.parse_rewrite("annual leave carryover rules", "how much leave carries over")
    assert result.intent == "policy_question"
    assert result.rewritten_query == "how much leave carries over"


def test_parse_rewrite_unknown_intent_falls_back_to_policy_question():
    result = nodes.parse_rewrite('{"intent": "small_talk", "rewritten_query": "x"}', "the question")
    assert result.intent == "policy_question"
    assert result.rewritten_query == "the question"


def test_parse_rewrite_empty_query_keeps_original_wording():
    result = nodes.parse_rewrite('{"intent": "policy_question", "rewritten_query": "  "}', "the question")
    assert result.rewritten_query == "the question"


def test_route_after_rewrite_follows_intent():
    assert nodes.route_after_rewrite({"intent": "policy_question"}) == "retrieve"
    assert nodes.route_after_rewrite({"intent": "greeting"}) == "handle_greeting"
    assert nodes.route_after_rewrite({"intent": "out_of_scope"}) == "handle_out_of_scope"
    assert nodes.route_after_rewrite({"intent": "clarification"}) == "handle_clarification"
    assert nodes.route_after_rewrite({}) == "retrieve"  # no intent -> search, never send away


def test_rewrite_query_shortcut_skips_the_llm():
    llm = FakeLLM([])

    result = nodes.rewrite_query(initial_state("thanks"), llm=llm)

    assert result == {"intent": "greeting", "rewritten_query": "thanks"}
    assert llm.call_count == 0


def test_rewrite_query_uses_llm_intent_and_query():
    llm = FakeLLM([rewrite_reply("poem about cats", intent="out_of_scope")])

    result = nodes.rewrite_query(initial_state("write me a poem about cats"), llm=llm)

    assert result == {"intent": "out_of_scope", "rewritten_query": "poem about cats"}
    assert "When in doubt" in llm.received_messages[0][0].content  # the system prompt


def test_graph_llm_classified_off_topic_question_skips_retrieval(tmp_path):
    store = _build_test_store(tmp_path)
    llm = FakeLLM([rewrite_reply("prime minister of India", intent="out_of_scope")])
    app = build_graph(store, llm=llm)

    result = app.invoke(initial_state("who is the prime minister of India"))

    assert "specialized in company HR and IT policies" in result["answer"]
    assert result["intent"] == "out_of_scope"
    assert result["documents"] == []
    assert llm.call_count == 1  # just the rewrite/intent call
