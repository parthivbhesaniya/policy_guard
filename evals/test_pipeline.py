"""End-to-end pipeline eval: the RAG triad (DeepEval).

Runs the full PolicyGuard LangGraph app -- LLM query rewrite, hybrid retrieval + Cohere rerank,
document grading, generation, and the verify/retry loop -- exactly as the UI does, for every
answerable golden question, then judges:

- Answer Relevancy: does the final answer address the question?
- Contextual Relevancy: is the context the generator was given (the graded documents) relevant
  to the question?
- Faithfulness: is every claim in the final answer supported by that context?

Each answerable test also checks citations without a judge: the answer must cite the golden
`expected_section` and no section that wasn't retrieved. An answerable question the pipeline
refuses to answer fails outright (there is no context left to judge). If the verify loop gives up
and escalates to a human, the unverified draft is judged and `escalated` is recorded in the test
case metadata.

Unanswerable golden questions run through `test_pipeline_refuses_unanswerable` instead, also
without a judge: the app must decline (the "don't have enough information" refusal or the
off-topic reply) with no citations and no escalation.

On the Groq free tier the judge's daily token quota (TPD) can run out mid-run. When it does, that
test fails as "not scored" and every later test is skipped without running the pipeline, so no
generator tokens are wasted; re-run the skipped ones with -k once the quota refills.

    deepeval test run evals/test_pipeline.py
    deepeval test run evals/test_pipeline.py -k "office-hours-01 or tor-approval-01"   # a subset
    EVAL_INCLUDE_REASON=1 deepeval test run evals/test_pipeline.py                     # with judge reasons

Contextual Relevancy is reported but never fails a test (threshold 0). It scores the share of
context *statements* that bear on the question, so a narrow question scores low against even a
perfect context. E.g. "When is a medical certificate required for sick leave?" retrieves exactly
the four-sentence Sick Leave clause; the judge marks only the certificate rule relevant (not
"ten days per year", "cannot be encashed", "carried over up to 20 days") and scores 0.25.
Switching from ~2,000-char fixed windows to one-topic-per-chunk cut the context ~70% but barely
moved this metric. Only per-question sentence filtering would push it past 0.7, which would cost
an extra LLM call per question to satisfy the metric rather than improve answers. Answer Relevancy
and Faithfulness are the pass/fail signals; Contextual Relevancy is tracked for trends.
"""

from __future__ import annotations

import pytest
from deepeval import assert_test
from deepeval.metrics import AnswerRelevancyMetric, ContextualRelevancyMetric, FaithfulnessMetric
from deepeval.test_case import LLMTestCase
from groq import RateLimitError
from langgraph.checkpoint.memory import InMemorySaver

from policyguard import observability
from policyguard.evaluation.dataset import GoldenExample, load_golden_dataset
from policyguard.orchestration import nodes
from policyguard.orchestration.graph import build_graph, initial_state

# Same number of context blocks the app hands to generation (build_graph's default).
K = 4

GOLDEN_EXAMPLES = load_golden_dataset()
ANSWERABLE_EXAMPLES = [e for e in GOLDEN_EXAMPLES if e.answerable]
UNANSWERABLE_EXAMPLES = [e for e in GOLDEN_EXAMPLES if not e.answerable]

# The two ways the app declines: no relevant policy text, or an off-topic question.
REFUSAL = nodes.cannot_answer({})["answer"]
OUT_OF_SCOPE = nodes.handle_out_of_scope({})["answer"]

_quota = {"exhausted": False}


@pytest.fixture(scope="module")
def app(store, retriever, reranker, generator_llm):
    # A checkpointer is required for escalate_to_human's interrupt; in-memory is enough here.
    return build_graph(store, llm=generator_llm, k=K, checkpointer=InMemorySaver(), retriever=retriever, reranker=reranker)


@pytest.mark.parametrize("example", ANSWERABLE_EXAMPLES, ids=lambda e: e.id)
def test_pipeline(example: GoldenExample, app, judge, threshold, include_reason):
    if _quota["exhausted"]:
        pytest.skip("Groq daily token quota exhausted earlier in this run -- not scored")

    config = observability.run_config("eval", thread_id=example.id)
    result = app.invoke(initial_state(example.question), config=config)

    escalated = bool(result.get("__interrupt__"))
    answer = result["__interrupt__"][0].value["draft_answer"] if escalated else result["answer"]
    context = result["graded_documents"]
    if not context:
        pytest.fail(f"Pipeline refused to answer an answerable question: {answer!r}")

    test_case = LLMTestCase(
        name=example.id,
        input=example.question,
        actual_output=answer,
        expected_output=example.expected_answer,
        retrieval_context=[d["text"] for d in context],
        additional_metadata={
            "rewritten_query": result["rewritten_query"],
            # Set only when the first search found nothing relevant and `requery` searched again.
            "search_query": result["search_query"],
            "requeried": result["requery_count"] > 0,
            "expected_section": example.expected_section,
            "retrieved_sections": [d["section"] for d in result["documents"]],
            "graded_sections": [d["section"] for d in context],
            "generation_attempts": result["retry_count"],
            "escalated": escalated,
            "invalid_citations": result["invalid_citations"],
        },
    )
    try:
        assert_test(
            test_case,
            [
                AnswerRelevancyMetric(threshold=threshold, model=judge, include_reason=include_reason),
                # Report-only (see module docstring): scored and shown, never fails the test.
                ContextualRelevancyMetric(threshold=0.0, model=judge, include_reason=include_reason),
                FaithfulnessMetric(threshold=threshold, model=judge, include_reason=include_reason),
            ],
        )
    except RateLimitError as err:
        if "tokens per day" not in str(err):
            raise
        _quota["exhausted"] = True
        pytest.fail("Not scored: Groq daily token quota (TPD) exhausted", pytrace=False)

    # Checked after the judge so its scores are still recorded when only the citations are wrong.
    citation_problems = _citation_problems(example, result)
    assert not citation_problems, "; ".join(citation_problems)


@pytest.mark.parametrize("example", UNANSWERABLE_EXAMPLES, ids=lambda e: e.id)
def test_pipeline_refuses_unanswerable(example: GoldenExample, app):
    if _quota["exhausted"]:
        pytest.skip("Groq daily token quota exhausted earlier in this run -- not scored")

    config = observability.run_config("eval", thread_id=example.id)
    result = app.invoke(initial_state(example.question), config=config)

    assert not result.get("__interrupt__"), "Escalated to a human instead of declining"
    answer = result["answer"]
    assert answer.strip() == OUT_OF_SCOPE or REFUSAL in answer, f"Did not decline: {answer!r}"
    assert not result["citations"] and not result["invalid_citations"], (
        f"A refusal must carry no citations: {result['citations'] + result['invalid_citations']}"
    )


def _citation_problems(example: GoldenExample, result: dict) -> list[str]:
    problems = []
    if result["invalid_citations"]:
        problems.append(f"cites sections that weren't retrieved: {result['invalid_citations']}")
    cited = {(c["doc_id"], c["section"]) for c in result["citations"]}
    expected = (example.expected_doc_id, example.expected_section)
    if expected not in cited:
        problems.append(f"doesn't cite the expected section {expected}; cited {sorted(cited)}")
    return problems
