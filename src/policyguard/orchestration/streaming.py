"""Runs the graph for a front end (Streamlit UI, FastAPI /ask/stream) and reports progress.

`stream_graph` yields a `StageEvent` each time a node finishes, labelled with what happens
next, then a single `ResultEvent` with the final state. It never yields answer text while the
graph is still running: `generate` drafts can fail `verify_answer` and be revised, so the only
answer a caller ever sees is the one in the `ResultEvent`, after verification has finished. A
retry shows up as a "revising" stage label, not as a second draft glued onto the first.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from langgraph.graph.state import CompiledStateGraph

from policyguard.orchestration.nodes import MAX_RETRIES


@dataclass
class StageEvent:
    node: str
    label: str


@dataclass
class ResultEvent:
    # The final state's values, or {"__interrupt__": [{"value": payload}]} if the graph paused
    # for human review -- the same shape `graph.invoke()` returns in that case.
    result: dict


_HANDLER_NODES = {"handle_greeting", "handle_out_of_scope", "handle_clarification"}


def stage_label(node: str, update: dict, attempts: int) -> str | None:
    """What the user should be told once `node` has finished with this state `update`.

    `attempts` is how many answers `generate` has written so far. Returns None when there is
    nothing worth showing (e.g. the step straight to a fixed "cannot answer" reply).
    """
    if node == "rewrite_query":
        # Greetings, off-topic and vague messages go straight to a reply, with no search.
        return "Searching policy documents..." if update.get("intent") == "policy_question" else None
    if node == "retrieve":
        return "Checking which excerpts are relevant..."
    if node == "grade_documents":
        return "Writing answer..." if update.get("graded_documents") else None
    if node == "requery":
        return "No relevant excerpts found, searching again with different wording..."
    if node == "generate":
        return "Checking the answer against the policy..."
    if node == "verify_answer":
        if update.get("grounded"):
            return None
        if update.get("needs_human_review"):
            return "Couldn't verify the answer; sending it for human review..."
        return f"Answer didn't pass the check, revising (attempt {attempts + 1} of {MAX_RETRIES})..."
    if node in _HANDLER_NODES:
        return "Responding..."
    return None


def stream_graph(graph: CompiledStateGraph, state: dict, config: dict) -> Iterator[StageEvent | ResultEvent]:
    """Runs `graph` on `state`, yielding a StageEvent per finished node, then one ResultEvent.

    The graph must be compiled with a checkpointer: the final state (or the pending human-review
    interrupt) is read back from it under `config`'s thread id. Exceptions from the graph
    propagate to the caller.
    """
    attempts = 0
    for chunk in graph.stream(state, config=config, stream_mode="updates"):
        for node, update in chunk.items():
            if node == "__interrupt__":
                continue  # the pause itself; reported via the ResultEvent below
            update = update or {}
            attempts = update.get("retry_count", attempts)
            label = stage_label(node, update, attempts)
            if label:
                yield StageEvent(node=node, label=label)

    final_state = graph.get_state(config)
    if final_state.next:
        payload = final_state.tasks[0].interrupts[0].value
        yield ResultEvent(result={"__interrupt__": [{"value": payload}]})
    else:
        yield ResultEvent(result=final_state.values)
