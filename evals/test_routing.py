"""Intent routing eval: does `rewrite_query` send each message down the right path?

Judge-free: it calls only the app's own model (GROQ_MODEL) once per message, through the real
`nodes.rewrite_query` (regex shortcuts + one LLM call), and compares the intent with a label in
data/eval/routing_golden.json. Run it with:

    deepeval test run evals/test_routing.py        # or plain: pytest evals/test_routing.py

`test_llm_router` passes or fails per message. A policy question routed anywhere else is
reported as a LOST ANSWER -- the costly mistake, since that employee gets no answer at all; an
off-topic message routed to the policy search only costs time.

`test_regex_baseline_report` runs the regex router PolicyGuard used before (frozen copy below,
no LLM, free) over the same messages and prints what it gets wrong. It's report-only and always
passes; run with `-s` to see the table.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from policyguard.orchestration import nodes
from policyguard.orchestration.graph import initial_state

ROUTING_GOLDEN = Path(__file__).resolve().parents[1] / "data" / "eval" / "routing_golden.json"
CASES = json.loads(ROUTING_GOLDEN.read_text())


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_llm_router(case, generator_llm):
    state = initial_state(case["message"], history=case.get("history"))

    result = nodes.rewrite_query(state, llm=generator_llm)

    expected, got = case["expected_intent"], result["intent"]
    lost = " (LOST ANSWER)" if expected == "policy_question" and got != expected else ""
    assert got == expected, f"expected {expected}, got {got}{lost}: {case['message']!r}"


# --- the regex router used before the LLM router (frozen copy, for comparison only) ----------

_OLD_OUT_OF_SCOPE_REGEX = re.compile(
    r"\b(capital\s+of|weather\s+in|recipe|joke|coding|python\s+script|binary\s+search|calculate|math|who\s+won|president\s+of|movie|song)\b",
    re.IGNORECASE,
)


def _old_regex_intent(text: str) -> str:
    if nodes.is_greeting(text):
        return "greeting"
    words = set(re.findall(r"\b\w+\b", text.lower()))
    if _OLD_OUT_OF_SCOPE_REGEX.search(text) and not words.intersection(nodes._POLICY_KEYWORDS):
        return "out_of_scope"
    if nodes.is_ambiguous(text):
        return "clarification"
    return "policy_question"


def test_regex_baseline_report():
    wrong = [
        (c["id"], c["expected_intent"], _old_regex_intent(c["message"]))
        for c in CASES
        if _old_regex_intent(c["message"]) != c["expected_intent"]
    ]
    print(f"\nOld regex router: {len(CASES) - len(wrong)}/{len(CASES)} correct")
    for case_id, expected, got in wrong:
        lost = "  (LOST ANSWER)" if expected == "policy_question" else ""
        print(f"  {case_id:32} expected {expected:16} got {got}{lost}")
