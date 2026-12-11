"""Nodes and routing functions for the LangGraph orchestrator.

Flow: rewrite_query -> retrieve -> grade_documents -> (generate | requery -> retrieve [once] |
cannot_answer); generate -> verify_answer -> (generate [retry] | escalate_to_human | end).

Parsing helpers (parse_relevant_indices, parse_verification, build_revision_note,
_apply_human_decision) are split out from the node functions that call the LLM / pause the
graph so they can be unit-tested without live API calls or a running graph.

The grader and verifier reply in JSON, validated with Pydantic. They fail in opposite
directions on an unparseable reply, on purpose: the grader is only a recall filter, so it
keeps every excerpt (dropping them would turn a parse glitch into a false "cannot answer");
the verifier is the safety gate, so it treats the answer as NOT grounded (a parse glitch must
never let an unchecked answer through).
"""

from __future__ import annotations

import json
import re
from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import BaseModel, ValidationError

from policyguard.generation.chain import ContextBlock, build_context_blocks
from policyguard.generation.citations import Citation, parse_citations, validate_citations
from policyguard.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from policyguard.orchestration.state import GraphState
from policyguard.retrieval.hybrid import HybridRetriever
from policyguard.retrieval.reranker import CohereReranker

MAX_RETRIES = 2
# Extra searches with different wording when a search finds nothing relevant, before giving up.
MAX_REQUERIES = 1

# GraphState is checkpointed (serialized to SQLite), so it stores plain dicts rather than the
# ContextBlock/Citation dataclasses those checkpoints wouldn't otherwise recognize -- these
# helpers convert at the node boundary.


def _block_to_dict(block: ContextBlock) -> dict:
    return {"doc_id": block.doc_id, "section": block.section, "text": block.text}


def _block_from_dict(data: dict) -> ContextBlock:
    return ContextBlock(doc_id=data["doc_id"], section=data["section"], text=data["text"])


def _citation_to_dict(citation: Citation) -> dict:
    return {"doc_id": citation.doc_id, "section": citation.section}

REWRITE_PROMPT = """You handle the first step for PolicyGuard, an assistant that answers \
employees' questions from the company's internal HR and IT policy documents. For the employee's \
latest message below, do two things.

1. Classify its intent as exactly one of:
- "policy_question": anything about working at the company -- leave, pay, benefits, hiring,
  contracts, notice periods, conduct, office rules, IT, travel, expenses, who approves what --
  even if the documents might not cover it, and even if it's phrased casually or mentions
  something unusual (e.g. "can I watch a movie during office hours" is a policy question).
- "greeting": a greeting, thanks, goodbye, or a question about the assistant itself, with no
  policy question in it (e.g. "hi", "thanks, that helps", "who are you").
- "out_of_scope": clearly unrelated to working at the company -- general knowledge, trivia,
  news, coding help, recipes, creative writing (e.g. "who is the prime minister of India",
  "write me a poem").
- "clarification": about policies, but too vague to search for any specific topic (e.g. "tell
  me everything", "what are the rules").
When in doubt, choose "policy_question". Sending an off-topic message to the policy search
costs little, but calling a real policy question off-topic loses the employee's answer.

2. Rewrite it into a clear, specific, standalone search query for retrieving relevant sections
from the policy documents. Keep it short, and preserve any specific nouns, names, or entities
already in the question -- do not add generic words like "policy" unless the question is
already specifically about a policy's rules (e.g. don't turn "what is the company name" into
"company name policy"; that changes what's being asked for). If the latest question is already
clear and specific on its own, keep it unchanged.

If the latest question refers back to the conversation so far (e.g. "this", "that", "it", "the
same policy", "what about interns"), use the conversation to make the rewritten query stand on
its own -- e.g. a conversation about the annual leave policy followed by "does this apply to
interns" should become "does the annual leave policy apply to interns" (a policy_question).
Only use the conversation to resolve such references; don't pull in unrelated details from
earlier turns.

Return ONLY a JSON object, with no other text, in this form:
{"intent": "policy_question", "rewritten_query": "<the rewritten query>"}"""

GRADE_PROMPT_TEMPLATE = """You are grading whether policy excerpts are relevant to a question.

Question: {question}

Excerpts:
{excerpts}

Return ONLY a JSON object, with no other text, listing the 0-based indices of the excerpts \
that are relevant to answering the question, e.g. {{"relevant": [0, 2]}}. If none are \
relevant, return {{"relevant": []}}.
"""

VERIFY_PROMPT_TEMPLATE = """You are checking whether an answer is fully supported by the policy \
excerpts it was generated from (no unsupported claims).

Excerpts:
{excerpts}

Answer to check:
{answer}

Return ONLY a JSON object, with no other text, in this form:
{{"grounded": true or false, "unsupported_claims": ["<claim from the answer>", ...]}}

List in "unsupported_claims" every claim in the answer that the excerpts do not support, \
quoted or closely paraphrased from the answer. Set "grounded" to true only if every claim is \
supported, in which case "unsupported_claims" is []. An answer that makes no factual claims at \
all -- for example, one that says it cannot answer or doesn't have enough information -- is \
vacuously grounded: return {{"grounded": true, "unsupported_claims": []}}.
"""

REVISION_INSTRUCTIONS = """Your previous answer to this question failed a fact-check against \
the policy excerpts above.

Previous answer:
{previous_answer}

Problems found:
{problems}

Write a corrected answer. Remove or fix every problem listed, keep only claims directly \
supported by the policy excerpts above, and cite only sources shown above. Reply with only the \
corrected answer."""

REQUERY_PROMPT_TEMPLATE = """An employee asked a question about the company's internal HR and IT \
policy documents, but the search query below found no relevant policy excerpts.

Question: {question}
Search query that found nothing relevant: {failed_query}
Sections it found, none of them relevant: {sections}

Write ONE different search query for the same question. Use the wording a formal HR policy \
document would likely use (e.g. "earned leave" rather than "vacation days", "separation" or \
"resignation" rather than "quitting"), or make it broader if the previous query was too narrow. \
Don't change what is being asked, and don't repeat the previous query.

Return ONLY the new search query, with no explanation or quotation marks."""

# Used when the verifier's reply couldn't be parsed, so there's no specific claim to point at.
GENERIC_REVISION_PROBLEM = "The previous answer could not be confirmed as fully supported by the excerpts."


def _invoke_text(llm: BaseChatModel, system: str, user: str) -> str:
    response = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    return response.content if isinstance(response.content, str) else str(response.content)


def _format_history(history: list[dict]) -> str:
    if not history:
        return ""
    valid_turns = [
        t for t in history
        if t.get("answer")
        and "don't have enough information" not in t["answer"]
        and "PolicyGuard" not in t["answer"]
    ]
    if not valid_turns:
        return ""
    turns = "\n\n".join(f"Q: {turn['question']}\nA: {turn['answer']}" for turn in valid_turns)
    return f"Conversation so far:\n{turns}\n\n"


_GREETING_REGEX = re.compile(
    r"^(hi|hello|hey|heya|howdy|greetings|good\s+(morning|afternoon|evening)|thanks|thank\s+you|bye|goodbye|who\s+are\s+you|what\s+can\s+you\s+do)[\s!.,?]*$",
    re.IGNORECASE,
)

_POLICY_KEYWORDS = {
    "policy", "wfh", "leave", "vacation", "remote", "sick", "salary", "pay",
    "insurance", "notice", "probation", "work", "office", "laptop", "password",
    "it", "hr", "allowance", "expense", "benefit", "claim", "reimbursement"
}

_NAME_INTRO_REGEX = re.compile(
    r"^(?:hi|hello|hey)?[\s,!.]*"
    r"(?:my\s+name\s+is|i\s*am|i'm|this\s+is|call\s+me)\s+"
    r"([a-zA-Z][a-zA-Z'\-]*(?:\s+[a-zA-Z][a-zA-Z'\-]*){0,2})"
    r"[\s!.,?]*$",
    re.IGNORECASE,
)


def extract_name_introduction(text: str) -> str | None:
    """Returns the stated name if `text` is a self-introduction (e.g. "my name is X"), else None."""
    match = _NAME_INTRO_REGEX.match(text.strip())
    if not match:
        return None
    name = match.group(1).strip()
    if set(re.findall(r"\b\w+\b", name.lower())).intersection(_POLICY_KEYWORDS):
        return None
    return " ".join(part.capitalize() for part in name.split())


_AMBIGUOUS_QUERIES = {
    "policy", "policies", "what is the policy", "tell me the policy", "show me policy",
    "tell me about policy", "help", "information", "details"
}


def is_greeting(text: str) -> bool:
    cleaned = text.strip().lower()
    if _GREETING_REGEX.match(cleaned):
        return True
    words = set(re.findall(r"\b\w+\b", cleaned))
    if len(words) <= 3 and any(w in {"hi", "hello", "hey", "greetings", "thanks", "thank"} for w in words):
        if not words.intersection(_POLICY_KEYWORDS):
            return True
    if extract_name_introduction(text) is not None:
        return True
    return False


def is_ambiguous(text: str) -> bool:
    cleaned = text.strip().lower().strip("?.!")
    if cleaned in _AMBIGUOUS_QUERIES:
        return True
    words = set(re.findall(r"\b\w+\b", cleaned))
    if len(words) <= 2 and words.issubset({"what", "is", "the", "policy", "tell", "me", "about", "show"}):
        return True
    return False


Intent = Literal["policy_question", "greeting", "out_of_scope", "clarification"]


class RewriteResult(BaseModel):
    intent: Intent
    rewritten_query: str = ""


def fast_intent(text: str) -> Intent | None:
    """Regex shortcuts for the two cases they get reliably right -- plain greetings (incl. "my
    name is ...") and exact vague phrases like "policy" or "help" -- so those skip the LLM call.
    Everything else, off-topic questions included, is classified by the LLM in rewrite_query."""
    if is_greeting(text):
        return "greeting"
    if is_ambiguous(text):
        return "clarification"
    return None


def parse_rewrite(raw_text: str, question: str) -> RewriteResult:
    """Fails toward search: an unparseable reply is treated as a policy question about the
    original wording, since a real question wrongly sent away would lose its answer, while an
    off-topic one wrongly searched is still caught by grading and cannot_answer."""
    try:
        result = RewriteResult.model_validate(_extract_json(raw_text))
    except ValidationError:
        return RewriteResult(intent="policy_question", rewritten_query=question)
    result.rewritten_query = result.rewritten_query.strip().strip('"') or question
    return result


_INTENT_ROUTES = {
    "greeting": "handle_greeting",
    "out_of_scope": "handle_out_of_scope",
    "clarification": "handle_clarification",
}


def route_after_rewrite(state: GraphState) -> str:
    return _INTENT_ROUTES.get(state.get("intent"), "retrieve")


def handle_greeting(state: GraphState) -> dict:
    name = extract_name_introduction(state["question"])
    if name:
        answer_text = (
            f"Hi {name}! I am PolicyGuard, your assistant for company HR and IT policy questions. "
            "How can I help you today?"
        )
    else:
        answer_text = (
            "Hello! I am PolicyGuard, your assistant for company HR and IT policy questions. "
            "How can I help you today?"
        )
    return {
        "answer": answer_text,
        "citations": [],
        "invalid_citations": [],
        "grounded": True,
    }


def handle_out_of_scope(state: GraphState) -> dict:
    answer_text = (
        "I am PolicyGuard, an AI assistant specialized in company HR and IT policies. "
        "I cannot assist with general knowledge, trivia, or off-topic queries. "
        "Please ask a question related to company policies (e.g. Annual Leave, WFH, IT Security, or Expenses)."
    )
    return {
        "answer": answer_text,
        "citations": [],
        "invalid_citations": [],
        "grounded": True,
    }


def handle_clarification(state: GraphState) -> dict:
    answer_text = (
        "Your question is very broad. Could you please specify which policy area you are interested in?\n\n"
        "For example:\n"
        "- **Annual Leave & Carryover Rules**\n"
        "- **Work From Home (WFH) & Remote Work**\n"
        "- **IT Security & Asset Management**\n"
        "- **Expense Reimbursement & Travel**"
    )
    return {
        "answer": answer_text,
        "citations": [],
        "invalid_citations": [],
        "grounded": True,
    }


def rewrite_query(state: GraphState, llm: BaseChatModel) -> dict:
    """Classifies the message's intent and rewrites it into a standalone search query, in one
    LLM call (or none, for the regex shortcuts in `fast_intent`)."""
    raw_q = state["question"]
    shortcut = fast_intent(raw_q)
    if shortcut is not None:
        return {"intent": shortcut, "rewritten_query": raw_q}
    history_block = _format_history(state.get("history", []))
    user_prompt = f"{history_block}Latest question: {raw_q}"
    result = parse_rewrite(_invoke_text(llm, REWRITE_PROMPT, user_prompt), raw_q)
    return {"intent": result.intent, "rewritten_query": result.rewritten_query}


def retrieve(
    state: GraphState,
    retriever: HybridRetriever,
    reranker: CohereReranker | None = None,
    k: int = 4,
    fetch_k: int | None = None,
) -> dict:
    """Hybrid (dense + BM25) retrieval, optionally reranked down to `k` before grading.

    Searches with `search_query` (set by `requery` after a failed search) when there is one, but
    always reranks against the user's actual question, `rewritten_query`: the alternative wording
    is only a way to find candidates, and grading judges them against the real question anyway.
    """
    fetch_k = fetch_k or max(k * 3, 10)
    query = state.get("search_query") or state["rewritten_query"]
    candidates = retriever.retrieve(query, k=fetch_k)

    if reranker is not None and candidates:
        candidates = reranker.rerank(state["rewritten_query"], candidates, top_k=k)
    else:
        candidates = candidates[:k]

    return {"documents": [_block_to_dict(b) for b in build_context_blocks(candidates)]}


class GradeResult(BaseModel):
    relevant: list[int]


class VerificationResult(BaseModel):
    grounded: bool
    unsupported_claims: list[str] = []


def _extract_json(raw_text: str) -> object | None:
    """Pulls the first JSON object/array out of an LLM reply, tolerating ```json fences or a
    sentence of preamble around it. Returns None if nothing parses."""
    match = re.search(r"[\[{].*[\]}]", raw_text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def parse_relevant_indices(raw_text: str, n: int) -> list[int]:
    """Fails OPEN (keeps every excerpt) if the grader's reply can't be parsed -- see module
    docstring. A bare array like [0, 2] is accepted too, in case the model drops the wrapper."""
    data = _extract_json(raw_text)
    if isinstance(data, list):
        data = {"relevant": data}
    try:
        result = GradeResult.model_validate(data)
    except ValidationError:
        return list(range(n))
    return [i for i in result.relevant if 0 <= i < n]


def grade_documents(state: GraphState, llm: BaseChatModel) -> dict:
    documents = [_block_from_dict(d) for d in state["documents"]]
    if not documents:
        return {"graded_documents": []}

    excerpts = "\n\n".join(f"[{i}] ({d.doc_id}, {d.section})\n{d.text}" for i, d in enumerate(documents))
    # Uses the disambiguated `rewritten_query`, not the raw `question` -- a follow-up like "does
    # this apply to interns" is meaningless to the grader on its own, even though the excerpts
    # retrieved for it are the right ones.
    prompt = GRADE_PROMPT_TEMPLATE.format(question=state["rewritten_query"], excerpts=excerpts)
    raw = _invoke_text(llm, "You are a strict but fair relevance grader.", prompt)
    indices = parse_relevant_indices(raw, len(documents))

    return {"graded_documents": [_block_to_dict(documents[i]) for i in indices]}


def route_after_grading(state: GraphState) -> str:
    if state["graded_documents"]:
        return "generate"
    if state.get("requery_count", 0) < MAX_REQUERIES:
        return "requery"
    return "cannot_answer"


def requery(state: GraphState, llm: BaseChatModel) -> dict:
    """Writes a differently-worded search query after a search found nothing relevant (e.g. the
    policy says "earned leave" where the employee said "vacation"). Only `retrieve` uses it;
    grading and generation keep answering the user's actual question."""
    failed_query = state.get("search_query") or state["rewritten_query"]
    sections = ", ".join(d["section"] for d in state.get("documents", [])) or "none"
    prompt = REQUERY_PROMPT_TEMPLATE.format(
        question=state["rewritten_query"], failed_query=failed_query, sections=sections
    )
    new_query = _invoke_text(llm, "You write search queries for a policy document search.", prompt)
    new_query = new_query.strip().strip('"')
    return {
        "search_query": new_query or failed_query,
        "requery_count": state.get("requery_count", 0) + 1,
    }


def cannot_answer(state: GraphState) -> dict:
    return {
        "answer": "I don't have enough information in the current policy documents to answer that.",
        "citations": [],
        "invalid_citations": [],
    }


def build_revision_note(previous_answer: str, feedback: list[str]) -> str:
    problems = feedback or [GENERIC_REVISION_PROBLEM]
    return REVISION_INSTRUCTIONS.format(
        previous_answer=previous_answer,
        problems="\n".join(f"- {p}" for p in problems),
    )


def generate(state: GraphState, llm: BaseChatModel) -> dict:
    context_blocks = [_block_from_dict(d) for d in state["graded_documents"]]
    user_prompt = build_user_prompt(state["rewritten_query"], context_blocks)
    # On a retry, `answer` still holds the draft that just failed verification -- show it to
    # the model along with what was wrong, so it revises that draft rather than re-rolling.
    if state.get("retry_count", 0) > 0:
        user_prompt += "\n\n" + build_revision_note(state["answer"], state.get("verifier_feedback", []))
    # Not streamed to the user: this draft may still fail verify_answer. Front ends show only
    # the final, verified answer (see policyguard.orchestration.streaming).
    answer_text = _invoke_text(llm, SYSTEM_PROMPT, user_prompt)

    available = {(b.doc_id, b.section) for b in context_blocks}
    valid, invalid = validate_citations(parse_citations(answer_text), available)

    return {
        "answer": answer_text,
        "citations": [_citation_to_dict(c) for c in valid],
        "invalid_citations": [_citation_to_dict(c) for c in invalid],
        "retry_count": state.get("retry_count", 0) + 1,
    }


def parse_verification(raw_text: str) -> VerificationResult:
    """Fails CLOSED (not grounded, no specific claims) if the verifier's reply can't be parsed --
    see module docstring. A reply that says grounded=true but still lists unsupported claims
    contradicts itself, so it's also treated as not grounded."""
    try:
        result = VerificationResult.model_validate(_extract_json(raw_text))
    except ValidationError:
        return VerificationResult(grounded=False, unsupported_claims=[])
    if result.unsupported_claims:
        result.grounded = False
    return result


def verify_answer(state: GraphState, llm: BaseChatModel) -> dict:
    context_blocks = [_block_from_dict(d) for d in state["graded_documents"]]
    excerpts = "\n\n".join(f"({b.doc_id}, {b.section})\n{b.text}" for b in context_blocks)
    prompt = VERIFY_PROMPT_TEMPLATE.format(excerpts=excerpts, answer=state["answer"])
    raw = _invoke_text(llm, "You are a strict faithfulness checker.", prompt)
    verification = parse_verification(raw)

    # A citation pointing at a (doc_id, section) that wasn't actually retrieved is itself a
    # faithfulness failure, even if the LLM-judged claim content happens to be accurate --
    # so it counts against groundedness and is reported back to `generate` like any other claim.
    feedback = list(verification.unsupported_claims) + [
        f"Cited [source: {c['doc_id']}, {c['section']}], which is not one of the provided excerpts."
        for c in state["invalid_citations"]
    ]
    grounded = verification.grounded and not state["invalid_citations"]

    return {
        "grounded": grounded,
        "verifier_feedback": [] if grounded else feedback,
        "hallucination_score": 1.0 if grounded else 0.0,
        "needs_human_review": (not grounded) and state.get("retry_count", 0) >= MAX_RETRIES,
    }


def route_after_verification(state: GraphState) -> str:
    if state["grounded"]:
        return "end"
    if state["needs_human_review"]:
        return "escalate_to_human"
    # Route key (not a node name): labels the retry edge in the rendered graph diagram.
    return "retry_with_feedback"


def _apply_human_decision(decision: dict) -> dict:
    action = decision.get("action") if isinstance(decision, dict) else None

    if action == "edit":
        return {"answer": decision["answer"], "needs_human_review": False, "human_reviewed": True}
    if action == "reject":
        return {
            "answer": "I don't have enough information in the current policy documents to answer that.",
            "citations": [],
            "invalid_citations": [],
            "needs_human_review": False,
            "human_reviewed": True,
        }
    # default / "approve": keep the unverified draft answer as-is, but mark it as human-approved.
    return {"needs_human_review": False, "human_reviewed": True}


def escalate_to_human(state: GraphState) -> dict:
    """Pauses the graph (via LangGraph's interrupt) until a human approves, edits, or rejects
    the draft answer. Requires the graph to be compiled with a checkpointer -- resume with
    ``app.invoke(Command(resume={"action": "approve" | "edit" | "reject", ...}), config)``.
    """
    decision = interrupt(
        {
            "question": state["question"],
            "draft_answer": state["answer"],
            "invalid_citations": state["invalid_citations"],
            # Why the draft failed, so the reviewer doesn't have to re-check it from scratch.
            "verifier_feedback": state.get("verifier_feedback", []),
            "retry_count": state["retry_count"],
        }
    )
    return _apply_human_decision(decision)
