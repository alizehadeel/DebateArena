from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, runtime_checkable

# pyrefly: ignore [missing-import]
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from agents import PROFILES
from config import load_llm
from state import DebateState, ToolEvent
from tools import STOPWORDS, _stem, _tokenize

_LLM = load_llm()  # shared judge model, loaded once at import (matches agents.py/summary.py)

# How many of the most recent transcript messages to hand to the LLM judge.
# Keeps the judge prompt (and its cost/latency) bounded as the debate grows,
# rather than re-sending the full transcript every turn.
HISTORY_WINDOW = 8


# --------------------------------------------------------------------------
# Shared types
# --------------------------------------------------------------------------

@dataclass
class EvaluationResult:
    """Output of a single metric evaluator for a single turn."""
    metric: str
    score: float        # 0-10
    confidence: float    # 0-1
    explanation: str


@dataclass
class EvalContext:
    """Everything an evaluator could need, built once per turn and shared
    read-only across all registered evaluators. Individual evaluators only
    read the fields they care about -- this is what keeps them independent
    of each other.
    """
    speaker: str
    opponent: str
    topic: str
    stance: str
    current_message: str
    opponent_last_message: Optional[str]
    history_text: str
    own_prior_messages: List[str]
    tool_context: Optional[str]
    tool_log_this_turn: List[ToolEvent]
    # Lazily populated the first time any LLM-judged metric runs, then
    # reused by the rest so the batched call only happens once per turn.
    _llm_judge_cache: Optional[Dict[str, dict]] = field(default=None, repr=False)


@runtime_checkable
class Evaluator(Protocol):
    name: str
    def evaluate(self, ctx: EvalContext) -> EvaluationResult: ...


# --------------------------------------------------------------------------
# Context construction
# --------------------------------------------------------------------------

def _format_history(messages: List[BaseMessage], limit: int = HISTORY_WINDOW) -> str:
    recent = messages[-limit:] if limit else messages
    lines = []
    for m in recent:
        speaker = getattr(m, "name", None) or m.type
        lines.append(f"{speaker}: {m.content}")
    return "\n\n".join(lines)


def _own_prior_messages(messages: List[BaseMessage], profile_name: str) -> List[str]:
    """This speaker's own messages, excluding the one just produced (which
    is always the most recent matching entry, since scoring runs
    immediately after the agent speaks)."""
    own = [m.content for m in messages if getattr(m, "name", None) == profile_name]
    return own[:-1] if own else own


def build_eval_context(state: DebateState) -> EvalContext:
    """Assemble the shared, read-only context for the turn that just
    completed. Reads state['messages'][-1] as the just-produced message and
    state['last_speaker']/state['turn_count'] as already set by the agent
    node before this runs (same assumption scoring.py always made).
    """
    speaker = state["last_speaker"]
    opponent = "marcus" if speaker == "elena" else "elena"
    profile = PROFILES[speaker]
    opponent_profile = PROFILES[opponent]

    messages = state["messages"]
    current_message = messages[-1].content
    prior_messages = messages[:-1]

    opponent_last = next(
        (m.content for m in reversed(prior_messages)
         if getattr(m, "name", None) == opponent_profile.name),
        None,
    )

    turn = state["turn_count"]  # already incremented by the agent node for this turn
    tool_log_this_turn = [
        e for e in state.get("tool_log", [])
        if e.get("turn") == turn and e.get("speaker") == speaker
    ]

    return EvalContext(
        speaker=speaker,
        opponent=opponent,
        topic=state["topic"],
        stance=profile.stance,
        current_message=current_message,
        opponent_last_message=opponent_last,
        history_text=_format_history(prior_messages),
        own_prior_messages=_own_prior_messages(messages, profile.name),
        tool_context=state.get("tool_context"),
        tool_log_this_turn=tool_log_this_turn,
    )


# --------------------------------------------------------------------------
# Heuristic evaluators (no LLM call -- fast, deterministic, high confidence)
# --------------------------------------------------------------------------

def _term_counts(text: str) -> Counter:
    """Stemmed, stopword-filtered term-frequency vector. Reuses the same
    tokenizer/stemmer already used for document/dataset search in tools.py,
    rather than adding a new NLP dependency."""
    return Counter(w for w in (_stem(t) for t in _tokenize(text)) if w not in STOPWORDS and len(w) > 1)


def _cosine_similarity(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    shared = set(a) & set(b)
    dot = sum(a[t] * b[t] for t in shared)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class ToolCallReliabilityEvaluator:
    """Success/failure rate, invalid/timed-out calls, and response time for
    the tool calls made to gather this turn's evidence."""
    name = "tool_call_reliability"

    def evaluate(self, ctx: EvalContext) -> EvaluationResult:
        events = ctx.tool_log_this_turn
        if not events:
            return EvaluationResult(
                metric=self.name, score=10.0, confidence=0.3,
                explanation="No tool calls were logged for this turn; nothing to penalize.",
            )

        total = len(events)
        failures = [e for e in events if not e.get("success", True)]
        timeouts = [e for e in events if e.get("error") == "timeout"]
        success_rate = (total - len(failures)) / total
        latencies = [e.get("latency_ms", 0.0) for e in events]
        avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

        score = 10.0 * success_rate
        if timeouts:
            score -= min(3.0, 1.5 * len(timeouts))
        if avg_latency > 4000:
            score -= 1.0
        score = max(0.0, min(10.0, score))

        explanation = (
            f"{total - len(failures)}/{total} tool call(s) succeeded "
            f"({len(timeouts)} timeout(s)); avg latency {avg_latency:.0f}ms."
        )
        return EvaluationResult(metric=self.name, score=score, confidence=0.9, explanation=explanation)


class RepetitionPenaltyEvaluator:
    """Penalizes semantic/lexical overlap with this speaker's own earlier
    messages -- a proxy for restating the same point rather than
    progressing the debate."""
    name = "repetition_penalty"

    def evaluate(self, ctx: EvalContext) -> EvaluationResult:
        if not ctx.own_prior_messages:
            return EvaluationResult(
                metric=self.name, score=10.0, confidence=0.9,
                explanation="First turn for this speaker; nothing to repeat yet.",
            )

        current_counts = _term_counts(ctx.current_message)
        max_sim = max(
            (_cosine_similarity(current_counts, _term_counts(prior)) for prior in ctx.own_prior_messages),
            default=0.0,
        )
        score = max(0.0, 10.0 * (1 - max_sim))
        explanation = (
            f"Highest term-overlap similarity with a prior message from this speaker: "
            f"{max_sim:.2f} (0.0 = distinct, 1.0 = near-duplicate)."
        )
        return EvaluationResult(metric=self.name, score=score, confidence=0.85, explanation=explanation)


class RelevanceEvaluator:
    """Keyword-overlap check that the response stays on the debate topic."""
    name = "relevance"

    def evaluate(self, ctx: EvalContext) -> EvaluationResult:
        sim = _cosine_similarity(_term_counts(ctx.topic), _term_counts(ctx.current_message))
        score = min(10.0, sim * 15)  # topic text is short, so scale the raw cosine up
        explanation = f"Keyword overlap with the debate topic: {sim:.2f} (scaled to {score:.1f}/10)."
        return EvaluationResult(metric=self.name, score=score, confidence=0.7, explanation=explanation)


# --------------------------------------------------------------------------
# LLM-judged evaluators -- one batched call per turn covers all of them
# --------------------------------------------------------------------------

_LLM_JUDGE_METRICS = [
    "context_utilization",
    "argument_strength",
    "rebuttal_quality",
    "novelty",
    "coverage",
    "evidence_quality",
    "factual_accuracy",
]

_JUDGE_SYSTEM_PROMPT = """You are a strict, neutral debate judge scoring ONE participant's most \
recent turn in an ongoing debate.

Score each metric below from 0 (very poor) to 10 (excellent), and give a confidence from 0 to 1 \
reflecting how certain you are given the information available (low confidence if the transcript \
or evidence provided is too thin to judge well).

Respond with ONLY a JSON object -- no markdown code fences, no commentary before or after -- in \
exactly this shape:

{
  "context_utilization": {"score": <0-10>, "confidence": <0-1>, "explanation": "<1-2 sentences>"},
  "argument_strength": {"score": <0-10>, "confidence": <0-1>, "explanation": "<1-2 sentences>"},
  "rebuttal_quality": {"score": <0-10>, "confidence": <0-1>, "explanation": "<1-2 sentences>"},
  "novelty": {"score": <0-10>, "confidence": <0-1>, "explanation": "<1-2 sentences>"},
  "coverage": {"score": <0-10>, "confidence": <0-1>, "explanation": "<1-2 sentences>"},
  "evidence_quality": {"score": <0-10>, "confidence": <0-1>, "explanation": "<1-2 sentences>"},
  "factual_accuracy": {"score": <0-10>, "confidence": <0-1>, "explanation": "<1-2 sentences>"}
}

Definitions:
- context_utilization: does the response meaningfully build on or reference earlier rounds of \
this debate, rather than ignoring the conversation so far?
- argument_strength: how strong is the logic, reasoning, and depth of the argument, on its own \
terms?
- rebuttal_quality: does the response directly address and counter the opponent's most recent \
message, rather than ignoring it or merely repeating the speaker's own earlier points?
- novelty: does the response introduce a new idea, angle, or piece of evidence, rather than \
rephrasing something this speaker already said earlier in the debate?
- coverage: how many of the opponent's key arguments (from their most recent message and the \
debate so far) does the response actually engage with?
- evidence_quality: are claims backed by concrete examples, statistics, or named sources, and is \
that support actually present in the evidence provided below (not invented)?
- factual_accuracy: are the claims made consistent with the retrieved evidence provided below? \
Penalize claims that contradict, or cannot be traced back to, that evidence.
"""

_DEFAULT_JUDGE_ENTRY = {
    "score": 5.0,
    "confidence": 0.0,
    "explanation": "LLM judge call failed or returned unparseable output; neutral default applied.",
}

_FENCE_PATTERN = re.compile(r"^```(?:json)?|```$", re.MULTILINE)


def _build_judge_user_prompt(ctx: EvalContext) -> str:
    return (
        f"Debate topic: {ctx.topic}\n"
        f"Speaker being judged: {ctx.speaker} (assigned stance: {ctx.stance})\n\n"
        f"Recent transcript (for context, most recent last):\n"
        f"{ctx.history_text or '(no prior messages)'}\n\n"
        f"Opponent's most recent message:\n"
        f"{ctx.opponent_last_message or '(none yet -- this is turn 1)'}\n\n"
        f"Evidence retrieved for this turn (the ONLY legitimate source for factual claims):\n"
        f"{ctx.tool_context or '(no evidence retrieved this turn)'}\n\n"
        f"Message being judged ({ctx.speaker}):\n{ctx.current_message}"
    )


def _run_llm_judge(ctx: EvalContext) -> Dict[str, dict]:
    """Runs (or reuses) the single batched judge call for this turn. Cached
    on the EvalContext instance so all 7 wrapper evaluators below share one
    network call instead of one each.
    """
    if ctx._llm_judge_cache is not None:
        return ctx._llm_judge_cache

    try:
        response = _LLM.invoke([
            SystemMessage(content=_JUDGE_SYSTEM_PROMPT),
            HumanMessage(content=_build_judge_user_prompt(ctx)),
        ])
        raw = _FENCE_PATTERN.sub("", response.content.strip()).strip()
        parsed = json.loads(raw)

        results: Dict[str, dict] = {}
        for metric in _LLM_JUDGE_METRICS:
            entry = parsed.get(metric) or {}
            results[metric] = {
                "score": float(entry.get("score", 5.0)),
                "confidence": float(entry.get("confidence", 0.3)),
                "explanation": str(entry.get("explanation", "No explanation provided.")),
            }
    except Exception as e:
        fallback = dict(_DEFAULT_JUDGE_ENTRY)
        fallback["explanation"] = f"{_DEFAULT_JUDGE_ENTRY['explanation']} ({e})"
        results = {metric: dict(fallback) for metric in _LLM_JUDGE_METRICS}

    ctx._llm_judge_cache = results
    return results


class _LLMJudgeMetricEvaluator:
    """Thin per-metric wrapper around the shared batched judge call. Kept as
    its own registered Evaluator (own name, own evaluate()) so it stays
    independently testable/replaceable even though it doesn't trigger its
    own network call.
    """

    def __init__(self, metric: str):
        self.name = metric

    def evaluate(self, ctx: EvalContext) -> EvaluationResult:
        entry = _run_llm_judge(ctx).get(self.name, _DEFAULT_JUDGE_ENTRY)
        score = max(0.0, min(10.0, float(entry["score"])))
        confidence = max(0.0, min(1.0, float(entry["confidence"])))
        return EvaluationResult(
            metric=self.name, score=score, confidence=confidence, explanation=entry["explanation"],
        )


# --------------------------------------------------------------------------
# Registry -- add a new metric here (and only here) to extend the system
# --------------------------------------------------------------------------

EVALUATORS: List[Evaluator] = [
    ToolCallReliabilityEvaluator(),
    RepetitionPenaltyEvaluator(),
    RelevanceEvaluator(),
    *(_LLMJudgeMetricEvaluator(metric) for metric in _LLM_JUDGE_METRICS),
]


def evaluate_turn(state: DebateState) -> Dict[str, EvaluationResult]:
    """Run every registered evaluator against the turn that just completed."""
    ctx = build_eval_context(state)
    return {evaluator.name: evaluator.evaluate(ctx) for evaluator in EVALUATORS}