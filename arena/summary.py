from __future__ import annotations

from typing import List

# pyrefly: ignore [missing-import]
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage, BaseMessage

from config import load_llm
from state import DebateState

_LLM = load_llm()  # loaded once at import time, matching agents.py's pattern

_SUMMARY_SYSTEM_PROMPT = (
    "You are a neutral debate moderator. You will be shown a full debate "
    "transcript between two participants, Elena Romano and Marcus Chen. "
    "Write a short, neutral summary of the debate as exactly 3 bullet "
    "points, each 1-2 sentences. Do not take a side, do not declare a "
    "winner, and do not invent any facts not present in the transcript. "
    "Focus on: (1) the core disagreement, (2) the strongest point each "
    "side made, (3) any point of partial agreement, if one exists."
)


def _build_transcript_text(messages: List[BaseMessage]) -> str:
    lines = []
    for m in messages:
        speaker = getattr(m, "name", None) or m.type
        lines.append(f"{speaker}: {m.content}")
    return "\n\n".join(lines)


def _fallback_summary(state: DebateState) -> str:
    """Deterministic fallback if the LLM summary call fails or returns
    something unusable -- the debate should never end with no recap."""
    scores = state.get("scores", {})
    return (
        "- The debate covered the assigned topic with both participants "
        "presenting evidence-based arguments.\n"
        "- Elena Romano argued in favor of binding regulation; Marcus Chen "
        "argued for a lighter-touch approach.\n"
        f"- Final momentum scores: {scores}"
    )


def _format_scoreboard(state: DebateState) -> str:
    scores = state.get("scores") or {}
    if not scores:
        return "No scores were recorded."

    lines = [f"{speaker}: {total}" for speaker, total in scores.items()]
    top_score = max(scores.values())
    leaders = [s for s, v in scores.items() if v == top_score]

    if len(leaders) > 1:
        result_line = f"Result: tie at {top_score} points ({', '.join(leaders)})"
    else:
        result_line = f"Result: {leaders[0]} wins with {top_score} points"

    return "\n".join(lines) + "\n\n" + result_line


def _format_grounding(state: DebateState) -> str:
    grounding = state.get("grounding_scores")
    if not grounding:
        from grounding import compute_grounding_scores
        grounding = compute_grounding_scores(state)
        state["grounding_scores"] = grounding

    if not grounding:
        return "No grounding scores were computed."
    lines = []
    for speaker, result in grounding.items():
        lines.append(
            f"{speaker}: cosine similarity = {result['cosine_similarity']:.3f} "
            f"(grounding score {result['grounding_score_10']}/10) "
            f"vs. {result['reference_document']} "
            f"[{result['debate_word_count']} words spoken]"
        )
    return "\n".join(lines)

def summary_node(state: DebateState) -> dict:
    """LangGraph node: produce a neutral summary of the debate plus the
    final scoreboard, appended as the last message in the transcript.
    Runs once, after the moderator routes to end the debate.
    """
    transcript_text = _build_transcript_text(state["messages"])

    try:
        response = _LLM.invoke([
            SystemMessage(content=_SUMMARY_SYSTEM_PROMPT),
            HumanMessage(content=transcript_text),
        ])
        summary_text = response.content.strip()
        if not summary_text:
            raise ValueError("empty summary response")
    except Exception:
        summary_text = _fallback_summary(state)

    scoreboard_text = _format_scoreboard(state)
    grounding_text = _format_grounding(state)   # new

    final_text = (
        f"DEBATE SUMMARY\n\n{summary_text}\n\n"
        f"FINAL SCOREBOARD\n{scoreboard_text}\n\n"
        f"GROUNDING (full transcript vs. reference document)\n{grounding_text}"   # new
    )

    return {
        "messages": [AIMessage(content=final_text, name="Moderator Summary")],
    }

