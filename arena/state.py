from __future__ import annotations

import operator
from typing import Annotated, List, Literal, Optional, Dict

# pyrefly: ignore [missing-import]
from langchain_core.messages import BaseMessage
from typing_extensions import TypedDict


class ToolEvent(TypedDict):
    """One record of a tool being invoked during tool-gathering.

    Attributes:
        turn: turn_count at the moment the tool was invoked.
        speaker: Which agent this tool call was gathering evidence for.
        query: The derived query string passed to the tool.
        tool: Name of the tool invoked (e.g. "search_documents").
        result: The tool's result, stringified for a uniform log.
        success: Whether the call completed without raising and without
            the tool reporting its own failure (e.g. "Web search failed:").
        latency_ms: Wall-clock time the call took, in milliseconds.
        error: Short error label ("exception", "timeout",
            "tool_reported_failure") when success is False, else None.
    """

    turn: int
    speaker: Literal["elena", "marcus"]
    query: str
    tool: str
    result: str
    success: bool
    latency_ms: float
    error: Optional[str]


class DebateState(TypedDict):
    """State passed between nodes in the Phase 4 debate graph.

    Attributes:
        messages: Full message history of the debate so far. New messages
            returned by a node are appended (not overwritten) thanks to the
            operator.add reducer.
        topic: The debate topic, fixed for the whole run.
        current_speaker: Which agent should speak next ("elena" or "marcus").
        last_speaker: Which agent spoke most recently, or None before the
            first turn.
        turn_count: Number of completed agent turns so far.
        max_turns: Total number of turns the debate should run for before
            the router sends the graph to END.
        tool_context: Summary of the current speaker's latest tool results,
            injected into their prompt, then cleared after they speak.
        pending_interrupt: The human moderator's raw input this cycle, if any.
        human_target: Which agent the human directed their input at, if named.
        exit_requested: Set once the human asks to end the debate early;
            checked by route_after_moderator to short-circuit to summary.
        tool_log: Append-only history of every tool call made across the
            whole debate (both agents, all turns), for audit/debugging and
            a future "tool usage" UI panel. Uses operator.add so each node's
            returned events accumulate rather than overwrite.
        scores: Running cumulative score per speaker (elena/marcus -> total).
        last_turn_score: Breakdown of the most recently scored turn, used by
            the UI to show per-turn feedback rather than the running total.
        finished: Set once the graph has reached summary/END. Read by
            streamlit_app.py to stop rendering "next turn" controls.
    """

    messages: Annotated[list[BaseMessage], operator.add]
    topic: str
    current_speaker: Literal["elena", "marcus"]
    last_speaker: Optional[Literal["elena", "marcus"]]
    turn_count: int
    max_turns: int
    tool_context: Optional[str]
    pending_interrupt: Optional[str]   # the human's raw input this cycle, if any
    human_target: Optional[Literal["elena", "marcus"]]  # if the human named an agent
    exit_requested: bool
    tool_log: Annotated[List[ToolEvent], operator.add]
    scores: Optional[Dict[str, int]]
    last_turn_score: Optional[Dict[str, object]]
    finished: bool
    web_context: Optional[Dict[Literal["elena", "marcus"], str]]
    grounding_scores: Optional[Dict[str, dict]]
    evaluation_results: Optional[Dict[str, object]]