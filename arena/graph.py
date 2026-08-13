from __future__ import annotations

import time
from typing import List

# pyrefly: ignore [missing-import]
from langgraph.graph import StateGraph, END

from state import DebateState, ToolEvent
from agents import elena_node, marcus_node
from moderator import moderator_node
from scoring import score_node
from summary import summary_node
from tools import search_documents, query_dataset
from grounding import grounding_node

# Tool functions in this codebase catch their own exceptions and return a
# descriptive string instead of raising (see tools.py's web_search/
# execute_math). To detect those "soft" failures for the reliability
# evaluator -- not just hard exceptions -- we also scan the result text for
# each tool's own known failure phrasing.
_FAILURE_MARKERS = (
    "web search failed", "web search unavailable", "math error",
)


def _looks_like_failure(result: object) -> bool:
    text = str(result).lower()
    return any(marker in text for marker in _FAILURE_MARKERS)


def _invoke_tool(tool_fn, payload: dict) -> tuple:
    """Invoke a LangChain tool, capturing success/failure and latency for
    the tool_log. Returns (result, meta) where meta has the success/
    latency_ms/error fields a ToolEvent needs.

    Note: this does not enforce a hard client-side timeout -- "timeout" is
    only detected when the underlying call raises an exception whose
    message mentions it (e.g. a network client's own timeout error).
    """
    start = time.monotonic()
    try:
        result = tool_fn.invoke(payload)
    except Exception as e:
        latency_ms = (time.monotonic() - start) * 1000
        error_label = "timeout" if "timeout" in str(e).lower() else "exception"
        return f"Tool call raised an exception: {e}", {
            "success": False, "latency_ms": round(latency_ms, 1), "error": error_label,
        }

    latency_ms = (time.monotonic() - start) * 1000
    if _looks_like_failure(result):
        return result, {"success": False, "latency_ms": round(latency_ms, 1), "error": "tool_reported_failure"}
    return result, {"success": True, "latency_ms": round(latency_ms, 1), "error": None}


def _derive_query(state: DebateState) -> str:
    """What should this turn's tools search for? Use the most recent
    message's content if one exists (so tools ground a *rebuttal*), else
    fall back to the debate topic (turn 1, nothing to rebut yet)."""
    messages = state["messages"]
    if messages:
        return messages[-1].content
    return state["topic"]


def _format_dataset_result(result: dict) -> str:
    """query_dataset returns structured data (kept structured deliberately,
    since the scoring node inspects tool_context for evidence overlap).
    Renders it as plain text for the prompt using the record's real
    source name, never its internal metric slug -- avoids the model
    echoing back raw identifiers like 'nist_framework_adoption'.
    """
    matches = result.get("matches", [])
    if not matches:
        suggestions = result.get("suggestions")
        if suggestions:
            return f"No direct dataset match. Related metrics available: {', '.join(suggestions)}"
        return result.get("message", "No dataset match found.")

    lines = []
    for m in matches:
        source = m.get("source", "an internal analysis")
        note = m.get("note", "")
        lines.append(f"- {note} (Source: {source})")
    return "\n".join(lines)

from tools import search_documents, query_dataset, web_search

# Two Tavily calls per side: one broad topic query, one stance-specific
# angle query, concatenated. search_depth="basic" is cheap enough that
# bumping max_results here (vs. the 2-3 used for local tools) is worth it,
# since this only runs ONCE per debate, not once per turn.
WEB_RESEARCH_MAX_RESULTS = 6
SEARCH_ANGLES = {
    "elena": "regulation benefits safety oversight evidence",
    "marcus": "regulation risks costs innovation slowdown",
}


def web_research_node(state: DebateState) -> dict:
    """One-time node: runs once before the debate starts. Does a broad +
    stance-specific web search for EACH side up front, so per-turn tool
    nodes don't need to hit Tavily every single turn -- just look up
    their side's pre-fetched results.
    """
    topic = state["topic"]
    web_context: dict = {}
    tool_log: List[ToolEvent] = []

    for speaker, angle in SEARCH_ANGLES.items():
        angled_query = f"{topic} {angle}"

        broad, broad_meta = _invoke_tool(web_search, {"query": topic, "max_results": WEB_RESEARCH_MAX_RESULTS})
        angled, angled_meta = _invoke_tool(web_search, {
            "query": angled_query,
            "max_results": WEB_RESEARCH_MAX_RESULTS,
        })
        web_context[speaker] = f"{broad}\n\n{angled}"

        tool_log.append({
            "turn": 0,  # pre-debate research, before turn 1 exists
            "speaker": speaker,
            "query": topic,
            "tool": "web_search",
            "result": str(broad),
            **broad_meta,
        })
        tool_log.append({
            "turn": 0,
            "speaker": speaker,
            "query": angled_query,
            "tool": "web_search",
            "result": str(angled),
            **angled_meta,
        })

    return {"web_context": web_context, "tool_log": tool_log}


def _fetch_tool_context(state: DebateState) -> dict:
    query = _derive_query(state)
    speaker = state["current_speaker"]
    turn = state["turn_count"] + 1  # the turn this evidence is being gathered for

    doc_result, doc_meta = _invoke_tool(search_documents, {"query": query, "max_results": 2})
    stat_result, stat_meta = _invoke_tool(query_dataset, {"query": query})

    web_result = (state.get("web_context") or {}).get(
        speaker, "No web research available."
    )

    context = (
        f"Document search results:\n{doc_result}\n\n"
        f"Dataset lookup results:\n{_format_dataset_result(stat_result)}\n\n"
        f"Web research (pre-fetched for your side):\n{web_result}"
    )

    tool_log: List[ToolEvent] = [
        {
            "turn": turn,
            "speaker": speaker,
            "query": query,
            "tool": "search_documents",
            "result": str(doc_result),
            **doc_meta,
        },
        {
            "turn": turn,
            "speaker": speaker,
            "query": query,
            "tool": "query_dataset",
            "result": str(stat_result),
            **stat_meta,
        },
    ]

    return {"tool_context": context, "tool_log": tool_log}


def elena_tools_node(state: DebateState) -> dict:
    return _fetch_tool_context(state)


def marcus_tools_node(state: DebateState) -> dict:
    return _fetch_tool_context(state)


def route_entry(state: DebateState) -> str:
    """Which tool node should run first, based on who speaks first."""
    return "elena_tools" if state["current_speaker"] == "elena" else "marcus_tools"

def route_after_moderator(state: DebateState) -> str:
    if state.get("exit_requested"):
        return "grounding"          # was "summary"

    target = state.get("human_target")
    if target:
        return "elena_tools" if target == "elena" else "marcus_tools"

    if state["turn_count"] >= state["max_turns"]:
        return "grounding"          # was "summary"

    return "elena_tools" if state["current_speaker"] == "elena" else "marcus_tools"

def build_graph():
    graph = StateGraph(DebateState)

    graph.add_node("web_research", web_research_node)
    graph.add_node("elena_tools", elena_tools_node)
    graph.add_node("elena", elena_node)
    graph.add_node("marcus_tools", marcus_tools_node)
    graph.add_node("marcus", marcus_node)
    graph.add_node("score", score_node)
    graph.add_node("moderator", moderator_node)
    graph.add_node("summary", summary_node)
    graph.add_node("grounding", grounding_node)

    graph.set_entry_point("web_research")
    graph.add_conditional_edges(
        "web_research", route_entry,
        {"elena_tools": "elena_tools", "marcus_tools": "marcus_tools"},
    )

    graph.add_edge("elena_tools", "elena")
    graph.add_edge("marcus_tools", "marcus")
    graph.add_edge("elena", "score")
    graph.add_edge("marcus", "score")
    graph.add_edge("score", "moderator")


    graph.add_conditional_edges(
    "moderator", route_after_moderator,
    {"elena_tools": "elena_tools", "marcus_tools": "marcus_tools", "grounding": "grounding"},
    )
    graph.add_edge("grounding", "summary")   # new
    graph.add_edge("summary", END)

    return graph.compile()