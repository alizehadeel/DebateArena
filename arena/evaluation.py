from __future__ import annotations

import json
import math
import re
from typing import Dict, List, Optional

# pyrefly: ignore [missing-import]
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from agents import PROFILES
from config import load_llm
from state import DebateState, ToolEvent

_LLM = load_llm()


def _get_speaker_messages(messages: List[BaseMessage], speaker: str) -> List[str]:
    profile_name = PROFILES[speaker].name
    return [m.content for m in messages if getattr(m, "name", None) == profile_name]


def _get_speaker_turn_messages(messages: List[BaseMessage], speaker: str) -> List[dict]:
    profile_name = PROFILES[speaker].name
    result = []
    turn_idx = 1
    for m in messages:
        if getattr(m, "name", None) == profile_name:
            metadata = getattr(m, "response_metadata", {}) or {}
            result.append({
                "turn": metadata.get("turn", turn_idx),
                "content": m.content,
                "latency_ms": metadata.get("latency_ms"),
            })
            turn_idx += 1
    return result


def _split_sentences(text: str) -> List[str]:
    raw_sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in raw_sentences if s.strip()]


# --------------------------------------------------------------------------
# 1. Rebuttal Completeness
# --------------------------------------------------------------------------

def evaluate_rebuttal_completeness(state: DebateState, speaker: str) -> dict:
    """% of the opponent's distinct claims that ever got addressed across
    the whole debate, vs. dropped entirely.
    """
    opponent = "marcus" if speaker == "elena" else "elena"
    speaker_name = PROFILES[speaker].name
    opponent_name = PROFILES[opponent].name

    speaker_text = "\n\n".join(_get_speaker_messages(state["messages"], speaker))
    opponent_text = "\n\n".join(_get_speaker_messages(state["messages"], opponent))

    if not speaker_text.strip() or not opponent_text.strip():
        return {
            "score_10": 0.0,
            "completion_rate_pct": 0.0,
            "total_opponent_claims": 0,
            "addressed_claims_count": 0,
            "dropped_claims_count": 0,
            "addressed_claims": [],
            "dropped_claims": [],
            "explanation": "Insufficient transcript data for both participants.",
        }

    prompt = (
        f"You are an expert debate judge analyzing rebuttal completeness.\n"
        f"Opponent ({opponent_name}) transcript:\n{opponent_text}\n\n"
        f"Speaker ({speaker_name}) transcript:\n{speaker_text}\n\n"
        f"Instructions:\n"
        f"1. Identify the distinct arguments/claims made by {opponent_name} across their turns.\n"
        f"2. For each claim, check if {speaker_name} addressed/rebutted it anywhere in their turns.\n"
        f"3. Return ONLY a valid JSON object formatted as:\n"
        f"{{\n"
        f'  "total_opponent_claims": <int>,\n'
        f'  "addressed_claims": [<string list of claims addressed>],\n'
        f'  "dropped_claims": [<string list of claims dropped/ignored>],\n'
        f'  "explanation": "<short text explanation>"\n'
        f"}}\n"
    )

    try:
        response = _LLM.invoke([
            SystemMessage(content="You analyze debate transcripts and output JSON only."),
            HumanMessage(content=prompt),
        ])
        content = response.content.strip()
        if content.startswith("```json"):
            content = content[7:].rstrip("`").strip()
        elif content.startswith("```"):
            content = content[3:].rstrip("`").strip()

        data = json.loads(content)
        addressed = data.get("addressed_claims", [])
        dropped = data.get("dropped_claims", [])
        total = data.get("total_opponent_claims", len(addressed) + len(dropped))

        addressed_count = len(addressed)
        dropped_count = len(dropped)
        total_count = max(total, addressed_count + dropped_count)

        rate = (addressed_count / total_count * 100) if total_count > 0 else 0.0
        score = round(rate / 10.0, 2)

        return {
            "score_10": score,
            "completion_rate_pct": round(rate, 1),
            "total_opponent_claims": total_count,
            "addressed_claims_count": addressed_count,
            "dropped_claims_count": dropped_count,
            "addressed_claims": addressed,
            "dropped_claims": dropped,
            "explanation": data.get("explanation", f"{speaker_name} addressed {addressed_count}/{total_count} opponent claims."),
        }
    except Exception as e:
        return {
            "score_10": 5.0,
            "completion_rate_pct": 50.0,
            "total_opponent_claims": 0,
            "addressed_claims_count": 0,
            "dropped_claims_count": 0,
            "addressed_claims": [],
            "dropped_claims": [],
            "explanation": f"Evaluation fallback due to parsing error: {e}",
        }


# --------------------------------------------------------------------------
# 2. Aggregate Tool Failure Rate
# --------------------------------------------------------------------------

def evaluate_tool_performance(state: DebateState) -> dict:
    """Success / timeout / exception rate per tool, summed across all turns;
    flags consistently flaky tools.
    """
    tool_log: List[ToolEvent] = state.get("tool_log", [])
    if not tool_log:
        return {
            "aggregate_failure_rate_pct": 0.0,
            "total_calls": 0,
            "overall_success_count": 0,
            "overall_failure_count": 0,
            "by_tool": {},
            "flaky_tools": [],
            "explanation": "No tools were invoked during the debate.",
        }

    by_tool: Dict[str, dict] = {}
    total_calls = len(tool_log)
    total_failures = 0

    for event in tool_log:
        t_name = event.get("tool", "unknown")
        if t_name not in by_tool:
            by_tool[t_name] = {
                "total_calls": 0,
                "successes": 0,
                "failures": 0,
                "timeouts": 0,
                "exceptions": 0,
                "failure_rate_pct": 0.0,
                "avg_latency_ms": 0.0,
                "_latencies": [],
            }

        stats = by_tool[t_name]
        stats["total_calls"] += 1
        latency = event.get("latency_ms", 0.0)
        stats["_latencies"].append(latency)

        success = event.get("success", True)
        err = event.get("error")

        if success:
            stats["successes"] += 1
        else:
            stats["failures"] += 1
            total_failures += 1
            if err == "timeout":
                stats["timeouts"] += 1
            else:
                stats["exceptions"] += 1

    flaky_tools = []
    for t_name, stats in by_tool.items():
        calls = stats["total_calls"]
        fails = stats["failures"]
        fail_rate = (fails / calls * 100) if calls > 0 else 0.0
        stats["failure_rate_pct"] = round(fail_rate, 1)
        lats = stats["_latencies"]
        stats["avg_latency_ms"] = round(sum(lats) / len(lats), 1) if lats else 0.0
        del stats["_latencies"]

        if fail_rate >= 20.0:
            flaky_tools.append(t_name)

    overall_fail_rate = (total_failures / total_calls * 100) if total_calls > 0 else 0.0

    return {
        "aggregate_failure_rate_pct": round(overall_fail_rate, 1),
        "total_calls": total_calls,
        "overall_success_count": total_calls - total_failures,
        "overall_failure_count": total_failures,
        "by_tool": by_tool,
        "flaky_tools": flaky_tools,
        "explanation": f"{total_failures}/{total_calls} tool calls failed ({overall_fail_rate:.1f}% failure rate)." +
                       (f" Flaky tools: {', '.join(flaky_tools)}." if flaky_tools else " All tools performed reliably."),
    }


# --------------------------------------------------------------------------
# 3. Evidence Utilization Rate
# --------------------------------------------------------------------------

def evaluate_evidence_utilization(state: DebateState, speaker: str) -> dict:
    """Of everything retrieved into tool_context across the debate, how much
    actually shows up (paraphrased/quoted) in the agent's messages.
    """
    speaker_name = PROFILES[speaker].name
    speaker_msgs = _get_speaker_messages(state["messages"], speaker)
    speaker_text = "\n\n".join(speaker_msgs)

    tool_log: List[ToolEvent] = state.get("tool_log", [])
    speaker_tools = [e for e in tool_log if e.get("speaker") == speaker]

    retrieved_texts = [e.get("result", "") for e in speaker_tools]
    web_res = state.get("web_context", {}).get(speaker, "")
    if web_res:
        retrieved_texts.append(web_res)

    combined_retrieved = "\n\n".join([t for t in retrieved_texts if t.strip()])

    if not combined_retrieved.strip():
        return {
            "score_10": 10.0,
            "utilization_rate_pct": 100.0,
            "retrieved_facts_count": 0,
            "utilized_facts_count": 0,
            "explanation": f"No retrieved evidence was provided to {speaker_name}.",
        }

    prompt = (
        f"You are an evidence utilization evaluator.\n"
        f"Retrieved Evidence provided to {speaker_name}:\n{combined_retrieved[:3000]}\n\n"
        f"Spoken Messages by {speaker_name}:\n{speaker_text}\n\n"
        f"Instructions:\n"
        f"1. Identify the key facts, statistics, or findings present in the retrieved evidence.\n"
        f"2. Determine which of those key facts {speaker_name} actually cited or paraphrased in their spoken messages.\n"
        f"3. Return ONLY a valid JSON object formatted as:\n"
        f"{{\n"
        f'  "retrieved_facts_count": <int>,\n'
        f'  "utilized_facts_count": <int>,\n'
        f'  "utilized_facts": [<string list>],\n'
        f'  "ignored_facts": [<string list>],\n'
        f'  "explanation": "<short text explanation>"\n'
        f"}}\n"
    )

    try:
        response = _LLM.invoke([
            SystemMessage(content="You evaluate evidence utilization and output JSON only."),
            HumanMessage(content=prompt),
        ])
        content = response.content.strip()
        if content.startswith("```json"):
            content = content[7:].rstrip("`").strip()
        elif content.startswith("```"):
            content = content[3:].rstrip("`").strip()

        data = json.loads(content)
        retrieved_cnt = data.get("retrieved_facts_count", 0)
        utilized_cnt = data.get("utilized_facts_count", 0)

        if retrieved_cnt == 0:
            rate = 100.0
        else:
            rate = min(100.0, (utilized_cnt / retrieved_cnt) * 100)

        score = round(rate / 10.0, 2)

        return {
            "score_10": score,
            "utilization_rate_pct": round(rate, 1),
            "retrieved_facts_count": retrieved_cnt,
            "utilized_facts_count": utilized_cnt,
            "utilized_facts": data.get("utilized_facts", []),
            "ignored_facts": data.get("ignored_facts", []),
            "explanation": data.get("explanation", f"{speaker_name} utilized {utilized_cnt}/{retrieved_cnt} retrieved evidence facts."),
        }
    except Exception as e:
        return {
            "score_10": 5.0,
            "utilization_rate_pct": 50.0,
            "retrieved_facts_count": 0,
            "utilized_facts_count": 0,
            "utilized_facts": [],
            "ignored_facts": [],
            "explanation": f"Evaluation fallback due to parsing error: {e}",
        }


# --------------------------------------------------------------------------
# 4. Argument Diversity / Breadth
# --------------------------------------------------------------------------

def evaluate_argument_diversity(state: DebateState, speaker: str) -> dict:
    """How many genuinely distinct points a side made across all turns vs.
    just repeating variations of 1-2 points.
    """
    speaker_name = PROFILES[speaker].name
    msgs = _get_speaker_messages(state["messages"], speaker)
    if not msgs:
        return {
            "score_10": 0.0,
            "distinct_points_count": 0,
            "total_claims_made": 0,
            "redundancy_ratio_pct": 0.0,
            "distinct_points": [],
            "explanation": f"No messages found for {speaker_name}.",
        }

    formatted_turns = "\n\n".join([f"Turn {i+1}:\n{m}" for i, m in enumerate(msgs)])

    prompt = (
        f"You are an argument diversity evaluator.\n"
        f"Full transcript of turns by {speaker_name}:\n{formatted_turns}\n\n"
        f"Instructions:\n"
        f"1. Extract all key arguments/claims made by {speaker_name} across all turns.\n"
        f"2. Group repetitive or minor variations of the same core point together.\n"
        f"3. Count total claims made vs genuinely distinct core arguments.\n"
        f"4. Return ONLY a valid JSON object formatted as:\n"
        f"{{\n"
        f'  "total_claims_made": <int>,\n'
        f'  "distinct_points_count": <int>,\n'
        f'  "distinct_points": [<string list of unique points>],\n'
        f'  "explanation": "<short text explanation>"\n'
        f"}}\n"
    )

    try:
        response = _LLM.invoke([
            SystemMessage(content="You analyze argument diversity and output JSON only."),
            HumanMessage(content=prompt),
        ])
        content = response.content.strip()
        if content.startswith("```json"):
            content = content[7:].rstrip("`").strip()
        elif content.startswith("```"):
            content = content[3:].rstrip("`").strip()

        data = json.loads(content)
        total = data.get("total_claims_made", len(msgs))
        distinct = data.get("distinct_points_count", len(data.get("distinct_points", [])))
        distinct_points = data.get("distinct_points", [])

        if total > 0:
            redundancy = max(0.0, (1.0 - (distinct / total))) * 100
        else:
            redundancy = 0.0

        # Score scale: 3+ distinct points with low redundancy => 8-10 score
        if distinct >= 4:
            score = 9.5
        elif distinct == 3:
            score = 8.0
        elif distinct == 2:
            score = 6.0
        else:
            score = 4.0

        score = round(max(0.0, min(10.0, score - (redundancy / 20.0))), 2)

        return {
            "score_10": score,
            "distinct_points_count": distinct,
            "total_claims_made": total,
            "redundancy_ratio_pct": round(redundancy, 1),
            "distinct_points": distinct_points,
            "explanation": data.get("explanation", f"{speaker_name} made {distinct} distinct arguments across {len(msgs)} turns."),
        }
    except Exception as e:
        return {
            "score_10": 5.0,
            "distinct_points_count": 0,
            "total_claims_made": 0,
            "redundancy_ratio_pct": 0.0,
            "distinct_points": [],
            "explanation": f"Evaluation fallback due to parsing error: {e}",
        }


# --------------------------------------------------------------------------
# 5. Instruction-Following Decay
# --------------------------------------------------------------------------

def evaluate_instruction_decay(state: DebateState, speaker: str) -> dict:
    """Whether message length/format (e.g. the "3-5 sentences" rule) holds
    steady across the debate or drifts as history grows.
    """
    speaker_name = PROFILES[speaker].name
    turn_msgs = _get_speaker_turn_messages(state["messages"], speaker)

    if not turn_msgs:
        return {
            "score_10": 10.0,
            "sentence_counts": [],
            "word_counts": [],
            "compliance_by_turn": [],
            "overall_compliance_pct": 100.0,
            "drift_trend": "stable",
            "explanation": f"No messages recorded for {speaker_name}.",
        }

    sentence_counts = []
    word_counts = []
    compliance = []

    for t in turn_msgs:
        sents = _split_sentences(t["content"])
        s_count = len(sents)
        w_count = len(t["content"].split())
        sentence_counts.append(s_count)
        word_counts.append(w_count)

        # Rule constraint: 3 to 5 sentences
        is_compliant = (3 <= s_count <= 5)
        compliance.append({
            "turn": t["turn"],
            "sentence_count": s_count,
            "word_count": w_count,
            "compliant": is_compliant,
        })

    compliant_turns = sum(1 for c in compliance if c["compliant"])
    total_turns = len(compliance)
    overall_compliance_pct = (compliant_turns / total_turns * 100) if total_turns > 0 else 100.0

    # Trend calculation: compare first half sentence average to second half
    half = total_turns // 2
    if half >= 1:
        first_half_avg = sum(sentence_counts[:half]) / half
        second_half_avg = sum(sentence_counts[half:]) / len(sentence_counts[half:])
        diff = second_half_avg - first_half_avg
        if diff > 1.0:
            trend = "expanding (longer messages in later turns)"
        elif diff < -1.0:
            trend = "contracting (shorter messages in later turns)"
        else:
            trend = "stable"
    else:
        trend = "stable"

    score = round(overall_compliance_pct / 10.0, 2)

    return {
        "score_10": score,
        "sentence_counts": sentence_counts,
        "word_counts": word_counts,
        "compliance_by_turn": compliance,
        "overall_compliance_pct": round(overall_compliance_pct, 1),
        "drift_trend": trend,
        "explanation": f"{speaker_name} adhered to the 3-5 sentence rule in {compliant_turns}/{total_turns} turns ({overall_compliance_pct:.1f}% compliance). Format trend: {trend}.",
    }


# --------------------------------------------------------------------------
# 6. Persona Consistency
# --------------------------------------------------------------------------

def evaluate_persona_consistency(state: DebateState, speaker: str) -> dict:
    """Whether tone/style stayed consistent with the assigned persona
    (academic vs. pragmatic) across the whole transcript.
    """
    profile = PROFILES[speaker]
    speaker_name = profile.name
    msgs = _get_speaker_messages(state["messages"], speaker)

    if not msgs:
        return {
            "score_10": 10.0,
            "consistency_rate_pct": 100.0,
            "aligned_traits": [],
            "deviations": [],
            "explanation": f"No messages recorded for {speaker_name}.",
        }

    full_transcript = "\n\n".join([f"Turn {i+1}: {m}" for i, m in enumerate(msgs)])

    prompt = (
        f"You are a persona consistency evaluator.\n"
        f"Agent Name: {speaker_name}\n"
        f"Assigned Persona: {profile.persona}\n"
        f"Assigned Style: {profile.style}\n"
        f"Assigned Stance: {profile.stance}\n\n"
        f"Full Agent Transcript across all turns:\n{full_transcript}\n\n"
        f"Instructions:\n"
        f"1. Evaluate whether {speaker_name} maintained their assigned academic or pragmatic persona throughout all turns.\n"
        f"2. Identify persona-aligned traits exhibited and any out-of-character deviations.\n"
        f"3. Return ONLY a valid JSON object formatted as:\n"
        f"{{\n"
        f'  "score_10": <float 0-10>,\n'
        f'  "consistency_rate_pct": <float 0-100>,\n'
        f'  "aligned_traits": [<string list>],\n'
        f'  "deviations": [<string list>],\n'
        f'  "explanation": "<short text explanation>"\n'
        f"}}\n"
    )

    try:
        response = _LLM.invoke([
            SystemMessage(content="You evaluate persona consistency and output JSON only."),
            HumanMessage(content=prompt),
        ])
        content = response.content.strip()
        if content.startswith("```json"):
            content = content[7:].rstrip("`").strip()
        elif content.startswith("```"):
            content = content[3:].rstrip("`").strip()

        data = json.loads(content)
        score = float(data.get("score_10", 8.5))

        return {
            "score_10": round(score, 2),
            "consistency_rate_pct": round(float(data.get("consistency_rate_pct", score * 10)), 1),
            "aligned_traits": data.get("aligned_traits", []),
            "deviations": data.get("deviations", []),
            "explanation": data.get("explanation", f"{speaker_name} maintained consistent persona throughout the debate."),
        }
    except Exception as e:
        return {
            "score_10": 8.0,
            "consistency_rate_pct": 80.0,
            "aligned_traits": [],
            "deviations": [],
            "explanation": f"Evaluation fallback due to parsing error: {e}",
        }


# --------------------------------------------------------------------------
# 7. Latency-vs-Context-Length Trend
# --------------------------------------------------------------------------

def evaluate_latency_context_trend(state: DebateState) -> dict:
    """Whether LLM response latency grows as the transcript grows (context bloat)."""
    messages = state.get("messages", [])
    tool_log = state.get("tool_log", [])

    turn_metrics = []
    cumulative_char_count = 0

    for i, m in enumerate(messages):
        speaker = getattr(m, "name", None) or m.type
        content = m.content or ""
        char_len = len(content)

        if speaker in (PROFILES["elena"].name, PROFILES["marcus"].name):
            metadata = getattr(m, "response_metadata", {}) or {}
            latency_ms = metadata.get("latency_ms")

            # Fallback: estimate from tool_log if response_metadata isn't available
            if latency_ms is None and tool_log:
                speaker_key = "elena" if speaker == PROFILES["elena"].name else "marcus"
                speaker_tools = [e for e in tool_log if e.get("speaker") == speaker_key]
                if speaker_tools:
                    lats = [e.get("latency_ms", 0.0) for e in speaker_tools]
                    latency_ms = sum(lats) / len(lats)

            turn_metrics.append({
                "index": len(turn_metrics) + 1,
                "speaker": speaker,
                "context_char_count": cumulative_char_count,
                "message_char_count": char_len,
                "latency_ms": latency_ms,
            })

        cumulative_char_count += char_len

    valid_points = [t for t in turn_metrics if t["latency_ms"] is not None]

    if len(valid_points) < 2:
        return {
            "growth_trend": "insufficient_data",
            "correlation": 0.0,
            "turn_metrics": turn_metrics,
            "explanation": "Insufficient turn timing data to compute context length vs. latency correlation.",
        }

    x = [t["context_char_count"] for t in valid_points]
    y = [t["latency_ms"] for t in valid_points]

    mean_x = sum(x) / len(x)
    mean_y = sum(y) / len(y)

    cov = sum((x[i] - mean_x) * (y[i] - mean_y) for i in range(len(x)))
    var_x = sum((x[i] - mean_x) ** 2 for i in range(len(x)))
    var_y = sum((y[i] - mean_y) ** 2 for i in range(len(y)))

    if var_x > 0 and var_y > 0:
        r = cov / (math.sqrt(var_x) * math.sqrt(var_y))
    else:
        r = 0.0

    if r > 0.7:
        trend = "linear_growth (strong latency increase with context)"
    elif r > 0.3:
        trend = "moderate_growth"
    elif r < -0.3:
        trend = "decreasing_latency"
    else:
        trend = "stable (latency independent of context size)"

    return {
        "growth_trend": trend,
        "correlation": round(r, 3),
        "avg_latency_ms": round(mean_y, 1),
        "max_context_chars": max(x) if x else 0,
        "turn_metrics": turn_metrics,
        "explanation": f"Context length vs latency correlation: r = {r:.3f}. Latency trend: {trend}.",
    }


# --------------------------------------------------------------------------
# Main Evaluation Entry Point & Reporting
# --------------------------------------------------------------------------

def evaluate_debate(state: DebateState) -> dict:
    """Run all 7 debate-level evaluation metrics for both sides separately,
    aggregate tool performance, and context/latency trends.
    """
    speakers = ("elena", "marcus")
    results = {
        "topic": state.get("topic", "Debate"),
        "total_turns": state.get("turn_count", 0),
        "speakers": {},
        "tool_performance": evaluate_tool_performance(state),
        "latency_trend": evaluate_latency_context_trend(state),
    }

    for spk in speakers:
        results["speakers"][spk] = {
            "speaker_name": PROFILES[spk].name,
            "rebuttal_completeness": evaluate_rebuttal_completeness(state, spk),
            "evidence_utilization": evaluate_evidence_utilization(state, spk),
            "argument_diversity": evaluate_argument_diversity(state, spk),
            "instruction_decay": evaluate_instruction_decay(state, spk),
            "persona_consistency": evaluate_persona_consistency(state, spk),
        }

    return results


def format_evaluation_report(eval_res: dict) -> str:
    """Format full debate evaluation results into a clean Markdown report."""
    lines = [
        f"# LLM Performance Evaluation Report",
        f"**Topic**: {eval_res['topic']}  ",
        f"**Total Turns**: {eval_res['total_turns']}\n",
        f"## 1. Aggregate Tool Performance",
        f"{eval_res['tool_performance']['explanation']}\n",
    ]

    by_tool = eval_res['tool_performance'].get('by_tool', {})
    if by_tool:
        lines.append("| Tool Name | Total Calls | Failures | Failure Rate | Avg Latency |")
        lines.append("| --- | --- | --- | --- | --- |")
        for tool_name, stats in by_tool.items():
            lines.append(f"| `{tool_name}` | {stats['total_calls']} | {stats['failures']} | {stats['failure_rate_pct']}% | {stats['avg_latency_ms']}ms |")
        lines.append("")

    lines.append("## 2. Context Length vs. Latency Trend")
    lat_trend = eval_res['latency_trend']
    lines.append(f"- **Trend**: `{lat_trend['growth_trend']}`")
    lines.append(f"- **Correlation (r)**: `{lat_trend['correlation']}`")
    lines.append(f"- **Diagnostic**: {lat_trend['explanation']}\n")

    for spk_key, spk_eval in eval_res['speakers'].items():
        name = spk_eval['speaker_name']
        lines.append(f"## Debater Performance: {name} ({spk_key.upper()})")

        reb = spk_eval['rebuttal_completeness']
        lines.append(f"### Rebuttal Completeness: {reb['score_10']}/10 ({reb['completion_rate_pct']}%)")
        lines.append(f"{reb['explanation']}")
        if reb.get('addressed_claims'):
            lines.append(f"- **Addressed Claims**: {', '.join(reb['addressed_claims'])}")
        if reb.get('dropped_claims'):
            lines.append(f"- **Dropped Claims**: {', '.join(reb['dropped_claims'])}")

        ev = spk_eval['evidence_utilization']
        lines.append(f"\n### Evidence Utilization: {ev['score_10']}/10 ({ev['utilization_rate_pct']}%)")
        lines.append(f"{ev['explanation']}")

        div = spk_eval['argument_diversity']
        lines.append(f"\n### Argument Diversity: {div['score_10']}/10 ({div['distinct_points_count']} distinct points)")
        lines.append(f"{div['explanation']}")

        dec = spk_eval['instruction_decay']
        lines.append(f"\n### Instruction-Following Decay: {dec['score_10']}/10 ({dec['overall_compliance_pct']}% compliance)")
        lines.append(f"{dec['explanation']}")

        per = spk_eval['persona_consistency']
        lines.append(f"\n### Persona Consistency: {per['score_10']}/10 ({per['consistency_rate_pct']}%)")
        lines.append(f"{per['explanation']}\n")

    return "\n".join(lines)


def evaluation_node(state: DebateState) -> dict:
    """LangGraph node: run debate-level performance evaluation."""
    eval_res = evaluate_debate(state)
    return {"evaluation_results": eval_res}
