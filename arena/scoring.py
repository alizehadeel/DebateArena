from __future__ import annotations

from typing import Dict

from evaluators import EvaluationResult, evaluate_turn
from state import DebateState

# Default weights for the running scoreboard -- tune these to rebalance
# scoring without touching any evaluator logic. Argument quality and
# directly engaging the opponent count for the most; mostly-mechanical
# checks (tool plumbing, surface-level relevance/repetition) count least.
METRIC_WEIGHTS: Dict[str, float] = {
    "argument_strength": 1.5,
    "rebuttal_quality": 1.5,
    "evidence_quality": 1.25,
    "factual_accuracy": 1.25,
    "coverage": 1.0,
    "context_utilization": 1.0,
    "novelty": 1.0,
    "relevance": 0.75,
    "repetition_penalty": 0.75,
    "tool_call_reliability": 0.5,
}


def _weighted_total(results: Dict[str, EvaluationResult]) -> float:
    """Weighted average of the 0-10 metric scores, kept on a 0-10 scale so
    per-turn totals stay comparable even if metrics are added/removed later.
    Unknown metrics (e.g. a newly added evaluator not yet in the weights
    dict) default to weight 1.0 rather than being silently dropped.
    """
    weight_sum = sum(METRIC_WEIGHTS.get(name, 1.0) for name in results)
    if weight_sum == 0:
        return 0.0
    weighted_sum = sum(
        result.score * METRIC_WEIGHTS.get(name, 1.0) for name, result in results.items()
    )
    return round(weighted_sum / weight_sum, 2)


def score_node(state: DebateState) -> dict:
    """LangGraph node: run the full evaluator suite (evaluators.py) against
    the turn that just completed, and update the running scoreboard
    (state['scores']) plus the detailed per-metric breakdown
    (state['last_turn_score']).
    """
    speaker = state["last_speaker"]
    results = evaluate_turn(state)
    total = _weighted_total(results)

    scores: Dict[str, float] = dict(state.get("scores") or {})
    scores[speaker] = round(scores.get(speaker, 0.0) + total, 2)

    return {
        "scores": scores,
        "last_turn_score": {
            "speaker": speaker,
            "total": total,
            "metrics": {
                name: {
                    "score": result.score,
                    "confidence": result.confidence,
                    "explanation": result.explanation,
                }
                for name, result in results.items()
            },
        },
    }