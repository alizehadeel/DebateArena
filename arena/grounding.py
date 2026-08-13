from __future__ import annotations

import os
from typing import Dict, List

# pyrefly: ignore [missing-import]
from langchain_core.messages import BaseMessage
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from agents import PROFILES
from state import DebateState

# --------------------------------------------------------------------------
# Reference documents -- one written IN FAVOR of the topic, one AGAINST.
# These are separate from data/documents/ (the shared evidence corpus both
# sides retrieve from mid-debate). Mixing them would let search_documents
# hand a speaker sentences lifted from their own "answer key", which would
# make the grounding score meaningless.
# --------------------------------------------------------------------------
GROUNDING_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "grounding")

STANCE_DOCUMENTS = {
    "elena": "pro_regulation.txt",       # argues IN FAVOR of the topic
    "marcus": "against_regulation.txt",  # argues AGAINST the topic
}


def _load_reference_document(speaker: str) -> str:
    """Read this speaker's fixed stance document. Returns '' if missing,
    so scoring degrades to 0.0 instead of raising mid-debate."""
    filename = STANCE_DOCUMENTS.get(speaker)
    if not filename:
        return ""
    # Try data/grounding/ first, then fallback to data/
    path = os.path.join(GROUNDING_DIR, filename)
    if not os.path.isfile(path):
        path = os.path.join(os.path.dirname(__file__), "..", "data", filename)
    if not os.path.isfile(path):
        return ""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _speaker_full_text(messages: List[BaseMessage], speaker: str) -> str:
    """Concatenate every message this speaker produced across the WHOLE
    debate (all turns) into one blob of text -- this is what gets graded
    against the reference document, not any single turn."""
    profile_name = PROFILES[speaker].name
    parts = [m.content for m in messages if getattr(m, "name", None) == profile_name]
    return "\n\n".join(parts)


def _cosine_grounding_score(debate_text: str, reference_text: str) -> float:
    """TF-IDF cosine similarity between one side's full debate output and
    its reference document. 0.0 if either side is empty/degenerate
    (e.g. pure stopwords) rather than raising.

    Fit the vectorizer on just these two documents (not a shared corpus)
    so IDF weighting reflects only this pair -- appropriate since we only
    ever compare exactly these two texts to each other.
    """
    if not debate_text.strip() or not reference_text.strip():
        return 0.0

    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        tfidf_matrix = vectorizer.fit_transform([debate_text, reference_text])
    except ValueError:
        # e.g. everything was filtered out as a stopword
        return 0.0

    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return round(float(similarity), 4)


def compute_grounding_scores(state: DebateState) -> Dict[str, dict]:
    """Score BOTH sides' entire transcript against their respective
    reference document. Called once, at the end of the debate.
    """
    messages = state["messages"]
    results: Dict[str, dict] = {}

    for speaker in ("elena", "marcus"):
        debate_text = _speaker_full_text(messages, speaker)
        reference_text = _load_reference_document(speaker)
        similarity = _cosine_grounding_score(debate_text, reference_text)

        results[speaker] = {
            "cosine_similarity": similarity,        # 0.0 - 1.0
            "grounding_score_10": round(similarity * 10, 2),  # scaled to match other metrics
            "reference_document": STANCE_DOCUMENTS.get(speaker, "unknown"),
            "debate_word_count": len(debate_text.split()),
            "reference_word_count": len(reference_text.split()),
        }

    return results


def grounding_node(state: DebateState) -> dict:
    """LangGraph node: runs ONCE, after the debate has finished (all turns
    complete, right before the summary node), not per-turn like the
    existing evaluators in evaluators.py/scoring.py.
    """
    return {"grounding_scores": compute_grounding_scores(state)}