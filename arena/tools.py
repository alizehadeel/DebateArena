from __future__ import annotations

import os
import re
from collections import Counter
from typing import Dict, List, Optional
import json

# pyrefly: ignore [missing-import]
from langchain_core.tools import tool

#<---------------------------Local Search------------------------>>
DOCUMENTS_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "documents")

STOPWORDS = {
    "the", "a", "an", "is", "are", "do", "does", "did", "should", "would",
    "could", "be", "been", "being", "of", "to", "in", "on", "for", "and",
    "or", "but", "with", "this", "that", "these", "those", "it", "its",
    "as", "at", "by", "from", "not", "no", "so", "if", "then", "than",
}

# Order matters: longer/more specific suffixes are checked before shorter
# ones, so e.g. "regulations" strips to "regulat" via "ions", not just "s".
_SUFFIXES = ["ations", "ational", "ional", "ing", "edly", "ed", "ions", "ion", "ers", "er", "es", "s"]


def _stem(word: str) -> str:
    """Small suffix-stripping stemmer -- not linguistically rigorous, just
    enough to fold regulate/regulated/regulation/regulations together."""
    for suf in _SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            return word[: -len(suf)]
    return word


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z']+", text.lower())


def _query_terms(query: str) -> List[str]:
    """Stopword-filtered, stemmed query tokens used for matching."""
    return [_stem(w) for w in _tokenize(query) if w not in STOPWORDS and len(w) > 1]


def _load_documents() -> Dict[str, str]:
    """Read all .txt files in data/documents/ into a {filename: text} dict."""
    docs: Dict[str, str] = {}
    if not os.path.isdir(DOCUMENTS_DIR):
        return docs
    for filename in sorted(os.listdir(DOCUMENTS_DIR)):
        if filename.endswith(".txt"):
            path = os.path.join(DOCUMENTS_DIR, filename)
            with open(path, "r", encoding="utf-8") as f:
                docs[filename] = f.read()
    return docs


def _score_paragraph(paragraph: str, query_terms: List[str]) -> int:
    """Stopword-filtered, stemmed term-frequency score for one paragraph."""
    words = [_stem(w) for w in _tokenize(paragraph) if w not in STOPWORDS]
    counts = Counter(words)
    return sum(counts[term] for term in query_terms)


@tool
def search_documents(query: str, max_results: int = 3) -> str:
    """Search local knowledge-base documents for passages relevant to a query.

    Args:
        query: Topic or keywords to search for (e.g. "AI regulation risks").
        max_results: Maximum number of matching paragraphs to return.

    Returns:
        A formatted string of the top matching paragraphs, each labeled with
        its source filename, or a message if nothing matched.
    """
    docs = _load_documents()
    if not docs:
        return "No documents found in data/documents/."

    query_terms = _query_terms(query)
    if not query_terms:
        return "Query too short or too generic to search meaningfully."

    scored = []
    for filename, text in docs.items():
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        for para in paragraphs:
            score = _score_paragraph(para, query_terms)
            if score > 0:
                scored.append((score, filename, para))

    if not scored:
        return f"No matches found for '{query}' in local documents."

    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:max_results]

    return "\n\n".join(
        f"[{filename}] (score {score}):\n{para}" for score, filename, para in top
    )

#<---------------------------Web Search------------------------>>
import os
from typing import List

from dotenv import load_dotenv
# pyrefly: ignore [missing-import]
from langchain_core.tools import tool
# pyrefly: ignore [missing-import]
from tavily import TavilyClient

load_dotenv()


@tool
def web_search(query: str, max_results: int = 3) -> str:
    """Search the live web for current information not covered by the local
    document/dataset corpus.

    Args:
        query: Search query.
        max_results: Maximum number of results to return.

    Returns:
        A formatted string of titled, linked result snippets, or an
        informative message if the search failed or no key is configured.
    """
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return "Web search unavailable: TAVILY_API_KEY is not set in the environment."

    try:
        client = TavilyClient(api_key=api_key)
        response = client.search(query=query, max_results=max_results, search_depth="basic")
    except Exception as e:
        return f"Web search failed: {e}"

    results: List[dict] = response.get("results", [])
    if not results:
        return f"No web results found for '{query}'."

    formatted = []
    for r in results:
        title = r.get("title", "untitled")
        url = r.get("url", "")
        content = (r.get("content") or "").strip()
        snippet = content[:300] + ("..." if len(content) > 300 else "")
        formatted.append(f"[{title}]({url}):\n{snippet}")

    return "\n\n".join(formatted)

#<---------------------------Structured Data Query------------------------>>
STATS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "stats.json")


def _load_stats() -> List[Dict[str, object]]:
    """Read the structured stats dataset into a list of record dicts."""
    if not os.path.isfile(STATS_PATH):
        return []
    with open(STATS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _record_text(record: Dict[str, object]) -> str:
    """Flatten a record's searchable fields (metric name, category, note) into one string."""
    return " ".join(str(record.get(field, "")) for field in ("metric", "category", "note"))


def _score_record(record: Dict[str, object], query_terms: List[str]) -> int:
    """Same stemmed term-frequency scoring used for documents, applied to a stats record."""
    words = [_stem(w) for w in _tokenize(_record_text(record)) if w not in STOPWORDS]
    counts = Counter(words)
    return sum(counts[term] for term in query_terms)


@tool
def query_dataset(
    query: str,
    stance: Optional[str] = None,
    category: Optional[str] = None,
    top_n: int = 3,
) -> Dict[str, object]:
    """Look up quantitative evidence in the local structured dataset (data/stats.json).

    Unlike a plain substring lookup, this ranks records by stemmed keyword
    overlap across metric name, category, and note -- so "regulation cost"
    can match a record whose metric key is "innovation_slowdown_cost".

    Args:
        query: Topic or keywords describing the metric of interest.
        stance: Optional filter -- "pro_regulation", "pro_innovation", or "neutral".
        category: Optional filter, e.g. "regulation", "innovation", "trust".
        top_n: Maximum number of matching records to return.

    Returns:
        Dictionary with the query, ranked matches, and (on a miss) suggested
        metric names instead of an empty result.
    """
    records = _load_stats()
    if not records:
        return {"query": query, "matches": [], "message": "No structured dataset found."}

    if stance:
        records = [r for r in records if r.get("stance") == stance]
    if category:
        records = [r for r in records if r.get("category") == category]

    query_terms = _query_terms(query)
    if not query_terms:
        return {"query": query, "matches": [], "message": "Query too short or generic to match a metric."}

    scored = [(score, r) for r in records if (score := _score_record(r, query_terms)) > 0]

    if not scored:
        suggestions = [r.get("metric", "unknown") for r in records[:5]]
        return {"query": query, "matches": [], "suggestions": suggestions}

    scored.sort(key=lambda x: x[0], reverse=True)
    return {"query": query, "matches": [r for _, r in scored[:top_n]]}

#<<----------------------Mathematical Calculations---------------------->>
import ast
import operator
from typing import Union

# Whitelisted operators only -- anything not in these maps raises immediately.
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_MAX_POWER_EXPONENT = 12  # guards against e.g. 9**9**9 blowing up compute/memory


class MathEvalError(Exception):
    pass


def _safe_eval(node: ast.AST) -> Union[int, float]:
    """Recursively evaluate a parsed AST node, allowing only numeric
    literals and whitelisted arithmetic operators."""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise MathEvalError(f"Unsupported constant type: {type(node.value).__name__}")

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _BIN_OPS:
            raise MathEvalError(f"Operator not allowed: {op_type.__name__}")
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        if op_type is ast.Pow and (right > _MAX_POWER_EXPONENT or right < -_MAX_POWER_EXPONENT):
            raise MathEvalError(f"Exponent too large (limit: {_MAX_POWER_EXPONENT})")
        if op_type in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
            raise MathEvalError("Division by zero")
        return _BIN_OPS[op_type](left, right)

    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _UNARY_OPS:
            raise MathEvalError(f"Unary operator not allowed: {op_type.__name__}")
        return _UNARY_OPS[op_type](_safe_eval(node.operand))

    raise MathEvalError(f"Unsupported expression element: {type(node).__name__}")


@tool
def execute_math(expression: str) -> str:
    """Safely evaluate a numeric arithmetic expression.

    Supports +, -, *, /, **, %, //, parentheses, and unary +/-. Does NOT
    support variables, function calls, or anything beyond arithmetic --
    this is deliberate, since the expression may originate from LLM output
    and must never reach a real eval().

    Args:
        expression: A arithmetic expression, e.g. "18 * 4.2 / 100" or
            "(2_000_000_000 * 0.04)".

    Returns:
        The computed result as a string, or an error message if the
        expression is invalid or uses a disallowed construct.
    """
    try:
        parsed = ast.parse(expression, mode="eval")
        result = _safe_eval(parsed)
    except MathEvalError as e:
        return f"Math error: {e}"
    except (SyntaxError, ZeroDivisionError, OverflowError, ValueError) as e:
        return f"Math error: could not evaluate '{expression}' ({e})"

    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return str(result)

#<<---------------------------Simulate growth---------------------->>
from typing import List, Literal, Optional


@tool
def simulate_growth(
    starting_value: float,
    rate_percent: float,
    periods: int,
    mode: Literal["compound", "linear"] = "compound",
) -> str:
    """Project a value forward under a compound or linear growth assumption.

    Useful for "what happens if this trend continues" style debate
    arguments -- e.g. projecting a currently-observed cost or adoption
    trend N years into the future.

    Args:
        starting_value: The current value to project from.
        rate_percent: Growth rate per period, as a percentage (e.g. 12 for 12%).
        periods: Number of periods (e.g. years) to project forward.
        mode: "compound" applies the rate multiplicatively each period
            (standard compounding). "linear" adds a fixed amount each
            period instead, computed from the same rate applied once to
            the starting value.

    Returns:
        A formatted string showing the year-by-year trajectory and the
        final projected value, or an error message for invalid inputs.
    """
    if periods <= 0:
        return "Error: periods must be a positive integer."
    if periods > 100:
        return "Error: periods too large (limit: 100) -- keep projections realistic."

    rate = rate_percent / 100
    trajectory: List[float] = []
    value = starting_value

    if mode == "compound":
        for _ in range(periods):
            value = value * (1 + rate)
            trajectory.append(value)
    elif mode == "linear":
        increment = starting_value * rate
        for i in range(1, periods + 1):
            trajectory.append(starting_value + increment * i)
    else:
        return f"Error: unknown mode '{mode}', expected 'compound' or 'linear'."

    lines = [f"Year {i+1}: {round(v, 2)}" for i, v in enumerate(trajectory)]
    final = round(trajectory[-1], 2)
    return (
        f"Growth projection ({mode}, {rate_percent}%/period, {periods} periods):\n"
        + "\n".join(lines)
        + f"\n\nFinal value after {periods} periods: {final}"
    )