# AI Debate Arena

A multi-agent debate simulator built with **LangGraph**. Two AI personas with fixed, opposing stances debate a topic in real time — retrieving evidence, responding to a live human moderator, and getting scored turn-by-turn by an automated LLM-judge evaluation suite. Runs through a **Streamlit** UI.

## How it works

- **Agents** — Elena Romano (pro-regulation, evidence-driven academic) and Marcus Chen (anti-regulation, pragmatic systems thinker) each argue a fixed stance for the full debate, in short (3–5 sentence) turns.
- **Orchestration** — A LangGraph state graph routes turns between agents, a moderator node, tool-calling nodes, scoring, and a final summary.
- **Tools & grounding** — Agents pull from a local document corpus (keyword/stemmed search) and web search before speaking, so claims stay evidence-based rather than hallucinated. A separate TF-IDF cosine-similarity check scores each side's overall output against a fixed reference document for their stance.
- **Human moderator** — A human can inject a question or instruction mid-debate, target it at a specific speaker, or end the debate early.
- **Scoring** — Every turn is graded by an LLM-judge across 10 weighted metrics (argument strength, rebuttal quality, evidence quality, factual accuracy, coverage, context utilization, novelty, relevance, repetition penalty, tool-call reliability), rolled into a running scoreboard.
- **Summary** — At the end, a neutral 3-bullet LLM-generated recap covers the core disagreement, each side's strongest point, and any common ground — plus the final scoreboard.
- **Offline-safe** — Falls back to a deterministic stub LLM if no API key is configured, so the app stays runnable without credentials.

## Project structure

```
arena/
  agents.py          # Agent personas, stances, and system prompts
  graph.py            # LangGraph wiring: tool calls, turn routing, failure handling
  moderator.py        # Parses human moderator input into routing signals
  tools.py             # Local document search + stemmed keyword matching
  grounding.py        # TF-IDF cosine similarity vs. stance reference documents
  evaluators.py        # Per-turn LLM-judge metrics
  scoring.py           # Weighted scoreboard aggregation
  summary.py           # Final neutral debate summary
  config.py            # LLM loading (Groq-backed, with offline fallback)
  streamlit_app.py     # Web UI
data/
  documents/           # Shared evidence corpus both agents can retrieve from
  pro_regulation.txt   # Elena's grounding reference
  against_regulation.txt # Marcus's grounding reference
  stats.json
```

## Running it

```bash
pip install -r requirements.txt   # langchain, langgraph, langchain-groq, streamlit, scikit-learn, python-dotenv
export GROQ_API_KEY=your_key_here  # optional — falls back to an offline stub if unset
streamlit run arena/streamlit_app.py
```

## Notes

- `MODEL_NAME` and `MODEL_TEMPERATURE` env vars can override the default Groq model/temperature.
- Tool failures (exceptions, timeouts, self-reported failures) are logged per-turn for a "tool reliability" panel rather than crashing the debate.
