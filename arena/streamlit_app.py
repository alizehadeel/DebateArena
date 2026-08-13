import streamlit as st
# pyrefly: ignore [missing-import]
from langchain_core.messages import HumanMessage

from graph import elena_tools_node, elena_node, marcus_tools_node, marcus_node, web_research_node
from grounding import grounding_node
from scoring import score_node
from summary import summary_node

st.set_page_config(page_title="AI Debate Arena", layout="wide")


def init_state(topic: str, max_turns: int) -> dict:
    state = {
        "messages": [HumanMessage(content=topic)],
        "topic": topic,
        "current_speaker": "elena",
        "last_speaker": None,
        "turn_count": 0,
        "max_turns": max_turns,
        "tool_context": None,
        "pending_interrupt": None,
        "human_target": None,
        "exit_requested": False,
        "tool_log": [],
        "scores": {},
        "last_turn_score": None,
        "finished": False,
        "web_context": {},
        "grounding_scores": None,
    }
    # Mirrors build_graph()'s entry point: run the one-time web research
    # step up front so both sides' pre-fetched web results (and the
    # web_search calls behind them) are logged before turn 1.
    research_update = web_research_node(state)
    state["web_context"] = research_update.get("web_context", {})
    state["tool_log"] = state["tool_log"] + research_update.get("tool_log", [])
    return state


def run_one_turn(state: dict, target_override: str = None) -> dict:
    """Run tools + agent for whichever speaker goes next, then score.
    Mirrors graph.py's elena_tools->elena->score / marcus_tools->marcus->score
    edges manually, since Streamlit can't drive a blocking compiled graph."""
    speaker = target_override or state["current_speaker"]
    tools_fn = elena_tools_node if speaker == "elena" else marcus_tools_node
    agent_fn = elena_node if speaker == "elena" else marcus_node

    tools_update = tools_fn(state)
    state["tool_context"] = tools_update.get("tool_context")
    state["tool_log"] = state.get("tool_log", []) + tools_update.get("tool_log", [])

    agent_update = agent_fn(state)
    state["messages"] = state["messages"] + agent_update["messages"]
    state["current_speaker"] = agent_update["current_speaker"]
    state["last_speaker"] = agent_update["last_speaker"]
    state["turn_count"] = agent_update["turn_count"]

    score_update = score_node(state)
    state["scores"] = score_update["scores"]
    state["last_turn_score"] = score_update["last_turn_score"]
    return state


def run_summary(state: dict) -> dict:
    grounding_update = grounding_node(state)
    state["grounding_scores"] = grounding_update.get("grounding_scores")
    update = summary_node(state)
    state["messages"] = state["messages"] + update["messages"]
    state["finished"] = True
    return state

if "debate_state" not in st.session_state:
    st.session_state.debate_state = None

st.title("🗣️ AI Debate Arena")

if st.session_state.debate_state is None:
    with st.form("start_form"):
        topic = st.text_input("Debate topic", "Should AI development be regulated?")
        max_turns = st.slider("Number of turns", 2, 10, 4)
        submitted = st.form_submit_button("Start Debate")
    if submitted:
        st.session_state.debate_state = init_state(topic, max_turns)
        st.rerun()

else:
    state = st.session_state.debate_state

    for m in state["messages"]:
        speaker = getattr(m, "name", None) or m.type
        if speaker == "Moderator Summary":
            st.markdown("---")
            st.subheader("📋 Debate Summary")
            st.markdown(m.content)
        elif speaker == "moderator":
            st.info(f"**Moderator:** {m.content}")
        else:
            role = "assistant" if speaker in ("Elena Romano", "Marcus Chen") else "user"
            with st.chat_message(role):
                st.markdown(f"**{speaker}**: {m.content}")

    if state["scores"]:
        st.sidebar.header("📊 Momentum Scoreboard")
        for speaker, total in state["scores"].items():
            st.sidebar.metric(speaker, total)

    if state.get("last_turn_score"):
        lts = state["last_turn_score"]
        with st.sidebar.expander(f"🧮 Last turn breakdown — {lts['speaker']} ({lts['total']}/10)"):
            for metric, m in lts["metrics"].items():
                st.markdown(f"**{metric.replace('_', ' ').title()}**: {m['score']:.1f}/10 "
                            f"(confidence {m['confidence']:.2f})")
                st.caption(m["explanation"])

    if state.get("tool_log"):
        with st.sidebar.expander(f"🛠️ Tool Log ({len(state['tool_log'])})"):
            for event in state["tool_log"]:
                st.markdown(
                    f"**Turn {event['turn']}** — `{event['tool']}` "
                    f"({event['speaker']})\n\n"
                    f"Query: _{event['query']}_"
                )
                status = "✅ success" if event.get("success", True) else f"❌ {event.get('error', 'failed')}"
                st.caption(f"{status} · {event.get('latency_ms', 0):.0f}ms")
                st.caption(event["result"][:300])
                st.divider()

    if not state.get("finished"):
        st.write(
            f"Turn {state['turn_count']} / {state['max_turns']} — "
            f"Next speaker: **{state['current_speaker']}**"
        )
        col1, col2, col3, col4 = st.columns(4)

        if col1.button("Next turn"):
            state = run_one_turn(state)
            if state["turn_count"] >= state["max_turns"]:
                state = run_summary(state)
            st.session_state.debate_state = state
            st.rerun()

        if col2.button("Force Elena"):
            state = run_one_turn(state, target_override="elena")
            st.session_state.debate_state = state
            st.rerun()

        if col3.button("Force Marcus"):
            state = run_one_turn(state, target_override="marcus")
            st.session_state.debate_state = state
            st.rerun()

        if col4.button("End & Summarize"):
            state = run_summary(state)
            st.session_state.debate_state = state
            st.rerun()
    else:
        if st.button("Start New Debate"):
            st.session_state.debate_state = None
            st.rerun()