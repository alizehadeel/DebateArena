from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Optional

# pyrefly: ignore [missing-import]
from langchain_core.messages import AIMessage, SystemMessage
# pyrefly: ignore [missing-import]
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from config import load_llm
from state import DebateState


@dataclass
class AgentProfile:
    key: str
    name: str
    persona: str
    style: str
    stance: str  # <-- new


def build_profiles() -> Dict[str, AgentProfile]:
    return {
        "elena": AgentProfile(
            key="elena",
            name="Elena Romano",
            persona="Academic researcher focused on evidence and precedent.",
            style="Synthesizes studies, cites findings, and is precise with definitions.",
            stance="You argue IN FAVOR of binding, government-enforced AI regulation. "
                   "You believe voluntary industry commitments are insufficient.",
        ),
        "marcus": AgentProfile(
            key="marcus",
            name="Marcus Chen",
            persona="Pragmatic systems thinker centered on implementation trade-offs.",
            style="Grounded in operational details, stress-tests proposals, highlights risk.",
            stance="You argue AGAINST heavy-handed AI regulation, favoring lighter-touch, "
                   "industry-driven safety practices. You believe regulation entrenches "
                   "large incumbents and slows beneficial innovation.",
        ),
    }

PROFILES = build_profiles()
_LLM = load_llm()  # loaded once at import time, not per-turn


def build_system_prompt(profile: AgentProfile) -> str:
    return (
        f"You are {profile.name}, a debate participant.\n"
        f"Background: {profile.persona}\n"
        f"Argumentation style: {profile.style}\n"
        f"Your assigned position: {profile.stance}\n\n"
        "Rules:\n"
        "- Stay in character and maintain your assigned position throughout "
        "the debate.\n"
        "- Respond in 3 to 5 sentences. Do not write long essays.\n"
        "- ONLY cite statistics or facts that appear in the 'Evidence "
        "gathered for this turn' section below. Do NOT invent, recall from "
        "memory, or reference outside statistics, studies, or named "
        "regulations that are not present in that evidence. If no relevant "
        "evidence was gathered this turn, argue from general reasoning "
        "instead of citing a number.\n"
        "- When you reference retrieved evidence, attribute it to its "
        "source (e.g. 'a 2024 industry survey found...', 'the EU AI Act "
        "review reports...') -- never to the other participant. Only "
        "introduce a claim with 'you said' or 'you argue' if it actually "
        "appeared in the other participant's own prior message in this "
        "conversation, not in the evidence section.\n"
        "- Directly quote or reference a specific phrase from the other "
        "participant's most recent message and explain why you disagree "
        "with it, rather than only restating your own position.\n"
        "- Do not concede the debate outright; maintain your position while "
        "remaining honest about genuine trade-offs.\n"
        "- Do not repeat a point already made earlier in this conversation, "
        "by either participant.\n"
        "- Never reference internal identifiers, filenames, or metric slugs "
        "(e.g. don't say 'nist_framework_adoption' or 'ai_regulation.txt'). \n"
        "When citing a source, use its real name from the evidence text "
        "(e.g. 'the NIST AI Risk Management Framework Tracker').\n"
    )


def _build_prompt(profile: AgentProfile, topic: str, tool_context: Optional[str]) -> ChatPromptTemplate:
    system_text = f"The debate topic is: {topic}\n\n" + build_system_prompt(profile)
    if tool_context:
        system_text += f"\n\nEvidence gathered for this turn:\n{tool_context}"
    # Use a SystemMessage instance (not a ("system", str) tuple) so the raw
    # text -- which may contain literal { } from tool output -- is not
    # parsed as an f-string/template. Tuples get template-parsed; message
    # instances are passed through verbatim.
    return ChatPromptTemplate.from_messages([
        SystemMessage(content=system_text),
        MessagesPlaceholder("history"),
    ])


def _run_agent_turn(profile: AgentProfile, state: DebateState) -> dict:
    """Build this agent's grounded prompt (persona + topic + pre-fetched tool
    context) and invoke the LLM over the full history. No tool-calling here
    -- tools already ran in this turn's tool node, before this is invoked.
    """
    chain = _build_prompt(profile, state["topic"], state.get("tool_context")) | _LLM
    start_time = time.monotonic()
    response = chain.invoke({"history": state["messages"]})
    latency_ms = round((time.monotonic() - start_time) * 1000, 1)

    tagged_response = AIMessage(
        content=response.content,
        name=profile.name,
        response_metadata={"latency_ms": latency_ms, "turn": state["turn_count"] + 1, "speaker": profile.key},
    )
    other_key = "marcus" if profile.key == "elena" else "elena"

    return {
        "messages": [tagged_response],
        "current_speaker": other_key,
        "last_speaker": profile.key,
        "turn_count": state["turn_count"] + 1,
    }


def elena_node(state: DebateState) -> dict:
    """LangGraph node: produce Elena's next turn in the debate."""
    return _run_agent_turn(PROFILES["elena"], state)


def marcus_node(state: DebateState) -> dict:
    """LangGraph node: produce Marcus's next turn in the debate."""
    return _run_agent_turn(PROFILES["marcus"], state)