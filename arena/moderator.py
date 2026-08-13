from __future__ import annotations

from typing import Callable, Optional

# pyrefly: ignore [missing-import]
from langchain_core.messages import HumanMessage

from state import DebateState

InputFn = Callable[[str], str]


def _default_input(prompt: str) -> str:
    return input(prompt)


def _parse_moderator_input(raw: str) -> dict:
    """Turn raw moderator input into a state update.

    Recognizes:
      - "exit" / "quit" (case-insensitive) -> exit_requested
      - "next" or empty string -> pass through, no interrupt
      - anything mentioning "elena" or "marcus" -> targeted interrupt,
        the whole input is treated as the question/instruction for them
      - anything else -> treated as a general interrupt with no target
        (goes to whoever is current_speaker)
    """
    text = raw.strip()
    lowered = text.lower()

    if lowered in ("exit", "quit"):
        return {"exit_requested": True}

    if lowered in ("", "next"):
        return {"pending_interrupt": None, "human_target": None}

    target = None
    if "elena" in lowered:
        target = "elena"
    elif "marcus" in lowered:
        target = "marcus"

    return {"pending_interrupt": text, "human_target": target}


def moderator_node(state: DebateState, input_fn: Optional[InputFn] = None) -> dict:
    """LangGraph node: read moderator input and translate it into routing
    signals + an optional injected message.

    input_fn is injectable so tests can supply a scripted queue instead of
    blocking on real input().
    """
    input_fn = input_fn or _default_input
    raw = input_fn("\n[moderator] Press Enter/'next' to continue, "
                    "ask a question (mention 'elena' or 'marcus'), or 'exit': ")

    update = _parse_moderator_input(raw)

    if update.get("exit_requested"):
        return update

    injected_target = update.get("human_target")
    pending = update.get("pending_interrupt")

    result: dict = {
        "pending_interrupt": pending,
        "human_target": injected_target,
    }

    # If the moderator actually asked something, inject it into the
    # transcript so the targeted agent's tools/prompt see it as content
    # to respond to -- an interrupt with no visible effect isn't useful.
    if pending:
        result["messages"] = [HumanMessage(content=pending, name="moderator")]

    return result