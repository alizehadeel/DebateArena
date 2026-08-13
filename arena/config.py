from __future__ import annotations

import os
from typing import Any, List, Optional

from dotenv import load_dotenv
# pyrefly: ignore [missing-import]
from langchain_core.language_models.chat_models import BaseChatModel
# pyrefly: ignore [missing-import]
from langchain_core.messages import AIMessage, BaseMessage
# pyrefly: ignore [missing-import]
from langchain_core.outputs import ChatGeneration, ChatResult
# pyrefly: ignore [missing-import]
from langchain_core.callbacks import CallbackManagerForLLMRun
# pyrefly: ignore [missing-import]
from langchain_groq import ChatGroq

load_dotenv()

MODEL_NAME = os.getenv("MODEL_NAME", "openai/gpt-oss-120b")
MODEL_TEMPERATURE = float(os.getenv("MODEL_TEMPERATURE", "0.4"))


class OfflineEchoLLM(BaseChatModel):
    """Deterministic fallback so the app runs with no API key configured."""

    @property
    def _llm_type(self) -> str:
        return "offline-echo"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        last_human = next(
            (m.content for m in reversed(messages) if m.type == "human"), ""
        )
        canned = f"[offline-stub] Responding to: {str(last_human)[:120]}"
        message = AIMessage(content=canned)
        return ChatResult(generations=[ChatGeneration(message=message)])


def load_llm() -> BaseChatModel:
    """Load a Groq-backed chat model, falling back to an offline stub if
    GROQ_API_KEY is not set.

    Environment variables:
        GROQ_API_KEY: Your Groq API key. If unset, returns OfflineEchoLLM
            instead of raising, so the app stays runnable without keys.
        MODEL_NAME: Groq model id (default: "openai/gpt-oss-120b", the
            current recommended replacement for the deprecated
            llama-3.3-70b-versatile).
        MODEL_TEMPERATURE: Sampling temperature (default: 0.4).

    Returns:
        A configured ChatGroq instance, or OfflineEchoLLM if no key is set.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return OfflineEchoLLM()

    return ChatGroq(model=MODEL_NAME, temperature=MODEL_TEMPERATURE, api_key=api_key)