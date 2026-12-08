"""LLM access. Returns a plain function (prompt -> text) so it is trivial to fake in tests."""
from typing import Callable, Optional

from policypilot.config import GROQ_API_KEY, LLM_MODEL

LlmCall = Callable[[str], str]


def make_llm_call(model: Optional[str] = None, temperature: float = 0.0) -> LlmCall:
    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Put it in .env (GROQ_API_KEY=...) or set it in your shell."
        )
    from langchain_groq import ChatGroq  # imported lazily so tests do not need it

    llm = ChatGroq(model=model or LLM_MODEL, temperature=temperature, api_key=GROQ_API_KEY)

    def call(prompt: str) -> str:
        return str(llm.invoke(prompt).content)

    return call