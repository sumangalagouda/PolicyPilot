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


def extract_json(raw: str) -> dict:
    """Pull the first JSON object out of an LLM reply (tolerates fences and extra prose)."""
    import json
    import re

    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        raise ValueError("no JSON object found")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("JSON is not an object")
    return data