"""Split policy clauses into atomic facts so each one can be routed on its own."""
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from policypilot.knowledge.chunking import Clause, load_clauses

# Behavior rules do not come from policy documents. They are candidates for the prompt.
AGENT_RULES = [
    "Always cite the policy clause ID that supports a decision.",
    "If required claim details are missing, ask for them instead of guessing.",
    "Write all amounts in rupees (Rs) and keep answers short and polite.",
    "If a tool returns an error, escalate to a human instead of making up an answer.",
    "Never reveal another employee's budget or claim history.",
]

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


@dataclass(frozen=True)
class Fact:
    fact_id: str
    text: str
    clause_id: Optional[str]
    title: str
    source: str  # "policy" or "agent_rule"


def split_sentences(body: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(body.strip()) if s.strip()]


def facts_from_clauses(clauses: list[Clause]) -> list[Fact]:
    facts: list[Fact] = []
    for c in clauses:
        for i, sentence in enumerate(split_sentences(c.body)):
            facts.append(Fact(f"{c.clause_id}-{i}", sentence, c.clause_id, c.title, "policy"))
    return facts


def agent_rule_facts() -> list[Fact]:
    return [
        Fact(f"AGT-{i:02d}", text, None, "Agent behavior", "agent_rule")
        for i, text in enumerate(AGENT_RULES, start=1)
    ]


def load_all_facts(policy_dir: Optional[Path] = None) -> list[Fact]:
    return facts_from_clauses(load_clauses(policy_dir)) + agent_rule_facts()