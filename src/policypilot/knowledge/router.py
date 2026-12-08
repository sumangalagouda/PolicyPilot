"""Knowledge Router: decide whether each fact belongs in the ontology, the RAG index or the prompt.

Run:  python -m policypilot.knowledge.router              route every fact, write the logs
      python -m policypilot.knowledge.router --evaluate   compare with data/routing_labels.jsonl
"""
import argparse
import json
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from policypilot.config import DATA_DIR, ROOT
from policypilot.knowledge.facts import Fact, load_all_facts

DESTINATIONS = ("ontology", "rag", "prompt")
LABELS_PATH = DATA_DIR / "routing_labels.jsonl"
LOG_PATH = ROOT / "docs" / "routing_log.jsonl"
QUESTIONS_PATH = ROOT / "docs" / "open_questions.md"

PROMPT_TEMPLATE = """You are designing the knowledge architecture of an expense-policy assistant.
Decide where ONE fact should live.

Destinations:
- ontology: ONLY facts whose value is something code can store and compare exactly: a number or limit,
  an approval role, a category hierarchy, a city tier, or a true/false reimbursable flag. Test: could a
  program decide this by comparing a value, without reading a sentence?
- rag: anything that must be read in context: procedures, documentation or evidence requirements,
  conditions with exceptions, consequences and escalation paths, definitions, and rules that need judgment.
- prompt: instructions about what the ASSISTANT itself must or must not do (citing sources, asking for
  missing details, escalating on tool errors, privacy, tone). These are about the assistant's behavior,
  even when phrased as a rule with words like "never" or "always".

Important: being a yes/no rule is NOT enough for the ontology. Almost any sentence can be forced into a
(subject, property, value) triple, so ask whether the value is a number, role, category or flag.

Confidence: use 0.9 or more only when one destination is clearly right. If the fact mixes a hard value with
a condition or an exception, or could reasonably go to two destinations, pick the better fit and use a
confidence between 0.5 and 0.65.

Examples (not from this policy):
Fact: "Parking is reimbursed up to Rs 300 per day."
{{"destination": "ontology", "reasoning": "A numeric limit with a unit, compared exactly on many claims.", "confidence": 0.95}}
Fact: "If a flight is cancelled, rebook through the travel desk and attach the airline's notice."
{{"destination": "rag", "reasoning": "A procedure with an evidence requirement; best read in context.", "confidence": 0.9}}
Fact: "Never guess a number; say you are unsure instead."
{{"destination": "prompt", "reasoning": "An instruction about the assistant's own behavior, not about policy values.", "confidence": 0.9}}
Fact: "Taxi rides after 10 pm are reimbursed up to Rs 800 only when the employee notes the reason on the claim."
{{"destination": "rag", "reasoning": "A numeric limit mixed with a documentation condition; torn between ontology and rag.", "confidence": 0.55}}

Now route this fact.
Source: {source}
Clause title: {title}
Fact: "{text}"

Reply with ONLY a JSON object with keys destination, reasoning, confidence."""


@dataclass
class RoutingDecision:
    fact_id: str
    fact: str
    clause_id: Optional[str]
    destination: str
    reasoning: str
    confidence: float
    needs_review: bool


def build_prompt(fact: Fact) -> str:
    return PROMPT_TEMPLATE.format(source=fact.source, title=fact.title, text=fact.text)


def parse_decision(raw: str) -> tuple[str, str, float]:
    """Extract (destination, reasoning, confidence) from LLM output; raise ValueError if invalid."""
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        raise ValueError("no JSON object found")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    destination = str(data.get("destination", "")).strip().lower()
    if destination not in DESTINATIONS:
        raise ValueError(f"invalid destination: {destination!r}")
    reasoning = str(data.get("reasoning", "")).strip()
    if not reasoning:
        raise ValueError("missing reasoning")
    try:
        confidence = float(data["confidence"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("missing or invalid confidence") from exc
    return destination, reasoning, min(1.0, max(0.0, confidence))


class KnowledgeRouter:
    def __init__(
        self,
        llm_call: Callable[[str], str],
        review_threshold: float = 0.7,
        pause_seconds: float = 0.0,
        max_llm_attempts: int = 3,
        retry_base_seconds: float = 2.0,
    ) -> None:
        self._llm = llm_call
        self.review_threshold = review_threshold
        self.pause_seconds = pause_seconds
        self.max_llm_attempts = max_llm_attempts
        self.retry_base_seconds = retry_base_seconds

    def _ask(self, prompt: str) -> str:
        """Call the LLM, retrying transient failures (rate limits, timeouts) with backoff."""
        for attempt in range(self.max_llm_attempts):
            try:
                return self._llm(prompt)
            except Exception:
                if attempt == self.max_llm_attempts - 1:
                    raise
                time.sleep(self.retry_base_seconds * 2**attempt)
        raise RuntimeError("unreachable")

    def route(self, fact: Fact) -> RoutingDecision:
        prompt = build_prompt(fact)
        last_error = ""
        last_raw = ""
        for _ in range(2):  # one retry if the model answers in the wrong format
            raw = self._ask(prompt)
            try:
                destination, reasoning, confidence = parse_decision(raw)
            except ValueError as exc:
                last_error, last_raw = str(exc), raw
                continue
            return RoutingDecision(
                fact.fact_id, fact.text, fact.clause_id, destination, reasoning, confidence,
                needs_review=confidence < self.review_threshold,
            )
        return RoutingDecision(
            fact.fact_id, fact.text, fact.clause_id, "rag",
            f"Unparseable LLM output ({last_error}; got: {last_raw[:100]!r}); defaulted to rag for human review.",
            0.0, needs_review=True,
        )

    def route_all(self, facts: list[Fact]) -> list[RoutingDecision]:
        decisions = []
        for i, fact in enumerate(facts):
            decisions.append(self.route(fact))
            if self.pause_seconds and i < len(facts) - 1:
                time.sleep(self.pause_seconds)
        return decisions


def summarize(decisions: list[RoutingDecision]) -> dict[str, Any]:
    counts = Counter(d.destination for d in decisions)
    return {
        "total": len(decisions),
        **{dest: counts.get(dest, 0) for dest in DESTINATIONS},
        "needs_review": sum(d.needs_review for d in decisions),
    }


def write_logs(
    decisions: list[RoutingDecision],
    log_path: Path = LOG_PATH,
    questions_path: Path = QUESTIONS_PATH,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    questions_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        for d in decisions:
            f.write(json.dumps(asdict(d), ensure_ascii=False) + "\n")
    lines = [
        "# Open questions",
        "",
        "Routing decisions the model was unsure about. Review each one and record your call in DECISIONS.md.",
        "",
    ]
    flagged = [d for d in decisions if d.needs_review]
    if not flagged:
        lines.append("None. Every decision met the confidence threshold.")
    for d in flagged:
        lines += [
            f"- **{d.fact_id}** (suggested: {d.destination}, confidence {d.confidence:.2f})",
            f"  - Fact: {d.fact}",
            f"  - Reasoning: {d.reasoning}",
        ]
    questions_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_labels(path: Path = LABELS_PATH) -> dict[str, str]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["fact_id"]: r["expected"] for r in rows}


def compare_with_labels(
    decisions: list[RoutingDecision], labels: dict[str, str]
) -> tuple[float, list[tuple[RoutingDecision, str]]]:
    """Return (agreement rate, disagreements as (decision, expected))."""
    scored = [d for d in decisions if d.fact_id in labels]
    wrong = [(d, labels[d.fact_id]) for d in scored if d.destination != labels[d.fact_id]]
    return (1 - len(wrong) / len(scored) if scored else 0.0), wrong


def main() -> None:
    from policypilot.agent.llm import make_llm_call  # needs GROQ_API_KEY

    parser = argparse.ArgumentParser(description="Route policy facts to ontology / rag / prompt")
    parser.add_argument("--evaluate", action="store_true", help="only route labeled facts and report agreement")
    parser.add_argument("--model", default=None, help="Groq model name (default: POLICYPILOT_MODEL)")
    parser.add_argument("--pause", type=float, default=2.1, help="seconds between calls (free-tier rate limit)")
    args = parser.parse_args()

    router = KnowledgeRouter(make_llm_call(args.model), pause_seconds=args.pause)
    facts = load_all_facts()
    if args.evaluate:
        labels = load_labels()
        decisions = router.route_all([f for f in facts if f.fact_id in labels])
        rate, wrong = compare_with_labels(decisions, labels)
        print(f"agreement with your labels: {rate:.0%} ({len(decisions) - len(wrong)}/{len(decisions)})")
        for d, expected in wrong:
            print(f"  {d.fact_id}: model={d.destination} (conf {d.confidence:.2f}), yours={expected}")
            print(f"    {d.fact}\n    {d.reasoning}")
        return

    decisions = router.route_all(facts)
    write_logs(decisions)
    print(summarize(decisions))
    print(f"wrote {LOG_PATH} and {QUESTIONS_PATH}")


if __name__ == "__main__":
    main()