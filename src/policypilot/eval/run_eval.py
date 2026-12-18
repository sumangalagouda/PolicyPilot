"""Golden-set evaluation.

  python -m policypilot.eval.run_eval --oracle            offline: scripted perfect extraction (tests the decision logic)
  python -m policypilot.eval.run_eval                     live: real LLM extraction via Groq
  python -m policypilot.eval.run_eval --threshold 0.85    exit with code 1 if accuracy is below 85%
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Optional

from policypilot.agent.graph import build_graph, run_claim
from policypilot.agent.llm import LlmCall
from policypilot.agent.nodes import AgentDeps, Search
from policypilot.config import DATA_DIR, LLM_MODEL, ROOT
from policypilot.eval.attribution import attribute_failure
from policypilot.eval.tools import CsvTools
from policypilot.knowledge.ontology import PolicyOntology

GOLDEN_PATH = DATA_DIR / "golden_claims.jsonl"
REPORT_DIR = ROOT / "docs" / "eval_reports"
PARSE_MARKER = "extract structured data"
DECISIONS = ("approve", "reject", "escalate", "needs_info")
LlmFactory = Callable[[dict[str, Any]], LlmCall]


class OracleLLM:
    """Offline stand-in: returns the golden 'parsed' extraction, and an empty reply draft."""

    def __init__(self, parsed: dict[str, Any]) -> None:
        self.parsed = parsed

    def __call__(self, prompt: str) -> str:
        return json.dumps(self.parsed) if PARSE_MARKER in prompt else ""


class ParseOnlyLLM:
    """Wraps a real LLM but skips reply drafting (halves the calls; decisions do not depend on it)."""

    def __init__(self, inner: LlmCall) -> None:
        self.inner = inner

    def __call__(self, prompt: str) -> str:
        return self.inner(prompt) if PARSE_MARKER in prompt else ""


def no_search(query: str, k: int) -> list[dict[str, Any]]:
    return []


def load_golden(path: Optional[Path] = None) -> list[dict[str, Any]]:
    with open(path or GOLDEN_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_case(case: dict[str, Any], make_llm: LlmFactory, ontology: PolicyOntology, search: Search) -> dict[str, Any]:
    tools = CsvTools(past_claims=case.get("past_claims"), outage=case.get("tool_outage", False))
    deps = AgentDeps(make_llm(case), tools, ontology, search, submit_claims=False)
    return run_claim(build_graph(deps), case["text"], case["employee_id"])


def grade(case: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    expected_clauses = set(case.get("expected_clauses", []))
    target = case.get("expected_escalate_to")
    decision_ok = state.get("decision") == case["expected_decision"]
    target_ok = target is None or state.get("escalate_to") == target
    clauses_ok = expected_clauses <= set(state.get("citations", []))
    passed = decision_ok and target_ok and clauses_ok
    result: dict[str, Any] = {
        "id": case["id"], "passed": passed, "tags": case.get("tags", []), "text": case["text"],
        "expected_decision": case["expected_decision"], "expected_escalate_to": target,
        "expected_clauses": sorted(expected_clauses),
        "decision": state.get("decision"), "escalate_to": state.get("escalate_to"),
        "citations": state.get("citations", []), "errors": state.get("errors", []),
        "claim": state.get("claim"),
        "decision_ok": decision_ok, "target_ok": target_ok, "clauses_ok": clauses_ok,
        "cause": None, "detail": None,
    }
    if not passed:
        result["cause"], result["detail"] = attribute_failure(case, state)
    return result


def evaluate_cases(cases: list[dict[str, Any]], make_llm: LlmFactory, ontology: PolicyOntology,
                   search: Search, pause: float = 0.0) -> list[dict[str, Any]]:
    results = []
    for i, case in enumerate(cases):
        results.append(grade(case, run_case(case, make_llm, ontology, search)))
        if pause and i < len(cases) - 1:
            time.sleep(pause)
    return results


def _rate(hits: int, total: int) -> Optional[float]:
    return hits / total if total else None


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    escalations = [r for r in results if r["expected_decision"] == "escalate"]
    with_clauses = [r for r in results if r["expected_clauses"]]
    by_decision = {}
    for d in DECISIONS:
        group = [r for r in results if r["expected_decision"] == d]
        by_decision[d] = {"total": len(group), "correct": sum(r["decision_ok"] for r in group)}
    return {
        "total": len(results),
        "passed": sum(r["passed"] for r in results),
        "accuracy": _rate(sum(r["passed"] for r in results), len(results)),
        "decision_accuracy": _rate(sum(r["decision_ok"] for r in results), len(results)),
        "escalation_target_accuracy": _rate(sum(r["decision_ok"] and r["target_ok"] for r in escalations), len(escalations)),
        "citation_accuracy": _rate(sum(r["clauses_ok"] for r in with_clauses), len(with_clauses)),
        "by_decision": by_decision,
        "failures_by_cause": dict(Counter(r["cause"] for r in results if not r["passed"])),
    }


def _pct(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def to_markdown(label: str, summary: dict[str, Any], results: list[dict[str, Any]]) -> str:
    lines = [
        f"# Evaluation report: {label}", "",
        f"{summary['total']} golden claims (synthetic). A case passes only if the decision, the escalation "
        "target and the expected policy citations are all right.", "",
        "| Metric | Result |", "|---|---|",
        f"| Overall pass rate | {_pct(summary['accuracy'])} ({summary['passed']}/{summary['total']}) |",
        f"| Decision accuracy | {_pct(summary['decision_accuracy'])} |",
        f"| Escalation target accuracy | {_pct(summary['escalation_target_accuracy'])} |",
        f"| Citation accuracy | {_pct(summary['citation_accuracy'])} |", "",
        "| Expected decision | Correct | Total |", "|---|---|---|",
    ]
    for d, v in summary["by_decision"].items():
        lines.append(f"| {d} | {v['correct']} | {v['total']} |")
    failures = [r for r in results if not r["passed"]]
    lines += ["", f"## Failures ({len(failures)})", ""]
    if failures:
        lines += ["| ID | Expected | Got | Cause | Detail |", "|---|---|---|---|---|"]
        for r in failures:
            exp = r["expected_decision"] + (f" to {r['expected_escalate_to']}" if r["expected_escalate_to"] else "")
            got = str(r["decision"]) + (f" to {r['escalate_to']}" if r["escalate_to"] else "")
            lines.append(f"| {r['id']} | {exp} | {got} | {r['cause']} | {r['detail']} |")
    else:
        lines.append("None.")
    return "\n".join(lines) + "\n"


def save_report(label: str, summary: dict[str, Any], results: list[dict[str, Any]]) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / f"{label}.json").write_text(
        json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8")
    path = REPORT_DIR / f"{label}.md"
    path.write_text(to_markdown(label, summary, results), encoding="utf-8")
    return path


def make_live_search(embedding: str = "minilm") -> Search:
    from policypilot.knowledge.chunking import chunk_by_clause, load_clauses
    from policypilot.knowledge.rag import MODELS, PolicyIndex, sentence_transformer_embedder

    index = PolicyIndex(chunk_by_clause(load_clauses()), sentence_transformer_embedder(MODELS[embedding]))
    return lambda query, k: index.search(query, k)


def make_live_llm_factory(model: Optional[str], with_draft: bool = False) -> LlmFactory:
    from policypilot.agent.llm import make_llm_call

    llm = make_llm_call(model)
    shared: LlmCall = llm if with_draft else ParseOnlyLLM(llm)
    return lambda case: shared


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the claim agent on the golden set")
    parser.add_argument("--oracle", action="store_true", help="offline run with scripted perfect extraction")
    parser.add_argument("--model", default=None, help="Groq model (default: POLICYPILOT_MODEL)")
    parser.add_argument("--threshold", type=float, default=None, help="exit 1 if pass rate is below this")
    parser.add_argument("--pause", type=float, default=2.1, help="seconds between live cases (rate limit)")
    parser.add_argument("--with-draft", action="store_true", help="also call the LLM to draft replies")
    parser.add_argument("--embedding", default="minilm", choices=["minilm", "bge-small"])
    parser.add_argument("--golden", default=None, help="path to a golden .jsonl file")
    args = parser.parse_args()

    cases = load_golden(Path(args.golden) if args.golden else None)
    ontology = PolicyOntology()
    if args.oracle:
        label, make_llm, search, pause = "oracle", (lambda case: OracleLLM(case["parsed"])), no_search, 0.0
    else:
        model = args.model or LLM_MODEL
        label = model.replace("/", "_")
        make_llm, search, pause = make_live_llm_factory(model, args.with_draft), make_live_search(args.embedding), args.pause

    results = evaluate_cases(cases, make_llm, ontology, search, pause)
    summary = summarize(results)
    path = save_report(label, summary, results)
    print(f"{label}: {summary['passed']}/{summary['total']} passed ({_pct(summary['accuracy'])})")
    for r in results:
        if not r["passed"]:
            print(f"  FAIL {r['id']}: expected {r['expected_decision']} {r['expected_escalate_to'] or ''}, "
                  f"got {r['decision']} {r['escalate_to'] or ''} [{r['cause']}: {r['detail']}]")
    print(f"report: {path}")
    if args.threshold is not None and (summary["accuracy"] or 0) < args.threshold:
        sys.exit(1)


if __name__ == "__main__":
    main()