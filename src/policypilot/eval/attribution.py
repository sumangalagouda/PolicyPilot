"""Failure attribution: was a failed case caused by the tool, the data, or the agent?

Rules, checked in order:
  tool   an unexpected tool or RAG error occurred
  agent  (llm_or_parse)  the LLM call failed or its output could not be parsed
  agent  (extraction)    the parsed claim differs from the expected extraction
  data   the decision was right but an expected policy clause is missing from the citations
  agent  (logic)         everything else: inputs were right but the decision or escalation was wrong
"""
from typing import Any

from policypilot.agent.nodes import same_vendor

TOOL_PREFIXES = ("tool_error", "rag_error")
LLM_PREFIXES = ("llm_error", "parse_failed")


def extraction_mismatches(case: dict[str, Any], state: dict[str, Any]) -> list[str]:
    expected = case.get("parsed") or {}
    if not expected.get("category"):
        return []  # the case expects no usable extraction
    got = state.get("claim")
    if not got:
        return ["claim"]
    wrong = []
    if got.get("category") != expected["category"]:
        wrong.append("category")
    if abs(float(got.get("amount") or 0) - float(expected.get("amount") or 0)) > 0.5:
        wrong.append("amount")
    if float(got.get("units") or 1) != float(expected.get("units") or 1):
        wrong.append("units")
    if expected.get("city") and (got.get("city") or "").lower() != expected["city"].lower():
        wrong.append("city")
    if expected.get("vendor") and not same_vendor(got.get("vendor"), expected["vendor"]):
        wrong.append("vendor")
    if expected.get("claim_date") and got.get("claim_date") != expected["claim_date"]:
        wrong.append("claim_date")
    return wrong


def attribute_failure(case: dict[str, Any], state: dict[str, Any]) -> tuple[str, str]:
    errors = state.get("errors", [])
    if not case.get("tool_outage"):
        for e in errors:
            if e.startswith(TOOL_PREFIXES):
                return "tool", e
    if any(e.startswith(LLM_PREFIXES) for e in errors):
        return "agent", "llm_or_parse"
    wrong = extraction_mismatches(case, state)
    if wrong:
        return "agent", "extraction:" + ",".join(wrong)
    target = case.get("expected_escalate_to")
    decision_right = state.get("decision") == case["expected_decision"] and (
        target is None or state.get("escalate_to") == target)
    missing = set(case.get("expected_clauses", [])) - set(state.get("citations", []))
    if decision_right and missing:
        return "data", "missing_clause:" + ",".join(sorted(missing))
    return "agent", "logic"