"""Graph nodes. Each takes the state and returns a partial state update.

Design: the LLM extracts the claim and writes the reply; policy DECISIONS come from deterministic
checks (ontology, budget, duplicates), so they are repeatable and testable. Every failure path ends in
needs_info or escalate, never a guess.
"""
import re
from dataclasses import dataclass
from datetime import date
from typing import Any, Callable, Optional

from policypilot.agent.llm import LlmCall, extract_json
from policypilot.agent.state import ClaimState
from policypilot.agent.tools import Tools
from policypilot.knowledge.ontology import PolicyOntology

CLAUSE_RE = re.compile(r"\b[A-Z]{3}-\d{3}\b")
DIVIDING_UNITS = {"per_night", "per_day", "per_person", "per_item", "per_ticket", "per_gift"}
HUMAN = "Human reviewer"
Search = Callable[[str, int], list[dict[str, Any]]]


@dataclass
class AgentDeps:
    llm_call: LlmCall
    tools: Tools
    ontology: PolicyOntology
    search: Search
    submit_claims: bool = False


PARSE_PROMPT = """You extract structured data from an employee's expense claim message.
Valid expense categories (choose exactly one; pick the description that fits best):
{categories}

Message: "{text}"

Reply with ONLY a JSON object with these keys:
- category: one of the valid categories, or null if unclear
- amount: the TOTAL amount claimed in rupees as a number, or null
- units: how many nights, days, people, tickets, items or gifts the amount covers (1 if not stated)
- city: city name or null
- vendor: merchant or hotel name or null
- claim_date: YYYY-MM-DD or null
- has_receipt: true, false, or null if not mentioned
- description: a short summary"""

DRAFT_PROMPT = """You write the final reply to an employee about their expense claim.
Decision: {decision}
Escalated to: {escalate_to}
Reasons (already verified by policy checks, do not contradict them):
{reasons}
Missing information: {missing}
Relevant policy text:
{passages}
Clause IDs you may cite: {allowed}

Write at most 3 short, polite sentences. State the decision, give the main reason, and cite the
supporting clause IDs in square brackets, for example [TRV-004]. Only cite IDs from the allowed list.
Do not invent numbers or rules. Write amounts in rupees (Rs). Reply with the message only."""


# ---------- helpers ----------
def _errors(state: ClaimState, message: str) -> list[str]:
    return [*state.get("errors", []), message]


def _to_float(value: Any) -> Optional[float]:
    try:
        return float(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return None


def _text(value: Any) -> Optional[str]:
    return str(value).strip() or None if value not in (None, "") else None


def _escalate_human(state: ClaimState, error: str) -> dict[str, Any]:
    reasons = ["A system problem prevented an automatic policy check."]
    return {
        "decision": "escalate",
        "escalate_to": HUMAN,
        "reasons": reasons,
        "citations": [],
        "errors": _errors(state, error),
        "escalation_ticket": {"to": HUMAN, "employee_id": state.get("employee_id"),
                              "claim": state.get("claim"), "reasons": reasons},
    }


def _tool_failure(state: ClaimState, name: str, result: dict) -> dict[str, Any]:
    code = result.get("error", "unknown")
    if code == "not_found":
        return {"decision": "needs_info", "missing": ["a valid employee ID"],
                "errors": _errors(state, f"tool_error:{name}:{code}")}
    return _escalate_human(state, f"tool_error:{name}:{code}")


def _result(state: ClaimState, decision: str, reasons: list[str], cites: set[str],
            escalate_to: Optional[str] = None, missing: Optional[list[str]] = None) -> dict[str, Any]:
    out: dict[str, Any] = {"decision": decision, "reasons": reasons,
                           "citations": sorted(cites), "escalate_to": escalate_to}
    if missing:
        out["missing"] = missing
    if decision == "escalate":
        out["escalation_ticket"] = {"to": escalate_to, "employee_id": state.get("employee_id"),
                                    "claim": state["claim"], "reasons": reasons}
    return out


_VENDOR_STOPWORDS = {"the", "hotel", "hotels", "restaurant", "pvt", "ltd", "limited", "inc", "co"}


def _vendor_tokens(name: Optional[str]) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (name or "").lower()) if w not in _VENDOR_STOPWORDS}


def same_vendor(a: Optional[str], b: Optional[str]) -> bool:
    """Tolerant vendor match: 'the Taj' equals 'Taj Hotel'; 'Taj' does not equal 'ITC'."""
    ta, tb = _vendor_tokens(a), _vendor_tokens(b)
    return bool(ta) and bool(tb) and (ta <= tb or tb <= ta)


def _duplicate_of(claim: dict[str, Any], past: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    if not claim.get("vendor") or not claim.get("claim_date"):
        return None
    for p in past:
        if (abs(float(p["amount"]) - claim["amount"]) < 0.01
                and same_vendor(str(p["vendor"]), claim["vendor"])
                and str(p["claim_date"]) == claim["claim_date"]):
            return p
    return None


# ---------- nodes ----------
def parse_claim(state: ClaimState, deps: AgentDeps) -> dict[str, Any]:
    if not state.get("employee_id"):
        return {"decision": "needs_info", "missing": ["your employee ID"]}
    described = deps.ontology.category_descriptions()
    category_lines = "\n".join(
        f"- {c}: {described[c]}" if c in described else f"- {c}" for c in deps.ontology.categories())
    prompt = PARSE_PROMPT.format(categories=category_lines, text=state["raw_text"])
    try:
        data = extract_json(deps.llm_call(prompt))
    except ValueError as exc:
        return {"decision": "needs_info", "missing": ["a clearer description of the expense"],
                "errors": _errors(state, f"parse_failed:{exc}")}
    except Exception as exc:
        return _escalate_human(state, f"llm_error:{type(exc).__name__}")

    facts = deps.ontology.facts_for(str(data.get("category") or ""))
    amount = _to_float(data.get("amount"))
    missing = []
    if facts is None:
        missing.append("the expense category")
    if amount is None or amount <= 0:
        missing.append("the amount")
    if missing:
        return {"decision": "needs_info", "missing": missing}

    receipt = data.get("has_receipt")
    return {"claim": {
        "category": facts["category"],
        "amount": amount,
        "units": max(1.0, _to_float(data.get("units")) or 1.0),
        "city": _text(data.get("city")),
        "vendor": _text(data.get("vendor")),
        "claim_date": _text(data.get("claim_date")),
        "has_receipt": receipt if isinstance(receipt, bool) else None,
        "description": _text(data.get("description")) or "",
    }}


def fetch_employee(state: ClaimState, deps: AgentDeps) -> dict[str, Any]:
    eid = state["employee_id"]
    employee = deps.tools.get_employee(eid)
    if "error" in employee:
        return _tool_failure(state, "get_employee", employee)
    budget = deps.tools.get_budget(eid)
    if "error" in budget:
        return _tool_failure(state, "get_budget", budget)
    claims = deps.tools.list_claims(eid)
    if "error" in claims:
        return _tool_failure(state, "list_claims", claims)
    return {"employee": employee, "budget": budget, "past_claims": claims["claims"]}


def query_ontology(state: ClaimState, deps: AgentDeps) -> dict[str, Any]:
    claim, onto = state["claim"], deps.ontology
    role = state["employee"].get("role", "Employee")
    facts = onto.facts_for(claim["category"]) or {}
    per_unit = (claim["amount"] / claim["units"]
                if facts.get("limitUnit") in DIVIDING_UNITS else claim["amount"])
    evaluation = onto.evaluate_amount(claim["category"], per_unit, claim["city"])
    return {"ontology_eval": {**evaluation, "per_unit_amount": per_unit, "facts": facts,
                              "authority": onto.approver_for_amount(claim["amount"], role)}}


def retrieve_policy(state: ClaimState, deps: AgentDeps) -> dict[str, Any]:
    claim = state["claim"]
    query = f"{claim['category']} {claim.get('description') or ''} {state['raw_text']}"
    try:
        hits = deps.search(query, 3)
    except Exception as exc:  # RAG is supporting evidence; a failure must not block the decision
        return {"policy_passages": [], "errors": _errors(state, f"rag_error:{type(exc).__name__}")}
    return {"policy_passages": [{"clause_ids": h["clause_ids"], "text": h["text"]} for h in hits]}


def decide(state: ClaimState, deps: AgentDeps) -> dict[str, Any]:
    claim, employee, budget = state["claim"], state["employee"], state["budget"]
    ev, onto = state["ontology_eval"], deps.ontology
    facts, amount = ev["facts"], claim["amount"]
    role = employee.get("role", "Employee")
    cites: set[str] = set(ev.get("sourceClause", []))
    status = ev["status"]
    unit = (ev.get("unit") or "").replace("_", " ")

    dup = _duplicate_of(claim, state.get("past_claims", []))
    if dup:
        return _result(state, "reject", [f"This matches an earlier claim (#{dup.get('claim_id')}) "
                                         "with the same amount, vendor and date."], {"GEN-004"})
    if status == "not_reimbursable":
        return _result(state, "reject", [f"{claim['category']} expenses are not reimbursable."], cites)

    threshold = facts.get("receiptRequiredAbove", 500.0)
    if claim.get("has_receipt") is False and amount > threshold:
        return _result(state, "needs_info", [], {"GEN-002"},
                       missing=[f"a receipt (required above Rs {threshold:,.0f})"])
    if status == "needs_city":
        return _result(state, "needs_info", [], cites, missing=["the city where the expense was incurred"])

    escalations: list[tuple[str, str]] = []
    if status == "restricted":
        escalations.append((ev.get("approver") or "Finance",
                            "Policy restricts this type of expense without special approval."))
    elif status == "over_limit":
        approver = ev.get("approver")
        if not approver:
            return _result(state, "reject",
                           [f"The amount (Rs {ev['per_unit_amount']:,.0f} {unit}) is above the policy "
                            f"limit of Rs {ev['limit']:,.0f} {unit}."], cites)
        escalations.append((approver, f"The amount (Rs {ev['per_unit_amount']:,.0f} {unit}) is above the "
                                      f"limit of Rs {ev['limit']:,.0f} {unit}; {approver} approval is needed."))
    elif status == "over_limit_within_tolerance":
        approver = ev["approver"]
        escalations.append((approver, f"The amount (Rs {ev['per_unit_amount']:,.0f} {unit}) is slightly above "
                                      f"the limit of Rs {ev['limit']:,.0f} {unit}; {approver} approval is needed."))
    elif ev.get("approver"):
        escalations.append((ev["approver"], "This type of expense needs prior approval."))

    remaining = _to_float(budget.get("remaining")) or 0.0
    if amount > remaining:
        escalations.append(("Finance", f"The claim exceeds the remaining monthly budget "
                                       f"(Rs {remaining:,.0f} left)."))
        cites.add("GEN-005")

    authority = ev.get("authority")
    if authority is None:
        escalations.append((HUMAN, "No higher approver is available for this claimant."))
        cites.add("GEN-003")
    elif authority != "Manager":
        escalations.append((authority, f"At Rs {amount:,.0f} this claim needs {authority} approval."))
        cites |= {"GEN-001"} | ({"GEN-003"} if role != "Employee" else set())

    if escalations:
        rank = {r["role"]: r["rank"] for r in onto.roles()}
        target = max(escalations, key=lambda e: rank.get(e[0], 99))[0]
        return _result(state, "escalate", [e[1] for e in escalations], cites, escalate_to=target)
    return _result(state, "approve", ["The claim is within policy limits and your remaining budget."], cites)


def record_claim(state: ClaimState, deps: AgentDeps) -> dict[str, Any]:
    claim = state["claim"]
    result = deps.tools.submit_claim(
        employee_id=state["employee_id"], category=claim["category"], amount=claim["amount"],
        vendor=claim.get("vendor") or "unknown",
        claim_date=claim.get("claim_date") or date.today().isoformat(),
        description=claim.get("description") or "",
    )
    if "error" in result:
        return _escalate_human(state, f"tool_error:submit_claim:{result['error']}")
    return {"claim_id": result.get("claim_id")}


def fallback_message(state: ClaimState) -> str:
    decision = state.get("decision")
    claim = state.get("claim") or {}
    subject = f"Your claim for Rs {claim['amount']:,.0f}" if claim.get("amount") else "Your claim"
    reasons = " ".join(state.get("reasons", []))
    cites = state.get("citations", [])
    tag = f" [{', '.join(cites)}]" if cites else ""
    if decision == "needs_info":
        return "I need a bit more information to process this claim: " + "; ".join(state.get("missing", [])) + "."
    if decision == "approve":
        return f"{subject} is approved. {reasons}{tag}"
    if decision == "reject":
        return f"{subject} cannot be reimbursed. {reasons}{tag}"
    return f"{subject} has been escalated to {state.get('escalate_to') or HUMAN} for approval. {reasons}{tag}"


def draft_response(state: ClaimState, deps: AgentDeps) -> dict[str, Any]:
    passages = state.get("policy_passages", [])
    required = set(state.get("citations", []))
    allowed = required | {cid for p in passages for cid in p["clause_ids"]}
    prompt = DRAFT_PROMPT.format(
        decision=state.get("decision"),
        escalate_to=state.get("escalate_to") or "n/a",
        reasons="\n".join(f"- {r}" for r in state.get("reasons", [])) or "- none",
        missing=", ".join(state.get("missing", [])) or "none",
        passages="\n".join(f"[{', '.join(p['clause_ids'])}] {p['text']}" for p in passages) or "none",
        allowed=", ".join(sorted(allowed)) or "none",
    )
    try:
        text = deps.llm_call(prompt).strip()
    except Exception:
        text = ""
    cited = set(CLAUSE_RE.findall(text))
    # Guardrail: keep the model's wording only if it cites nothing outside the allowed set
    # and (when the decision has supporting clauses) cites at least one of them.
    if not text or not cited <= allowed or (required and not cited & required):
        text = fallback_message(state)
    return {"final_message": text}