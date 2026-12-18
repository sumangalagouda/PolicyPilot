"""Shared state passed between graph nodes."""
from typing import Any, Literal, Optional, TypedDict


class ClaimState(TypedDict, total=False):
    raw_text: str
    employee_id: str
    claim: dict[str, Any]              # category, amount, units, city, vendor, claim_date, has_receipt
    employee: dict[str, Any]
    budget: dict[str, Any]
    past_claims: list[dict[str, Any]]
    ontology_eval: dict[str, Any]
    policy_passages: list[dict[str, Any]]
    decision: Literal["approve", "reject", "escalate", "needs_info"]
    escalate_to: Optional[str]
    reasons: list[str]
    missing: list[str]
    citations: list[str]
    escalation_ticket: dict[str, Any]
    claim_id: int
    final_message: str
    errors: list[str]