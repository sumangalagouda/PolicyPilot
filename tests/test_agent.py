"""Agent tests: fake LLM, fake tools, fake search. They run offline and fast."""
import json

from policypilot.agent.graph import build_graph, run_claim
from policypilot.agent.nodes import AgentDeps
from policypilot.knowledge.ontology import PolicyOntology

ONTO = PolicyOntology()

EMPLOYEES = {
    "E101": {"employee_id": "E101", "name": "Asha Rao", "role": "Employee", "department": "Engineering", "manager_id": "M201"},
    "E104": {"employee_id": "E104", "name": "Rohan Desai", "role": "Employee", "department": "Sales", "manager_id": "M202"},
    "M201": {"employee_id": "M201", "name": "Priya Menon", "role": "Manager", "department": "Engineering", "manager_id": "D301"},
}
REMAINING = {"E101": 28000, "E104": 8000, "M201": 82000}


class FakeTools:
    def __init__(self, past_claims=None, down=False):
        self.past_claims = past_claims or []
        self.down = down
        self.calls = []
        self.submitted = []

    def _guard(self, name, employee_id):
        self.calls.append(name)
        if self.down:
            return {"error": "service_unavailable", "detail": "down", "retryable": True}
        if employee_id not in EMPLOYEES:
            return {"error": "not_found", "detail": "employee not found", "retryable": False}
        return None

    def get_employee(self, employee_id):
        return self._guard("get_employee", employee_id) or EMPLOYEES[employee_id]

    def get_budget(self, employee_id):
        return self._guard("get_budget", employee_id) or {
            "employee_id": employee_id, "remaining": REMAINING[employee_id]}

    def list_claims(self, employee_id):
        return self._guard("list_claims", employee_id) or {"claims": self.past_claims}

    def submit_claim(self, **kwargs):
        self.submitted.append(kwargs)
        return {"claim_id": 7, "status": "submitted", **kwargs}


class FakeLLM:
    def __init__(self, parsed, draft="", parse_raises=False):
        self.parsed, self.draft, self.parse_raises = parsed, draft, parse_raises
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if "extract structured data" in prompt:
            if self.parse_raises:
                raise RuntimeError("llm down")
            return self.parsed if isinstance(self.parsed, str) else json.dumps(self.parsed)
        return self.draft


def fake_search(query, k):
    return [{"clause_ids": ["TRV-004"], "text": "Hotel stays are reimbursed up to Rs 6,000 per night."}]


def hotel(amount, units=2, city="Bengaluru", **extra):
    return {"category": "Hotel", "amount": amount, "units": units, "city": city,
            "vendor": "Taj", "claim_date": "2026-11-20", "has_receipt": True, **extra}


def run(parsed, employee="E101", tools=None, draft="", search=fake_search, submit=False, **kw):
    deps = AgentDeps(FakeLLM(parsed, draft, **kw), tools or FakeTools(), ONTO, search, submit)
    return run_claim(build_graph(deps), "claim text", employee)


def test_compliant_hotel_is_approved_with_citation():
    s = run(hotel(11000))
    assert s["decision"] == "approve"
    assert "TRV-004" in s["citations"]
    assert s["final_message"]


def test_slightly_over_limit_escalates_to_manager():
    s = run(hotel(15000))  # Rs 7,500 per night: exactly 25% over the Rs 6,000 limit
    assert s["decision"] == "escalate" and s["escalate_to"] == "Manager"
    assert s["escalation_ticket"]["to"] == "Manager"


def test_far_over_limit_escalates_to_director():
    s = run(hotel(16000))  # Rs 8,000 per night
    assert s["decision"] == "escalate" and s["escalate_to"] == "Director"


def test_alcohol_is_rejected():
    s = run({"category": "Alcohol", "amount": 800, "units": 1, "has_receipt": True})
    assert s["decision"] == "reject" and "MEL-002" in s["citations"]


def test_over_limit_without_approver_is_rejected():
    s = run({"category": "LocalTransport", "amount": 2000, "units": 1, "has_receipt": True})
    assert s["decision"] == "reject" and "TRV-006" in s["citations"]


def test_restricted_category_goes_to_finance():
    s = run({"category": "GovernmentOfficialEntertainment", "amount": 1000, "units": 1})
    assert s["decision"] == "escalate" and s["escalate_to"] == "Finance"


def test_client_dinner_needs_manager_preapproval():
    s = run({"category": "ClientDinner", "amount": 2000, "units": 1, "has_receipt": True})
    assert s["decision"] == "escalate" and s["escalate_to"] == "Manager"


def test_manager_cannot_self_approve():
    s = run({"category": "Peripheral", "amount": 4000, "units": 1, "has_receipt": True}, employee="M201")
    assert s["decision"] == "escalate" and s["escalate_to"] == "Director"
    assert "GEN-003" in s["citations"]


def test_over_budget_escalates_to_finance():
    s = run(hotel(11000), employee="E104")  # only Rs 8,000 budget left
    assert s["decision"] == "escalate" and s["escalate_to"] == "Finance"
    assert "GEN-005" in s["citations"]


def test_duplicate_claim_is_rejected():
    past = [{"claim_id": 3, "amount": 11000, "vendor": "Taj", "claim_date": "2026-11-20"}]
    s = run(hotel(11000), tools=FakeTools(past_claims=past))
    assert s["decision"] == "reject" and s["citations"] == ["GEN-004"]


def test_missing_city_asks_for_it():
    s = run(hotel(10000, city=None))
    assert s["decision"] == "needs_info" and "city" in s["missing"][0]


def test_missing_receipt_asks_for_it():
    s = run(hotel(11000, has_receipt=False))
    assert s["decision"] == "needs_info" and "receipt" in s["missing"][0]


def test_missing_amount_stops_before_any_tool_call():
    tools = FakeTools()
    s = run({"category": "Hotel", "amount": None}, tools=tools)
    assert s["decision"] == "needs_info" and tools.calls == []


def test_unparseable_llm_output_asks_for_clearer_description():
    s = run("I could not understand that")
    assert s["decision"] == "needs_info" and any("parse_failed" in e for e in s["errors"])


def test_llm_outage_escalates_to_human():
    s = run({}, parse_raises=True)
    assert s["decision"] == "escalate" and s["escalate_to"] == "Human reviewer"


def test_unknown_employee_needs_valid_id():
    s = run(hotel(11000), employee="E999")
    assert s["decision"] == "needs_info" and "employee ID" in s["missing"][0]


def test_tool_outage_escalates_to_human():
    s = run(hotel(11000), tools=FakeTools(down=True))
    assert s["decision"] == "escalate" and s["escalate_to"] == "Human reviewer"
    assert any(e.startswith("tool_error") for e in s["errors"])


def test_rag_failure_does_not_block_the_decision():
    def broken(query, k):
        raise RuntimeError("index offline")

    s = run(hotel(11000), search=broken)
    assert s["decision"] == "approve" and any("rag_error" in e for e in s["errors"])


def test_draft_with_invented_clause_falls_back_to_template():
    s = run(hotel(11000), draft="Approved, see [XYZ-999].")
    assert "XYZ-999" not in s["final_message"] and "TRV-004" in s["final_message"]


def test_good_draft_is_kept():
    msg = "Your hotel claim is approved because it is within the nightly limit [TRV-004]."
    assert run(hotel(11000), draft=msg)["final_message"] == msg


def test_approved_claim_is_recorded_only_when_enabled():
    tools = FakeTools()
    assert run(hotel(11000), tools=tools, submit=False).get("claim_id") is None and tools.submitted == []
    s = run(hotel(11000), tools=tools, submit=True)
    assert s["claim_id"] == 7 and len(tools.submitted) == 1
    assert tools.submitted[0]["category"] == "Hotel"


def test_duplicate_detection_tolerates_vendor_wording():
    past = [{"claim_id": 3, "amount": 11000, "vendor": "Taj", "claim_date": "2026-11-20"}]
    s = run(hotel(11000, vendor="The Taj Hotel Bengaluru"), tools=FakeTools(past_claims=past))
    assert s["decision"] == "reject" and s["citations"] == ["GEN-004"]


def test_different_vendor_is_not_a_duplicate():
    past = [{"claim_id": 3, "amount": 11000, "vendor": "Taj", "claim_date": "2026-11-20"}]
    s = run(hotel(11000, vendor="ITC Gardenia"), tools=FakeTools(past_claims=past))
    assert s["decision"] == "approve"


def test_parse_prompt_lists_category_descriptions():
    llm = FakeLLM(hotel(11000))
    deps = AgentDeps(llm, FakeTools(), ONTO, fake_search, False)
    run_claim(build_graph(deps), "claim text", "E101")
    prompt = llm.prompts[0]
    assert "- Peripheral:" in prompt and "- ITProcuredEquipment:" in prompt