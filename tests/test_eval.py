"""Eval harness tests. The oracle run is an offline regression test for the decision logic:
if a change to the ontology or the rules flips any golden decision, CI fails."""
from policypilot.eval.attribution import attribute_failure
from policypilot.eval.compare_models import compare
from policypilot.eval.run_eval import (
    DECISIONS, OracleLLM, evaluate_cases, grade, load_golden, no_search, summarize,
)
from policypilot.knowledge.chunking import load_clauses
from policypilot.knowledge.ontology import PolicyOntology

ONTO = PolicyOntology()
CASES = load_golden()


def test_golden_file_is_well_formed():
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids)) and len(CASES) >= 40
    for c in CASES:
        assert c["expected_decision"] in DECISIONS and c["text"] and "parsed" in c
    assert {c["expected_decision"] for c in CASES} == set(DECISIONS)


def test_golden_expected_clauses_exist_in_policy_files():
    known = {c.clause_id for c in load_clauses()}
    for c in CASES:
        assert set(c["expected_clauses"]) <= known, c["id"]


def test_oracle_run_matches_every_golden_case():
    results = evaluate_cases(CASES, lambda case: OracleLLM(case["parsed"]), ONTO, no_search)
    failures = [(r["id"], r["expected_decision"], r["expected_escalate_to"], r["decision"],
                 r["escalate_to"], r["cause"], r["detail"]) for r in results if not r["passed"]]
    assert not failures, failures


CASE = {"expected_decision": "approve", "expected_clauses": ["TRV-004"],
        "parsed": {"category": "Hotel", "amount": 11000, "units": 2, "city": "Bengaluru"}}
CLAIM = {"category": "Hotel", "amount": 11000.0, "units": 2.0, "city": "Bengaluru"}


def test_attribution_tool_error():
    state = {"decision": "escalate", "claim": CLAIM, "errors": ["tool_error:get_employee:service_unavailable"]}
    assert attribute_failure(CASE, state)[0] == "tool"


def test_expected_tool_outage_is_not_blamed_on_the_tool():
    case = {**CASE, "tool_outage": True, "expected_decision": "escalate"}
    state = {"decision": "approve", "claim": CLAIM, "errors": ["tool_error:get_employee:service_unavailable"]}
    assert attribute_failure(case, state) == ("agent", "logic")


def test_attribution_llm_or_parse_failure():
    state = {"decision": "needs_info", "errors": ["parse_failed:no JSON object found"]}
    assert attribute_failure(CASE, state) == ("agent", "llm_or_parse")


def test_attribution_extraction_error():
    state = {"decision": "reject", "claim": {**CLAIM, "category": "Alcohol"}, "errors": []}
    assert attribute_failure(CASE, state) == ("agent", "extraction:category")


def test_attribution_missing_citation_is_a_data_problem():
    state = {"decision": "approve", "claim": CLAIM, "citations": [], "errors": []}
    assert attribute_failure(CASE, state) == ("data", "missing_clause:TRV-004")


def test_attribution_wrong_decision_with_good_inputs_is_agent_logic():
    state = {"decision": "reject", "claim": CLAIM, "citations": ["TRV-004"], "errors": []}
    assert attribute_failure(CASE, state) == ("agent", "logic")


def test_grade_requires_decision_target_and_clauses():
    case = {"id": "x", "text": "t", "expected_decision": "escalate", "expected_escalate_to": "Manager",
            "expected_clauses": ["TRV-005"]}
    ok = {"decision": "escalate", "escalate_to": "Manager", "citations": ["TRV-005", "GEN-002"]}
    assert grade(case, ok)["passed"] is True
    assert grade(case, {**ok, "escalate_to": "Director"})["passed"] is False
    assert grade(case, {**ok, "citations": []})["passed"] is False


def test_summarize_counts_and_causes():
    results = [
        {"passed": True, "decision_ok": True, "target_ok": True, "clauses_ok": True,
         "expected_decision": "approve", "expected_clauses": ["A"], "cause": None},
        {"passed": False, "decision_ok": False, "target_ok": True, "clauses_ok": True,
         "expected_decision": "escalate", "expected_clauses": [], "cause": "agent"},
    ]
    s = summarize(results)
    assert s["total"] == 2 and s["passed"] == 1 and s["accuracy"] == 0.5
    assert s["failures_by_cause"] == {"agent": 1}
    assert s["by_decision"]["escalate"] == {"total": 1, "correct": 0}


def test_compare_finds_regressions_and_improvements():
    base = [{"id": "a", "passed": True}, {"id": "b", "passed": False}, {"id": "c", "passed": True}]
    cand = [{"id": "a", "passed": False}, {"id": "b", "passed": True}, {"id": "c", "passed": True}]
    diff = compare(base, cand)
    assert diff["regressions"] == ["a"] and diff["improvements"] == ["b"]
    assert abs(diff["baseline_accuracy"] - 2 / 3) < 1e-9


def test_attribution_vendor_extraction_error():
    case = {"expected_decision": "reject", "expected_clauses": ["GEN-004"],
            "parsed": {"category": "Hotel", "amount": 11000, "units": 2, "city": "Bengaluru", "vendor": "Taj"}}
    state = {"decision": "approve", "claim": {**CLAIM, "vendor": "ITC"}, "citations": [], "errors": []}
    assert attribute_failure(case, state) == ("agent", "extraction:vendor")
    ok_state = {"decision": "approve", "claim": {**CLAIM, "vendor": "The Taj Hotel"}, "citations": [], "errors": []}
    assert attribute_failure(case, ok_state) == ("agent", "logic")