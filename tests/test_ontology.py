import re
from pathlib import Path

from policypilot.knowledge.ontology import PolicyOntology

ONTO = PolicyOntology()
POLICY_DIR = Path(__file__).resolve().parents[1] / "data" / "policies"


def test_categories_include_expected_leaves():
    cats = ONTO.categories()
    for name in ["Hotel", "ClientDinner", "Peripheral", "Alcohol", "SoftwareSubscription"]:
        assert name in cats
    assert "Travel" not in cats  # parents are not leaves


def test_resolve_is_forgiving():
    assert ONTO.resolve("client dinner") == ONTO.resolve("ClientDinner")
    assert ONTO.resolve("HOTEL") is not None
    assert ONTO.resolve("spaceship") is None


def test_hotel_limit_by_city_tier():
    assert ONTO.limit_for("Hotel", "Bengaluru")["amount"] == 6000
    assert ONTO.limit_for("Hotel", "bengaluru")["amount"] == 6000
    assert ONTO.limit_for("Hotel", "Mysuru")["amount"] == 4000


def test_hotel_without_city_asks_for_it():
    assert ONTO.limit_for("Hotel")["needs_city"] is True


def test_inheritance_from_parent_classes():
    facts = ONTO.facts_for("Hotel")
    assert facts["submissionDeadlineDays"] == 30      # from Travel
    assert facts["receiptRequiredAbove"] == 500       # from ExpenseCategory
    assert {"TRV-004", "TRV-005", "TRV-008", "GEN-002"} <= set(facts["sourceClause"])


def test_hotel_tolerance_boundaries():
    assert ONTO.evaluate_amount("Hotel", 6000, "Bengaluru")["status"] == "within_limit"
    mid = ONTO.evaluate_amount("Hotel", 7500, "Bengaluru")
    assert mid["status"] == "over_limit_within_tolerance" and mid["approver"] == "Manager"
    over = ONTO.evaluate_amount("Hotel", 7501, "Bengaluru")
    assert over["status"] == "over_limit" and over["approver"] == "Director"


def test_non_reimbursable_and_restricted():
    assert ONTO.evaluate_amount("Alcohol", 500)["status"] == "not_reimbursable"
    assert ONTO.evaluate_amount("PersonalSoftware", 100)["status"] == "not_reimbursable"
    gov = ONTO.evaluate_amount("GovernmentOfficialEntertainment", 1000)
    assert gov["status"] == "restricted" and gov["approver"] == "Finance"


def test_client_dinner_needs_manager_preapproval():
    r = ONTO.evaluate_amount("ClientDinner", 2000)
    assert r["status"] == "within_limit" and r["approver"] == "Manager"
    assert ONTO.evaluate_amount("ClientDinner", 2600)["status"] == "over_limit"


def test_approver_for_amount_respects_no_self_approval():
    assert ONTO.approver_for_amount(20000, "Employee") == "Manager"
    assert ONTO.approver_for_amount(30000, "Employee") == "Director"
    assert ONTO.approver_for_amount(20000, "Manager") == "Director"
    assert ONTO.approver_for_amount(150000, "Employee") == "Finance"


def test_every_clause_in_ontology_exists_in_policy_files():
    ids = set()
    for f in POLICY_DIR.glob("*.md"):
        ids |= set(re.findall(r"^## ([A-Z]{3}-\d{3})", f.read_text(encoding="utf-8"), re.M))
    missing = ONTO.all_clause_ids() - ids
    assert not missing, f"ontology cites unknown clauses: {missing}"


def test_unknown_category_returns_none():
    assert ONTO.facts_for("spaceship") is None
    assert ONTO.evaluate_amount("spaceship", 1)["status"] == "unknown_category"


def test_every_leaf_category_has_a_description():
    descriptions = ONTO.category_descriptions()
    assert set(descriptions) == set(ONTO.categories())
    assert all(len(d) > 10 for d in descriptions.values())