from policypilot.knowledge.chunking import load_clauses
from policypilot.knowledge.facts import (
    agent_rule_facts, facts_from_clauses, load_all_facts, split_sentences,
)


def test_split_sentences_handles_indian_number_format():
    body = "Directors can approve up to Rs 1,00,000. Claims above Rs 1,00,000 need Finance approval."
    assert len(split_sentences(body)) == 2


def test_every_clause_yields_at_least_one_fact():
    clauses = load_clauses()
    covered = {f.clause_id for f in facts_from_clauses(clauses)}
    assert covered == {c.clause_id for c in clauses}


def test_fact_ids_are_unique_and_agent_rules_included():
    facts = load_all_facts()
    ids = [f.fact_id for f in facts]
    assert len(ids) == len(set(ids))
    assert len(agent_rule_facts()) == 5
    assert all(f.clause_id is None for f in agent_rule_facts())