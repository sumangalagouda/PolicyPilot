import json

from policypilot.knowledge.chunking import load_clauses
from policypilot.config import DATA_DIR

QUESTIONS = [
    json.loads(line)
    for line in (DATA_DIR / "retrieval_questions.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]


def test_thirty_questions():
    assert len(QUESTIONS) == 30


def test_expected_clauses_exist():
    ids = {c.clause_id for c in load_clauses()}
    for q in QUESTIONS:
        assert set(q["expected_clauses"]) <= ids, q["question"]


def test_every_clause_family_is_covered():
    prefixes = {cid[:3] for q in QUESTIONS for cid in q["expected_clauses"]}
    assert prefixes == {"TRV", "MEL", "CLE", "SFT", "TRN", "EQP", "GEN"}