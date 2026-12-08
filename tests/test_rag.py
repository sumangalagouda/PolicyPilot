"""Plumbing tests with a fake, offline embedder (no model download needed)."""
import re
import zlib

from policypilot.knowledge.chunking import chunk_by_clause, load_clauses
from policypilot.knowledge.experiments import evaluate
from policypilot.knowledge.rag import PolicyIndex

DIM = 512


def fake_embed(texts: list[str]) -> list[list[float]]:
    out = []
    for t in texts:
        v = [0.0] * DIM
        for w in re.findall(r"[a-z0-9]+", t.lower()):
            v[zlib.crc32(w.encode()) % DIM] += 1.0
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        out.append([x / norm for x in v])
    return out


INDEX = PolicyIndex(chunk_by_clause(load_clauses()), fake_embed)


def test_search_returns_chunk_metadata():
    hits = INDEX.search("alcohol", k=3)
    assert len(hits) == 3
    assert {"chunk_id", "text", "clause_ids", "category", "distance"} <= set(hits[0])


def test_alcohol_query_finds_the_alcohol_clause():
    hits = INDEX.search("can I expense alcohol", k=3)
    assert any("MEL-002" in h["clause_ids"] for h in hits)


def test_category_filter():
    hits = INDEX.search("limit per day", k=5, category="meals")
    assert hits and all(h["category"] == "meals" for h in hits)


def test_evaluate_is_monotonic_in_k():
    qs = [
        {"question": "can I expense alcohol", "expected_clauses": ["MEL-002"]},
        {"question": "hotel per night limit in Tier-1 cities", "expected_clauses": ["TRV-004"]},
    ]
    m = evaluate(INDEX, qs)
    assert m["hit@1"] <= m["hit@3"] <= m["hit@5"] <= 1.0
    assert 0.0 <= m["mrr"] <= 1.0
    assert m["hit@5"] > 0