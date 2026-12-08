from policypilot.knowledge.chunking import (
    chunk_by_clause, chunk_grouped, chunk_windows, load_clauses, make_chunks,
)

CLAUSES = load_clauses()


def test_loads_all_clauses_with_unique_ids():
    ids = [c.clause_id for c in CLAUSES]
    assert len(ids) == len(set(ids))
    assert len(ids) >= 30
    hotel = next(c for c in CLAUSES if c.clause_id == "TRV-004")
    assert "6,000" in hotel.body and hotel.category == "travel"


def test_clause_chunking_is_one_to_one():
    chunks = chunk_by_clause(CLAUSES)
    assert len(chunks) == len(CLAUSES)
    assert all(len(c.clause_ids) == 1 for c in chunks)


def test_grouped_chunks_cover_every_clause_once_and_respect_size():
    chunks = chunk_grouped(CLAUSES, 400)
    seen = [cid for c in chunks for cid in c.clause_ids]
    assert sorted(seen) == sorted(c.clause_id for c in CLAUSES)
    for c in chunks:
        assert len(c.clause_ids) == 1 or len(c.text) <= 400


def test_grouped_chunks_never_cross_files():
    prefix_to_cat = {c.clause_id[:3]: c.category for c in CLAUSES}
    for chunk in chunk_grouped(CLAUSES, 800):
        assert {prefix_to_cat[cid[:3]] for cid in chunk.clause_ids} == {chunk.category}


def test_windows_cover_every_clause_and_stay_within_size():
    chunks = chunk_windows(CLAUSES, 200)
    assert all(len(c.text) <= 200 for c in chunks)
    covered = {cid for c in chunks for cid in c.clause_ids}
    assert covered == {c.clause_id for c in CLAUSES}


def test_windows_overlap():
    travel = [c for c in chunk_windows(CLAUSES, 200) if c.category == "travel"]
    assert travel[0].text[-20:] in travel[1].text


def test_make_chunks_rejects_unknown_strategy():
    try:
        make_chunks(CLAUSES, "sentence:3")
    except ValueError:
        return
    raise AssertionError("expected ValueError")