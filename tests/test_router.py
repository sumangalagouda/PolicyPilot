import json
import tempfile
from pathlib import Path

from policypilot.knowledge.facts import Fact, load_all_facts
from policypilot.knowledge.router import (
    DESTINATIONS, KnowledgeRouter, build_prompt, compare_with_labels, load_labels,
    parse_decision, summarize, write_logs,
)

FACT = Fact("TRV-004-0", "Hotel stays are reimbursed up to Rs 6,000 per night.", "TRV-004",
            "Hotel limits", "policy")
GOOD = '{"destination": "ontology", "reasoning": "A numeric limit.", "confidence": 0.9}'


class FakeLLM:
    """Returns queued replies in order; an Exception in the queue is raised."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def __call__(self, prompt: str) -> str:
        self.calls += 1
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply


def make_router(llm, **kw):
    return KnowledgeRouter(llm, retry_base_seconds=0, **kw)


def raises_value_error(raw: str) -> bool:
    try:
        parse_decision(raw)
    except ValueError:
        return True
    return False


def test_parse_plain_json():
    assert parse_decision(GOOD) == ("ontology", "A numeric limit.", 0.9)


def test_parse_json_inside_fences_and_prose():
    raw = "Sure!\n```json\n" + GOOD + "\n```\nHope that helps."
    assert parse_decision(raw)[0] == "ontology"


def test_parse_rejects_bad_output():
    assert raises_value_error("no json here")
    assert raises_value_error('{"destination": "database", "reasoning": "x", "confidence": 0.9}')
    assert raises_value_error('{"destination": "rag", "reasoning": "", "confidence": 0.9}')
    assert raises_value_error('{"destination": "rag", "reasoning": "x"}')


def test_confidence_is_clamped():
    assert parse_decision('{"destination": "rag", "reasoning": "x", "confidence": 7}')[2] == 1.0


def test_high_confidence_not_flagged_low_confidence_flagged():
    ok = make_router(FakeLLM([GOOD])).route(FACT)
    assert ok.destination == "ontology" and ok.needs_review is False
    low = make_router(FakeLLM(['{"destination": "rag", "reasoning": "torn", "confidence": 0.4}'])).route(FACT)
    assert low.needs_review is True


def test_unparseable_twice_falls_back_to_review():
    llm = FakeLLM(["garbage"])
    d = make_router(llm).route(FACT)
    assert d.destination == "rag" and d.needs_review and d.confidence == 0.0
    assert llm.calls == 2


def test_bad_format_then_good_format_succeeds():
    llm = FakeLLM(["garbage", GOOD])
    d = make_router(llm).route(FACT)
    assert d.destination == "ontology" and llm.calls == 2


def test_transient_llm_error_is_retried():
    llm = FakeLLM([RuntimeError("rate limited"), GOOD])
    d = make_router(llm).route(FACT)
    assert d.destination == "ontology" and llm.calls == 2


def test_persistent_llm_error_is_raised():
    llm = FakeLLM([RuntimeError("down")])
    try:
        make_router(llm).route(FACT)
    except RuntimeError:
        assert llm.calls == 3
        return
    raise AssertionError("expected RuntimeError")


def test_prompt_contains_fact_and_title():
    p = build_prompt(FACT)
    assert FACT.text in p and "Hotel limits" in p and "ontology" in p


def test_route_all_preserves_order_and_summarizes():
    facts = [Fact(f"X-{i}", f"fact {i}", None, "t", "agent_rule") for i in range(3)]
    ds = make_router(FakeLLM([GOOD])).route_all(facts)
    assert [d.fact_id for d in ds] == ["X-0", "X-1", "X-2"]
    s = summarize(ds)
    assert s["total"] == 3 and s["ontology"] == 3 and s["needs_review"] == 0


def test_write_logs_creates_jsonl_and_open_questions():
    low = '{"destination": "rag", "reasoning": "torn between rag and ontology", "confidence": 0.5}'
    ds = make_router(FakeLLM([GOOD, low])).route_all(
        [FACT, Fact("TRV-003-1", "Late bookings need approval.", "TRV-003", "Advance booking", "policy")]
    )
    with tempfile.TemporaryDirectory() as tmp:
        log, questions = Path(tmp) / "log.jsonl", Path(tmp) / "open.md"
        write_logs(ds, log, questions)
        rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 2 and rows[0]["destination"] == "ontology"
        text = questions.read_text(encoding="utf-8")
        assert "TRV-003-1" in text and "TRV-004-0" not in text


def test_labels_reference_real_facts_and_cover_all_destinations():
    labels = load_labels()
    ids = {f.fact_id for f in load_all_facts()}
    assert set(labels) <= ids
    assert set(labels.values()) == set(DESTINATIONS)
    assert all(list(labels.values()).count(d) >= 3 for d in DESTINATIONS)


def test_compare_with_labels_reports_disagreements():
    ds = make_router(FakeLLM([GOOD])).route_all([FACT])
    rate, wrong = compare_with_labels(ds, {"TRV-004-0": "rag"})
    assert rate == 0.0 and wrong[0][1] == "rag"
    rate, wrong = compare_with_labels(ds, {"TRV-004-0": "ontology"})
    assert rate == 1.0 and not wrong