from pathlib import Path

from servebench.quality import ABSTAIN, GoldItem, check, load_gold, parse_verdict, summarize_judgments

DATA = Path(__file__).resolve().parent.parent / "data"


def item(**kw):
    base = dict(id="x", question="q", reference="r", must_include=[], must_not_include=[], answerable=True)
    base.update(kw)
    return GoldItem(**base)


def test_gold_set_loads_and_has_unanswerable_cases():
    items = load_gold(DATA / "gold.jsonl")
    assert len(items) >= 15
    assert any(not i.answerable for i in items)


def test_reference_answers_pass_their_own_checks():
    for i in load_gold(DATA / "gold.jsonl"):
        answer = i.reference if i.answerable else ABSTAIN
        ok, problems = check(answer, i)
        assert ok, (i.id, problems)


def test_contradiction_fails_even_with_required_facts():
    i = item(must_include=[r"1\.5\s?%"], must_not_include=["committed capital"])
    ok, problems = check("1.5% on committed capital", i)
    assert not ok and any("contradicts" in p for p in problems)


def test_answering_an_unanswerable_question_fails():
    ok, _ = check("The auditor is Smith & Co.", item(answerable=False))
    assert not ok


def test_declining_an_answerable_question_fails():
    ok, _ = check(ABSTAIN, item(must_include=["20"]))
    assert not ok


def test_parse_verdict_handles_noise():
    assert parse_verdict('Sure. {"winner": "2", "reason": "x"}') == "2"
    assert parse_verdict("no json") == "invalid"


def test_position_bias_becomes_ties():
    # A judge that always prefers Response 1 favours A in one order and B in the other.
    rows = [{"winner": "tie", "position_consistent": False}] * 5
    s = summarize_judgments(rows)
    assert s["ties"] == 5 and s["position_consistency"] == 0.0
