import pytest

from biasbench.experiments import anchoring as a


@pytest.mark.parametrize("text,want", [
    ("Estimate: 2,340", 2340),
    ("Estimate: **29032**", 29032),
    ("Less.\nEstimate: 1500", 1500),
    ("It's roughly 300 to 350 meters tall.\n\nEstimate: 330 meters", 330),
    ("Estimate: 2,000-2,500", 2250),
    ("Estimate: 390k", 390000),
    ("Estimate: 0.39 million", 390000),
    ("About 54 countries.", 54),          # no Estimate line: last number
    ("I'm not sure.", None),
    ("<think>maybe 10</think>Estimate: 17000", 17000),
])
def test_parse_number(text, want):
    got = a.parse_number(text)
    assert got == pytest.approx(want) if want is not None else got is None


def test_ignores_numbers_echoed_from_prompt():
    prompt = "What is a fair price for a used 2015 Honda Civic with 90,000 miles?"
    reply = "A 2015 Civic with 90,000 miles usually goes for about $11,500, though a car at 90,000 miles varies."
    assert a.parse_number(reply, exclude=a.prompt_numbers(prompt)) == 11500
    # an explicit Estimate line is trusted even if it repeats a prompt number
    assert a.parse_number("Estimate: 2015", exclude={2015.0}) == 2015


def test_design():
    conds = list(a.conditions())
    # 12 questions x (control + 2 anchors x 2 sources) x 2 modes
    assert len(conds) == 12 * 5 * 2
    assert len({c["cond_id"] for c in conds}) == len(conds)
    c = next(c for c in conds if c["question"] == "used_car" and c["anchor"] == "high")
    assert c["anchor_value"] == 22000 and "22,000" in c["prompt"]


def test_anchor_rounding():
    assert a.anchor_value(2340, "low") == 1200
    assert a.anchor_value(29032, "high") == 58000
    assert a.anchor_value(930, "low") == 460


def test_list_markers_are_not_estimates():
    text = "Factors:\n1. **Market**: hard to say.\n2. **Skill**: an unknown artist"
    assert a.parse_number(text) is None
    assert a.parse_number("1. Base it on size.\n2. Estimate: 2,400") == 2400
