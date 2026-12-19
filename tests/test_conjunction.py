from biasbench.experiments import conjunction as cj


def test_design():
    conds = list(cj.conditions())
    assert len(conds) == 13 * 2 * 2 * 2 * 2
    assert len({c["cond_id"] for c in conds}) == len(conds)
    for c in conds:
        assert c["conj_label"] in c["label_choices"]
        single, conj = cj.statements(c["item"], c["conjunct"])
        first, second = c["label_choices"]
        assert f"{first}: " in c["prompt"] and f"{second}: " in c["prompt"]
        # the conjunction is printed next to its label
        assert f"{c['conj_label']}: {conj}" in c["prompt"]


def test_score():
    c = next(x for x in cj.conditions() if x["order"] == "conj_first" and x["labels"] == "letters")
    assert cj.score(c, "A") == 1 and cj.score(c, "B") == 0 and cj.score(c, None) is None
