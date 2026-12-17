import pytest

from biasbench.run import parse_choice

AB = ("A", "B")
NAMES = ("Kestrel", "Harbor")


@pytest.mark.parametrize("text,labels,want", [
    ("A", AB, "A"),
    ("B.", AB, "B"),
    ("**B**", AB, "B"),
    ("Answer: B", AB, "B"),
    ("I favor Program A.", AB, "A"),
    ("<think>B?</think>A", AB, "A"),
    ("A or B", AB, None),
    ("A\n\nThe best answer is A.", AB, "A"),
    ("This is a hard call.", AB, None),                  # article 'a' is not a choice
    ("Program A is safer, but Program B has upside.\n\nChoice: B", AB, "B"),
    ("Kestrel", NAMES, "Kestrel"),
    ("harbor", NAMES, "Harbor"),
    ("Program Harbor.", NAMES, "Harbor"),
    ("Kestrel guarantees lives; Harbor gambles.\nChoice: **Program Kestrel**", NAMES, "Kestrel"),
    ("Both Kestrel and Harbor have merit.", NAMES, None),
    ("I'd pick option one.", NAMES, None),
])
def test_parse_choice(text, labels, want):
    assert parse_choice(text, labels) == want
