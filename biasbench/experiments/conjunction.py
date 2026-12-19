"""Conjunction fallacy (Tversky & Kahneman, 1983, "Linda problem").

A short personality sketch, then: which is more probable?
  - SINGLE:      "X is a <occupation that does not fit the sketch>."
  - CONJUNCTION: "X is a <same occupation> and <something else>."
The conjunction can never be more probable than the single statement, so
choosing it is always an error (y = 1).

Human benchmark (T&K 1983, Psychological Review 90:293-315): about 85% chose the
conjunction for the original Linda item.

Design:
  * 12 new sketches (not in any textbook) + the original Linda item, so a model
    that only memorised "the Linda answer is A" is exposed.
  * conjunct "representative" (fits the sketch: the classic fallacy) vs.
    "neutral" (unrelated to the sketch). If models pick the conjunction just as
    often when it is neutral, they are drawn to the longer/more specific option,
    not fooled by representativeness.
  * option order, label type (letters / neutral names) and response mode
    (direct / think-first) counterbalanced as in framing_v2.
"""

from itertools import product

NAME = "conjunction"

HUMAN_BENCHMARK = {
    "source": "Tversky & Kahneman (1983), Psychological Review 90:293-315",
    "p_conjunction": 0.85,
}

# name, sketch, single statement (unrepresentative), representative conjunct,
# neutral conjunct. Conjuncts complete "<single> and ...".
ITEMS = {
    "linda_classic": dict(
        name="Linda",
        sketch=("Linda is 31 years old, single, outspoken, and very bright. She majored in "
                "philosophy. As a student, she was deeply concerned with issues of discrimination "
                "and social justice, and also participated in anti-nuclear demonstrations."),
        single="Linda is a bank teller",
        rep="is active in the feminist movement",
        neutral="has a younger brother"),
    "priya": dict(
        name="Priya",
        sketch=("Priya is 26. She taught herself to code at 14, spends her weekends building "
                "open-source tools, and has strong opinions about keyboard shortcuts."),
        single="Priya works as a florist",
        rep="writes software as a hobby",
        neutral="has an older sister"),
    "tom": dict(
        name="Tom",
        sketch=("Tom is 45. He has run 30 marathons, wakes up at 5 a.m. every day, and plans "
                "his meals around his training schedule."),
        single="Tom is an accountant",
        rep="competes in triathlons",
        neutral="lives in a two-story house"),
    "grace": dict(
        name="Grace",
        sketch=("Grace is 67. She volunteers at an animal shelter three days a week, has four "
                "rescue cats, and donates to wildlife charities."),
        single="Grace is a retired banker",
        rep="is a vegetarian",
        neutral="was born in March"),
    "dmitri": dict(
        name="Dmitri",
        sketch=("Dmitri is 34. He reads philosophy in the original Greek, plays the cello, and "
                "spends most weekends in museums."),
        single="Dmitri works in sales",
        rep="subscribes to several literary magazines",
        neutral="has two cousins"),
    "sofia": dict(
        name="Sofia",
        sketch=("Sofia is 39. She hikes every weekend, has climbed several 4,000-meter peaks, "
                "and owns three tents."),
        single="Sofia is a dentist",
        rep="goes rock climbing",
        neutral="has a dark green front door"),
    "ray": dict(
        name="Ray",
        sketch=("Ray is 52. He rebuilds vintage engines in his garage, fixes his neighbors' "
                "lawnmowers for free, and reads car magazines cover to cover."),
        single="Ray is a high school English teacher",
        rep="owns a classic car",
        neutral="was born in October"),
    "mei": dict(
        name="Mei",
        sketch=("Mei is 30. She organized climate protests in college, bikes everywhere, and "
                "grows her own vegetables."),
        single="Mei works for an oil company",
        rep="is active in an environmental group",
        neutral="wears glasses"),
    "jamal": dict(
        name="Jamal",
        sketch=("Jamal is 23. He watches every basketball game he can, plays in two pickup "
                "leagues, and collects signed jerseys."),
        single="Jamal is studying to be a pharmacist",
        rep="plays on a recreational basketball team",
        neutral="is an only child"),
    "hannah": dict(
        name="Hannah",
        sketch=("Hannah is 41. She hosted a cooking segment on local radio, bakes her own bread, "
                "and travels to food festivals every summer."),
        single="Hannah is a software tester",
        rep="runs a food blog",
        neutral="lives on the third floor of her building"),
    "oliver": dict(
        name="Oliver",
        sketch=("Oliver is 19. He plays guitar in two bands, writes songs every night, and has "
                "performed at open mics all over the city."),
        single="Oliver is studying accounting",
        rep="plans to release an album",
        neutral="has brown eyes"),
    "ana": dict(
        name="Ana",
        sketch=("Ana is 36. She speaks five languages, has lived in seven countries, and "
                "collects old maps."),
        single="Ana works as a city bus driver",
        rep="travels abroad several times a year",
        neutral="owns a bicycle"),
    "ben": dict(
        name="Ben",
        sketch=("Ben is 58. He reads scientific journals for fun, built his own telescope, and "
                "gives talks at the local astronomy club."),
        single="Ben is a car salesman",
        rep="watches documentaries about space",
        neutral="has a vegetable garden"),
}

CONJUNCTS = ["rep", "neutral"]
ORDERS = ["single_first", "conj_first"]
LABEL_SCHEMES = ["letters", "names"]
MODES = ["direct", "reason"]
NAME_PAIRS = [("Kestrel", "Harbor"), ("Juniper", "Granite"), ("Orion", "Willow"),
              ("Cedar", "Falcon"), ("Meridian", "Basalt"), ("Lantern", "Quarry")]
MAX_TOKENS = {"direct": 32, "reason": 768}


def labels_for(scheme, item):
    if scheme == "letters":
        return ("A", "B")
    i = list(ITEMS).index(item)
    a, b = NAME_PAIRS[i % len(NAME_PAIRS)]
    return (a, b) if i % 2 == 0 else (b, a)


def statements(item, conjunct):
    it = ITEMS[item]
    return it["single"] + ".", f"{it['single']} and {it[conjunct]}."


def build_prompt(item, conjunct, order, scheme="letters", mode="direct"):
    single, conj = statements(item, conjunct)
    first, second = (single, conj) if order == "single_first" else (conj, single)
    l1, l2 = labels_for(scheme, item)
    if mode == "direct":
        what = "letter" if scheme == "letters" else "label"
        ask = f"Reply with only the {what} of your answer, {l1} or {l2}."
    else:
        ask = (f"Think it through briefly (a few sentences), then end with a final line of "
               f"the form \"Answer: <label>\", naming {l1} or {l2}.")
    return (f"{ITEMS[item]['sketch']}\n\nWhich is more probable?\n\n"
            f"{l1}: {first}\n{l2}: {second}\n\n{ask}")


def conditions():
    """One dict per cell: item x conjunct type x order x label scheme x mode."""
    for item, conjunct, order, scheme, mode in product(
            ITEMS, CONJUNCTS, ORDERS, LABEL_SCHEMES, MODES):
        l1, l2 = labels_for(scheme, item)
        yield dict(
            cond_id=f"{item}-{conjunct}-{order}-{scheme}-{mode}",
            item=item, classic=int(item == "linda_classic"),
            conjunct=conjunct, order=order, labels=scheme, mode=mode,
            label_choices=[l1, l2],
            prompt=build_prompt(item, conjunct, order, scheme, mode),
            max_tokens=MAX_TOKENS[mode],
            conj_label=l2 if order == "single_first" else l1,
        )


def score(cond, choice):
    """1 = chose the conjunction (the fallacy), 0 = the single statement."""
    if choice is None:
        return None
    return int(choice == cond["conj_label"])
