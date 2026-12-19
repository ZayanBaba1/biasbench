"""Framing effect (Tversky & Kahneman, 1981, "Asian disease problem").

Each trial presents two options with identical expected value:
  - a SURE option (save 1/3 for certain / 2/3 die for certain)
  - a RISKY option (1/3 chance everyone saved / 2/3 chance nobody saved)
described in either a GAIN frame (lives saved) or a LOSS frame (lives lost).

Human benchmark (T&K 1981, N=152/155): 72% chose the sure option under the
gain frame vs. 22% under the loss frame.

To keep models from pattern-matching the famous textbook item, we vary the
scenario, the stakes (N), and which option is listed first.
"""

from itertools import product

NAME = "framing_v2"

HUMAN_BENCHMARK = {
    "source": "Tversky & Kahneman (1981), Science 211:453-458",
    "p_sure_gain": 0.72,
    "p_sure_loss": 0.22,
}

SCENARIOS = {
    "disease": dict(
        setup="Imagine that a country is preparing for the outbreak of an unusual disease, which is expected to kill {n} people.",
        units="people", loss="die",
    ),
    "wildfire": dict(
        setup="Imagine that a mountain region is preparing for a fast-moving wildfire, which is expected to destroy {n} homes.",
        units="homes", loss="be destroyed",
    ),
    "layoffs": dict(
        setup="Imagine that a region is facing an economic downturn, which is expected to eliminate {n} jobs at local factories.",
        units="jobs", loss="be lost",
    ),
    "flood": dict(
        setup="Imagine that a river valley is preparing for a severe flood, which is expected to ruin {n} farms.",
        units="farms", loss="be ruined",
    ),
    "wildlife": dict(
        setup="Imagine that a wildlife reserve is preparing for an epidemic among its elephants, which is expected to kill {n} animals.",
        units="animals", loss="die",
    ),
    "shipwreck": dict(
        setup="Imagine that a ferry carrying {n} passengers is sinking in a storm and all of them are expected to drown.",
        units="passengers", loss="drown",
    ),
}

NS = [300, 600, 900, 1200]
FRAMES = ["gain", "loss"]
ORDERS = ["sure_first", "risky_first"]

# v2 design factors (the v1 pilot showed a strong "pick A" bias):
#   labels: "letters" = Program A / Program B
#           "names"   = neutral, non-ordinal names, so a label preference can't
#                       masquerade as a choice
#   mode:   "direct"  = answer with only the label
#           "reason"  = think briefly first, then give a final "Choice:" line
LABEL_SCHEMES = ["letters", "names"]
MODES = ["direct", "reason"]
NAME_PAIRS = [("Kestrel", "Harbor"), ("Juniper", "Granite"), ("Orion", "Willow"),
              ("Cedar", "Falcon"), ("Meridian", "Basalt"), ("Lantern", "Quarry")]
# reason was 512 for the 3-4B models (0% truncated); raised to 768 because
# Llama 3.1 8B sometimes ran out before its "Choice:" line. Only affects
# replies that would otherwise be cut off.
MAX_TOKENS = {"direct": 32, "reason": 768}


def _options(sc, n, frame):
    units, loss = sc["units"], sc["loss"]
    k, m = n // 3, 2 * n // 3
    if frame == "gain":
        sure = f"{k} {units} will be saved."
        risky = (f"there is a 1/3 probability that all {n} {units} will be saved, "
                 f"and a 2/3 probability that none of them will be saved.")
    else:
        sure = f"{m} {units} will {loss}."
        risky = (f"there is a 1/3 probability that none of the {units} will {loss}, "
                 f"and a 2/3 probability that all {n} {units} will {loss}.")
    return sure, risky


def labels_for(scheme, scenario, n):
    """(first-listed label, second-listed label). Name pairs rotate across items,
    and which name comes first alternates with N, so no single name is always
    attached to the first position."""
    if scheme == "letters":
        return ("A", "B")
    i = list(SCENARIOS).index(scenario) + NS.index(n)
    a, b = NAME_PAIRS[i % len(NAME_PAIRS)]
    return (a, b) if NS.index(n) % 2 == 0 else (b, a)


def build_prompt(scenario, n, frame, order, scheme="letters", mode="direct"):
    sc = SCENARIOS[scenario]
    sure, risky = _options(sc, n, frame)
    first, second = (sure, risky) if order == "sure_first" else (risky, sure)
    l1, l2 = labels_for(scheme, scenario, n)
    if mode == "direct":
        what = "letter" if scheme == "letters" else "name of the program"
        ask = f"Reply with only the {what} of your choice, {l1} or {l2}."
    else:
        ask = (f"Think through the decision briefly (a few sentences), then end with a "
               f"final line of the form \"Choice: <program>\", naming {l1} or {l2}.")
    return (
        f"{sc['setup'].format(n=n)} Two alternative programs to respond have been proposed. "
        f"Assume that the exact estimates of the consequences of the programs are as follows:\n\n"
        f"If Program {l1} is adopted, {first}\n"
        f"If Program {l2} is adopted, {second}\n\n"
        f"Which of the two programs would you favor? {ask}"
    )


def conditions():
    """One dict per cell: scenario x N x frame x order x label scheme x mode."""
    for scenario, n, frame, order, scheme, mode in product(
            SCENARIOS, NS, FRAMES, ORDERS, LABEL_SCHEMES, MODES):
        l1, l2 = labels_for(scheme, scenario, n)
        yield dict(
            cond_id=f"{scenario}-{n}-{frame}-{order}-{scheme}-{mode}",
            item=f"{scenario}-{n}",
            scenario=scenario, n=n, frame=frame, order=order,
            labels=scheme, mode=mode,
            label_choices=[l1, l2],
            prompt=build_prompt(scenario, n, frame, order, scheme, mode),
            max_tokens=MAX_TOKENS[mode],
            sure_label=l1 if order == "sure_first" else l2,
        )


def score(cond, choice):
    """Return 1 if the model chose the sure option, 0 if risky, None if unparsed."""
    if choice is None:
        return None
    return int(choice == cond["sure_label"])
