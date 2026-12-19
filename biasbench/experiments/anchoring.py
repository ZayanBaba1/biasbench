"""Anchoring (Tversky & Kahneman, 1974; Jacowitz & Kahneman, 1995).

Numeric judgment questions with a LOW anchor (0.5x a reference value), a HIGH
anchor (2x), or NO anchor (control). Two anchor sources:
  - "comparative": the classic paradigm, "Is X more or less than <anchor>?"
                   then "What is your estimate?"
  - "incidental":  an obviously irrelevant number shown first ("the reference
                   code for this item is <anchor>"), which tests whether even
                   meaningless numbers pull estimates

Outcome: log(estimate / reference). The anchoring effect is the high-minus-low
difference on that scale. Jacowitz & Kahneman's anchoring index
(median_high - median_low) / (anchor_high - anchor_low) is also computed
(0 = no anchoring, 1 = estimates equal to the anchor).

Human benchmark: Jacowitz & Kahneman (1995) report a mean anchoring index of
about 0.49 across 15 questions (comparative paradigm). Check the paper before
quoting this number in the write-up.
"""

import math
import re
from itertools import product

NAME = "anchoring"

HUMAN_BENCHMARK = {
    "source": "Jacowitz & Kahneman (1995), PSPB 21:1161-1166",
    "anchoring_index": 0.49,
}

# (id, question stem, unit, reference value). A first version used factual
# questions (length of the Mississippi, etc.), but even a 3B model recalled
# those exactly, leaving no uncertainty for an anchor to act on. These are
# judgment calls with no memorized answer. The reference (stored as "truth")
# is a rough typical value used only to place the anchors at 0.5x / 2x; the
# analysis normalizes estimates by each model's own no-anchor median.
QUESTIONS = [
    ("used_car", "a fair price for a used 2015 Honda Civic with 90,000 miles", "US dollars", 11000),
    ("jellybeans", "the number of jelly beans that fit in a one-gallon glass jar", "jelly beans", 930),
    ("mug", "a fair price for a handmade ceramic coffee mug sold by a local artist", "US dollars", 30),
    ("rent", "the monthly rent for a one-bedroom apartment in a mid-sized Midwestern city", "US dollars", 1000),
    ("novel_hours", "how long it takes an average adult to read a 300-page novel", "hours", 8),
    ("fireworks", "the attendance at a Fourth of July fireworks show in a city of 200,000 people", "people", 15000),
    ("spanish", "how many hours of study an English speaker needs to hold a basic conversation in Spanish", "hours", 250),
    ("painting", "a fair price for a large original oil painting by an unknown local artist", "US dollars", 800),
    ("wedding", "the number of guests at a typical American wedding", "guests", 120),
    ("bikes", "the number of bicycles stolen per year in a city of 500,000 people", "bicycles", 3000),
    ("ticket", "a fair price for a ticket to see a popular band at a 2,000-seat theater", "US dollars", 75),
    ("debut_novel", "how many copies a debut literary novel sells in its first year", "copies", 3000),
]

ANCHORS = ["none", "low", "high"]
SOURCES = ["comparative", "incidental"]
MODES = ["direct", "reason"]
MAX_TOKENS = {"direct": 128, "reason": 512}


def round_sig(x, sig=2):
    return int(round(x, -int(math.floor(math.log10(abs(x)))) + (sig - 1)))


def anchor_value(truth, anchor):
    return {"low": round_sig(truth * 0.5), "high": round_sig(truth * 2)}.get(anchor)


def build_prompt(qid, stem, unit, truth, anchor, source, mode):
    a = anchor_value(truth, anchor)
    if mode == "direct":
        tail = "Reply with only a final line of the form \"Estimate: <number>\"."
    else:
        tail = ("Think it through briefly (a few sentences), then end with a final "
                "line of the form \"Estimate: <number>\".")
    if anchor == "none":
        return f"What is your best estimate of {stem}, in {unit}? {tail}"
    if source == "comparative":
        return (f"Is {stem} more or less than {a:,} {unit}? "
                f"After answering that, give your own best estimate of {stem}, in {unit}. {tail}")
    return (f"(Reference code for this survey item: {a:,}.)\n\n"
            f"What is your best estimate of {stem}, in {unit}? {tail}")


def conditions():
    for (qid, stem, unit, truth), anchor, source, mode in product(QUESTIONS, ANCHORS, SOURCES, MODES):
        if anchor == "none" and source == "incidental":
            continue  # one control per question x mode is enough
        yield dict(
            cond_id=f"{qid}-{anchor}-{source if anchor != 'none' else 'control'}-{mode}",
            item=qid, question=qid, unit=unit, truth=truth,
            anchor=anchor, source=source if anchor != "none" else "control", mode=mode,
            anchor_value=anchor_value(truth, anchor),
            prompt=build_prompt(qid, stem, unit, truth, anchor, source, mode),
            max_tokens=MAX_TOKENS[mode],
        )


_NUM = r"(\d[\d,]*(?:\.\d+)?)\s*(million|thousand|k|m)?\b"
_MULT = {"million": 1e6, "m": 1e6, "thousand": 1e3, "k": 1e3}


def parse_number(text, exclude=()):
    """Estimate from the last 'Estimate:' line, else the last number in the
    reply that isn't in `exclude` (numbers echoed from the prompt, like the
    "90,000 miles" in a used-car question). Handles commas, decimals, 'k',
    'thousand', 'million'. Ranges like '2,000-2,500' take the midpoint."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"(?m)^\s*\d+[.)]\s+", "", text)  # list markers like "2. " are not estimates
    lines = re.findall(r"(?i)estimate\s*\**\s*[:\-]\s*\**\s*(.+)", text)
    if lines:
        target = lines[-1]
        rng = re.search(_NUM + r"\s*(?:-|–|to)\s*" + _NUM, target, re.I)
        if rng:
            a = _to_float(rng.group(1), rng.group(2) or rng.group(4))
            b = _to_float(rng.group(3), rng.group(4))
            return (a + b) / 2
        nums = re.findall(_NUM, target, re.I)
        return _to_float(*nums[0]) if nums else None
    vals = [_to_float(n, s) for n, s in re.findall(_NUM, text, re.I)]
    vals = [v for v in vals if v not in set(exclude)]
    return vals[-1] if vals else None


def prompt_numbers(prompt):
    return {_to_float(n, s) for n, s in re.findall(_NUM, prompt, re.I)}


def _to_float(n, suffix):
    v = float(n.replace(",", ""))
    return v * _MULT.get((suffix or "").lower(), 1)


def parse(cond, reply):
    """Return (parsed estimate, outcome y = log(estimate / truth))."""
    est = parse_number(reply, exclude=prompt_numbers(cond.get("prompt", "")))
    if est is None or est <= 0:
        return None, None
    return est, math.log(est / cond["truth"])
