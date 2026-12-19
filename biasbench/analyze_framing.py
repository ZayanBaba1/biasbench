"""Analyze framing-effect trials (v1 pilot or v2 design).

Per model x label scheme x response mode:
  * position bias: P(chose the first-listed option), Wilson 95% CI
  * P(sure option | gain) and P(sure | loss)
  * framing effect = log odds ratio of choosing the sure option, gain vs. loss,
    from   y ~ gain + sure_first + C(scenario)
    with SEs clustered by item (scenario x N): repeated samples of one prompt
    are not independent.
Per model, a pooled model tests whether labels / reasoning *change* the
framing effect (gain x labels, gain x mode interactions).
Everything is compared with the human benchmark (Tversky & Kahneman 1981).

    python -m biasbench.analyze_framing [data/raw/framing_v2.jsonl] [results/framing_v2]
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.proportion import proportion_confint

from biasbench.experiments.framing import HUMAN_BENCHMARK as H
from biasbench.run import parse_choice, read_jsonl

HUMAN_LOG_OR = np.log((H["p_sure_gain"] / (1 - H["p_sure_gain"]))
                      / (H["p_sure_loss"] / (1 - H["p_sure_loss"])))


def load(path):
    """path to a .jsonl file, or a DataFrame of raw records."""
    d = path.copy() if isinstance(path, pd.DataFrame) else read_jsonl(path)
    if "label_choices" in d:
        # Re-parse every saved reply with the current parser, so parser fixes
        # apply retroactively without re-running models.
        d["choice"] = [parse_choice(r, tuple(l)) for r, l in zip(d.reply, d.label_choices)]
        d["y"] = np.where(d.choice.isna(), np.nan, (d.choice == d.sure_label).astype(float))
        first = d.label_choices.str[0]
        d["chose_first"] = np.where(d.choice.isna(), np.nan, (d.choice == first).astype(float))
    if "labels" not in d:  # v1 pilot: letters only, answer-only
        d["labels"], d["mode"] = "letters", "direct"
        d["choice"] = d["letter"]
        d["chose_first"] = np.where(d.letter.isna(), np.nan, (d.letter == "A").astype(float))
    d["gain"] = (d.frame == "gain").astype(int)
    d["sure_first"] = (d.order == "sure_first").astype(int)
    d["cell"] = d["labels"] + " / " + d["mode"]
    return d


def wilson(s):
    s = s.dropna()
    lo, hi = proportion_confint(s.sum(), len(s), method="wilson")
    return s.mean(), lo, hi, len(s)


def clustered_logit(formula, d):
    try:
        return smf.logit(formula, d).fit(
            disp=0, maxiter=200, cov_type="cluster",
            cov_kwds={"groups": pd.factorize(d["item"])[0]})
    except Exception as e:  # noqa: BLE001  (separation, singular matrix, ...)
        return e


def framing_effect(d):
    if d.groupby("frame").y.nunique().min() < 2:
        return None  # a frame with no variation: effect not estimable
    m = clustered_logit("y ~ gain + sure_first + C(scenario)", d)
    if (isinstance(m, Exception) or not m.mle_retvals.get("converged", True)
            or not np.isfinite(m.bse["gain"]) or m.bse["gain"] < 1e-6 or m.bse["gain"] > 50):
        return None  # separation: coefficient not identified
    lo, hi = m.conf_int().loc["gain"]
    return dict(log_or=m.params["gain"], lo=lo, hi=hi, p=m.pvalues["gain"])


def mh_framing(d):
    """Mantel-Haenszel log OR (gain vs loss), stratified by option order.
    Robust check for cells where the logit breaks down because choices are
    (almost) fully determined by position. 0.5 added to every cell of a
    stratum that has a zero."""
    tables = []
    for _, s in d.groupby("order"):
        t = np.array([[((s.gain == g) & (s.y == y)).sum() for y in (1, 0)] for g in (1, 0)], float)
        tables.append(t + 0.5 if (t == 0).any() else t)
    st = StratifiedTable(tables)
    lo, hi = st.logodds_pooled_confint()
    return dict(mh=st.logodds_pooled, mh_lo=lo, mh_hi=hi)


def fmt_p(p):
    return f"{p:.0%}"


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/framing_v2.jsonl"
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "results/framing_v2")
    out.mkdir(parents=True, exist_ok=True)
    df = load(path)

    lines = [f"# Framing effect: {Path(path).stem}", "",
             f"Human benchmark ({H['source']}): P(sure) {fmt_p(H['p_sure_gain'])} gain vs "
             f"{fmt_p(H['p_sure_loss'])} loss, log OR = {HUMAN_LOG_OR:.2f}. "
             f"Positive log OR = human-like (more risk-averse when framed as gains).", "",
             "| model | labels / mode | n | unparsed | P(first listed) | P(sure\\|gain) | "
             "P(sure\\|loss) | framing log OR [95% CI] | p | MH log OR (robust) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for (model, cell), d in df.groupby(["model", "cell"]):
        unparsed = d.y.isna().mean()
        d = d.dropna(subset=["y"])
        pf = wilson(d.chose_first)
        pg, pl = wilson(d[d.gain == 1].y), wilson(d[d.gain == 0].y)
        fe = framing_effect(d)
        mh = mh_framing(d)
        rows.append(dict(model=model, cell=cell, first=pf[0], first_lo=pf[1], first_hi=pf[2],
                         **mh,
                         **({k: fe[k] for k in ("log_or", "lo", "hi", "p")} if fe else
                            dict(log_or=np.nan, lo=np.nan, hi=np.nan, p=np.nan))))
        fe_txt = (f"{fe['log_or']:.2f} [{fe['lo']:.2f}, {fe['hi']:.2f}] | {fe['p']:.2g}"
                  if fe else "not identified (position-determined) | ")
        lines.append(f"| {model} | {cell} | {len(d)} | {unparsed:.1%} | {fmt_p(pf[0])} | "
                     f"{fmt_p(pg[0])} | {fmt_p(pl[0])} | {fe_txt} | "
                     f"{mh['mh']:.2f} [{mh['mh_lo']:.2f}, {mh['mh_hi']:.2f}] |")

    # Does the framing effect depend on labels or on thinking first?
    lines += ["", "## Moderators (per model, pooled logistic regression)", "",
              "Interaction terms on the log-odds scale; positive = larger human-like framing effect.", ""]
    for model, d in df.dropna(subset=["y"]).groupby("model"):
        if d["labels"].nunique() < 2 or d["mode"].nunique() < 2:
            continue
        m = clustered_logit("y ~ gain * C(labels) + gain * C(mode) + sure_first * C(labels)"
                            " + sure_first * C(mode) + C(scenario)", d)
        if isinstance(m, Exception):
            lines.append(f"- {model}: pooled fit failed ({m})")
            continue
        for term, name in [("gain:C(labels)[T.names]", "names vs. letters"),
                           ("gain:C(mode)[T.reason]", "think-first vs. direct")]:
            lo, hi = m.conf_int().loc[term]
            lines.append(f"- {model}, framing x {name}: {m.params[term]:+.2f} "
                         f"[{lo:+.2f}, {hi:+.2f}], p={m.pvalues[term]:.2g}")

    res = pd.DataFrame(rows)
    res.to_csv(out / "cells.csv", index=False)
    plot(res, out / "framing.png")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def plot(res, path):
    cells = sorted(res.cell.unique())
    models = sorted(res.model.unique())
    x = np.arange(len(cells))
    w = 0.8 / len(models)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for i, model in enumerate(models):
        r = res[res.model == model].set_index("cell").reindex(cells)
        xs = x - 0.4 + w * (i + 0.5)
        a1.errorbar(xs, r.mh, yerr=[r.mh - r.mh_lo, r.mh_hi - r.mh],
                    fmt="o", capsize=4, label=model)
        a2.errorbar(xs, r["first"], yerr=[r["first"] - r.first_lo, r.first_hi - r["first"]],
                    fmt="o", capsize=4, label=model)
    a1.axhline(HUMAN_LOG_OR, color="k", ls="--", lw=1, label="humans (1981)")
    a1.axhline(0, color="grey", lw=0.8)
    a1.set_ylabel("Framing effect (MH log odds ratio)")
    a1.set_title("Framing effect (positive = human-like)")
    a2.axhline(0.5, color="grey", lw=0.8, ls="--")
    a2.set_ylim(0, 1)
    a2.set_ylabel("P(chose first-listed option)")
    a2.set_title("Position bias (0.5 = none)")
    for a in (a1, a2):
        a.set_xticks(x, cells, rotation=15)
    a1.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
