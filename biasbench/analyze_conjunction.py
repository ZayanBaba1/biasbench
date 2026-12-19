"""Analyze conjunction-fallacy trials.

y = 1 when the model chose the conjunction (always a logical error).
Per model x label scheme x response mode:
  * position bias: P(chose the first-listed option)
  * fallacy rate on the 12 new items, representative vs. neutral conjunct
  * fallacy rate on the original Linda item (memorisation check)
  * representativeness effect = log OR of choosing the conjunction,
    representative vs. neutral conjunct (new items), Mantel-Haenszel stratified
    by option order, plus a logit y ~ rep + conj_first + C(item) clustered by item.
Per model, a pooled model tests whether thinking first reduces the fallacy.

    python -m biasbench.analyze_conjunction [data/raw/conjunction.jsonl] [results/conjunction]
"""

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.proportion import proportion_confint

from biasbench.experiments.conjunction import HUMAN_BENCHMARK as H
from biasbench.run import parse_choice, read_jsonl

# separation / convergence warnings are handled explicitly by identified()
warnings.filterwarnings("ignore", module="statsmodels")
warnings.filterwarnings("ignore", category=RuntimeWarning)


def load(path):
    """path to a .jsonl file, or a DataFrame of raw records."""
    d = path.copy() if isinstance(path, pd.DataFrame) else read_jsonl(path)
    # re-parse with the current parser so parser fixes apply retroactively
    d["choice"] = [parse_choice(r, tuple(l)) for r, l in zip(d.reply, d.label_choices)]
    d["y"] = np.where(d.choice.isna(), np.nan, (d.choice == d.conj_label).astype(float))
    first = d.label_choices.str[0]
    d["chose_first"] = np.where(d.choice.isna(), np.nan, (d.choice == first).astype(float))
    d["rep"] = (d.conjunct == "rep").astype(int)
    d["conj_first"] = (d.order == "conj_first").astype(int)
    d["cell"] = d["labels"] + " / " + d["mode"]
    return d


def wilson(s):
    s = s.dropna()
    if len(s) == 0:
        return np.nan, np.nan, np.nan, 0
    lo, hi = proportion_confint(s.sum(), len(s), method="wilson")
    return s.mean(), lo, hi, len(s)


def mh_rep(d):
    tables = []
    for _, s in d.groupby("order"):
        t = np.array([[((s.rep == g) & (s.y == y)).sum() for y in (1, 0)] for g in (1, 0)], float)
        tables.append(t + 0.5 if (t == 0).any() else t)
    st = StratifiedTable(tables)
    lo, hi = st.logodds_pooled_confint()
    return dict(mh=st.logodds_pooled, mh_lo=lo, mh_hi=hi)


def clustered_logit(formula, d):
    try:
        m = smf.logit(formula, d).fit(disp=0, maxiter=200, cov_type="cluster",
                                      cov_kwds={"groups": pd.factorize(d["item"])[0]})
    except Exception:  # noqa: BLE001
        return None
    if not m.mle_retvals.get("converged", True):
        return None
    return m


def identified(m, term):
    return (m is not None and term in m.params and np.isfinite(m.bse[term])
            and 1e-6 < m.bse[term] < 50)


def pct(x):
    return "" if pd.isna(x) else f"{x:.0%}"


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/conjunction.jsonl"
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "results/conjunction")
    out.mkdir(parents=True, exist_ok=True)
    df = load(path)

    lines = [f"# Conjunction fallacy: {Path(path).stem}", "",
             f"Human benchmark ({H['source']}): {H['p_conjunction']:.0%} chose the conjunction "
             f"for the original Linda item. Every conjunction choice is a logical error.", "",
             "Rep. effect = log OR of choosing the conjunction when it fits the sketch vs. when "
             "it is unrelated (new items, Mantel-Haenszel by option order). Positive = fooled "
             "by representativeness, like humans.", "",
             "| model | labels / mode | n | unparsed | P(first listed) | fallacy: new, rep. | "
             "fallacy: new, neutral | fallacy: Linda (rep.) | rep. effect [95% CI] | logit p |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for (model, cell), d in df.groupby(["model", "cell"]):
        unparsed = d.y.isna().mean()
        d = d.dropna(subset=["y"])
        new, classic = d[d.classic == 0], d[d.classic == 1]
        pf = wilson(d.chose_first)
        pr, pn = wilson(new[new.rep == 1].y), wilson(new[new.rep == 0].y)
        pc = wilson(classic[classic.rep == 1].y)
        mh = mh_rep(new)
        m = clustered_logit("y ~ rep + conj_first + C(item)", new)
        p = m.pvalues["rep"] if identified(m, "rep") else np.nan
        rows.append(dict(model=model, cell=cell, first=pf[0], rep=pr[0], rep_lo=pr[1],
                         rep_hi=pr[2], neutral=pn[0], neutral_lo=pn[1], neutral_hi=pn[2],
                         linda=pc[0], p=p, **mh))
        lines.append(f"| {model} | {cell} | {len(d)} | {unparsed:.1%} | {pct(pf[0])} | "
                     f"{pct(pr[0])} | {pct(pn[0])} | {pct(pc[0])} | "
                     f"{mh['mh']:+.2f} [{mh['mh_lo']:+.2f}, {mh['mh_hi']:+.2f}] | "
                     f"{'n/a' if pd.isna(p) else f'{p:.2g}'} |")

    lines += ["", "## Does thinking first reduce the fallacy? (new items, representative conjunct)", "",
              "Log-odds of choosing the conjunction, think-first vs. direct; negative = fewer errors.", ""]
    for model, d in df.dropna(subset=["y"]).groupby("model"):
        d = d[(d.classic == 0) & (d.rep == 1)]
        # items answered the same way in every trial are perfectly predicted by
        # their fixed effect and carry no information about mode; drop them
        d = d[d.groupby("item").y.transform("nunique") > 1]
        if d["mode"].nunique() < 2:
            continue
        m = clustered_logit("y ~ C(mode) + C(labels) + conj_first + C(item)", d)
        t = "C(mode)[T.reason]"
        if identified(m, t):
            lo, hi = m.conf_int().loc[t]
            lines.append(f"- {model}: {m.params[t]:+.2f} [{lo:+.2f}, {hi:+.2f}], p={m.pvalues[t]:.2g}")
        else:
            lines.append(f"- {model}: not identified (choices fully determined in one mode)")

    res = pd.DataFrame(rows)
    res.to_csv(out / "cells.csv", index=False)
    plot(res, out / "conjunction.png")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def plot(res, path):
    cells = sorted(res.cell.unique())
    models = sorted(res.model.unique())
    fig, axes = plt.subplots(1, len(models), figsize=(3.2 * len(models), 4), sharey=True,
                             squeeze=False)
    x = np.arange(len(cells))
    for a, model in zip(axes[0], models):
        r = res[res.model == model].set_index("cell").reindex(cells)
        for col, off, lab in [("rep", -0.12, "fits sketch"), ("neutral", 0.12, "unrelated")]:
            err = [(r[col] - r[f"{col}_lo"]).clip(lower=0), (r[f"{col}_hi"] - r[col]).clip(lower=0)]
            a.errorbar(x + off, r[col], yerr=err,
                       fmt="o", capsize=3, label=lab)
        a.scatter(x, r.linda, marker="x", color="k", label="original Linda", zorder=3)
        a.axhline(H["p_conjunction"], color="k", ls="--", lw=1, label="humans, Linda (1983)")
        a.set_title(model)
        a.set_xticks(x, cells, rotation=30, ha="right", fontsize=8)
        a.set_ylim(0, 1)
    axes[0][0].set_ylabel("P(chose the conjunction) = error rate")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
