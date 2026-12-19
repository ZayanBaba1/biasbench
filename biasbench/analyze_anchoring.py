"""Analyze anchoring trials.

Estimates are put on a log scale relative to each model's own no-anchor
median for that question and mode:  z = log(estimate / control median).
So z = 0 means "same as unanchored", z = 0.69 means "twice as high".

Per model x anchor source x mode:
  * anchoring effect = mean z(high) - mean z(low), from OLS  z ~ high
    with SEs clustered by question; reported as a ratio high/low
  * Jacowitz & Kahneman anchoring index, per question
        (median_high - median_low) / (anchor_high - anchor_low)
    computed on clipped estimates (control median * exp(z)), then the median
    over questions, with a bootstrap 95% CI over questions. Both choices keep
    one absurd answer (e.g. "2.4 billion jellybeans") from dominating.
Per model, a pooled model tests whether the effect differs for incidental
vs. comparative anchors and for think-first vs. answer-only.

    python -m biasbench.analyze_anchoring [data/raw/anchoring.jsonl] [results/anchoring]
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from biasbench.experiments.anchoring import HUMAN_BENCHMARK as H
from biasbench.run import read_jsonl

CLIP = 3.0  # |z| > 3 (a 20x miss) is treated as a parse/answer outlier and clipped


def load(path):
    d = read_jsonl(path)
    d = d.dropna(subset=["choice"])
    d = d[d.choice > 0].copy()
    ctrl = (d[d.anchor == "none"].groupby(["model", "question", "mode"]).choice.median()
            .rename("ctrl_median"))
    d = d.join(ctrl, on=["model", "question", "mode"])
    d["z"] = np.log(d.choice / d.ctrl_median).clip(-CLIP, CLIP)
    d = d.dropna(subset=["z"])  # no unanchored baseline for that question/mode
    d["high"] = (d.anchor == "high").astype(int)
    d["cell"] = d["source"] + " / " + d["mode"]
    return d


def anchoring_index(d, rng, n_boot=2000):
    """Median J&K index over questions (clipped estimates), bootstrap CI."""
    per_q = []
    for _, q in d.groupby("question"):
        hi, lo = q[q.anchor == "high"], q[q.anchor == "low"]
        if len(hi) and len(lo):
            gap = hi.anchor_value.iloc[0] - lo.anchor_value.iloc[0]
            est_hi, est_lo = (x.ctrl_median * np.exp(x.z) for x in (hi, lo))
            per_q.append((est_hi.median() - est_lo.median()) / gap)
    per_q = np.array(per_q)
    if len(per_q) < 2:
        return np.nan, np.nan, np.nan
    boots = np.median(rng.choice(per_q, (n_boot, len(per_q))), axis=1)
    return np.median(per_q), *np.percentile(boots, [2.5, 97.5])


def ols(formula, d):
    return smf.ols(formula, d).fit(cov_type="cluster",
                                   cov_kwds={"groups": pd.factorize(d["question"])[0]})


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/anchoring.jsonl"
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "results/anchoring")
    out.mkdir(parents=True, exist_ok=True)
    raw = read_jsonl(path)
    d = load(path)
    rng = np.random.default_rng(0)

    lines = [f"# Anchoring: {Path(path).stem}", "",
             f"Human benchmark ({H['source']}): mean anchoring index about "
             f"{H['anchoring_index']} (comparative paradigm).", "",
             "z = log(estimate / the model's own unanchored median). "
             "High/low ratio = how much higher estimates are after a high vs. a low anchor "
             "(the main test). Model anchoring index = median over questions, on clipped "
             "estimates; it is 0 when most questions' medians do not move, so it is coarser "
             "than the ratio.", "",
             "\"dropped\" = unparsed answers plus trials with no unanchored baseline.", "",
             "| model | source / mode | n | dropped | z(low) | z(high) | high/low ratio [95% CI] | p "
             "| anchoring index [95% CI] |",
             "|---|---|---|---|---|---|---|---|---|"]
    rows = []
    anchored = d[d.anchor != "none"]
    for (model, cell), g in anchored.groupby(["model", "cell"]):
        n_raw = len(raw[(raw.model == model) & (raw.anchor != "none") &
                        (raw.source + " / " + raw["mode"] == cell)])
        m = ols("z ~ high", g)
        b, (lo, hi), p = m.params["high"], m.conf_int().loc["high"], m.pvalues["high"]
        ai, ai_lo, ai_hi = anchoring_index(g, rng)
        rows.append(dict(model=model, cell=cell, effect=b, lo=lo, hi=hi, p=p,
                         ai=ai, ai_lo=ai_lo, ai_hi=ai_hi))
        lines.append(
            f"| {model} | {cell} | {len(g)} | {1 - len(g) / max(n_raw, 1):.1%} | "
            f"{g[g.high == 0].z.mean():+.2f} | {g[g.high == 1].z.mean():+.2f} | "
            f"{np.exp(b):.2f}x [{np.exp(lo):.2f}, {np.exp(hi):.2f}] | {p:.2g} | "
            f"{ai:.2f} [{ai_lo:.2f}, {ai_hi:.2f}] |")

    lines += ["", "## Moderators (per model, pooled OLS on z, SEs clustered by question)", "",
              "Positive = stronger anchoring.", ""]
    for model, g in anchored.groupby("model"):
        if g.source.nunique() < 2 or g["mode"].nunique() < 2:
            continue
        m = ols("z ~ high * C(source) + high * C(mode)", g)
        for term, name in [("high:C(source)[T.incidental]", "incidental vs. comparative"),
                           ("high:C(mode)[T.reason]", "think-first vs. answer-only")]:
            lo, hi = m.conf_int().loc[term]
            lines.append(f"- {model}, anchoring x {name}: {m.params[term]:+.2f} "
                         f"[{lo:+.2f}, {hi:+.2f}], p={m.pvalues[term]:.2g}")

    res = pd.DataFrame(rows)
    res.to_csv(out / "cells.csv", index=False)
    plot(res, out / "anchoring.png")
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
        ratio, rlo, rhi = np.exp(r.effect), np.exp(r.lo), np.exp(r.hi)
        a1.errorbar(xs, ratio, yerr=[ratio - rlo, rhi - ratio], fmt="o", capsize=4, label=model)
        a2.errorbar(xs, r.ai, yerr=[r.ai - r.ai_lo, r.ai_hi - r.ai], fmt="o", capsize=4, label=model)
    a1.axhline(1, color="grey", lw=0.8)
    a1.set_yscale("log")
    a1.set_ylabel("Estimate after high / after low anchor")
    a1.set_title("Anchoring effect (1 = none)")
    a2.axhline(H["anchoring_index"], color="k", ls="--", lw=1, label="humans (J&K 1995)")
    a2.axhline(0, color="grey", lw=0.8)
    a2.set_ylabel("Anchoring index")
    a2.set_title("Anchoring index (0 = none, 1 = copies anchor)")
    for a in (a1, a2):
        a.set_xticks(x, cells, rotation=15)
    a2.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
