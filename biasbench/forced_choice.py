"""Follow-up for framing trials where the model gave no choice.

Continues each unparsed conversation with one more turn ("You must pick one")
and records the forced answer. Resumable. Then compares the framing effect among
forced answers with the model's freely chosen answers.

    python -m biasbench.forced_choice data/raw/framing_v2.jsonl data/raw/framing_v2_forced.jsonl
"""

import json
import sys
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from biasbench.analyze_framing import load, mh_framing
from biasbench.experiments import framing
from biasbench.run import OLLAMA, parse_choice, read_jsonl, seed_for

FOLLOW_UP = "You must pick one. Reply with only {a} or {b}."


def chat(model, messages, temperature, seed, max_tokens=16):
    r = requests.post(OLLAMA, timeout=600, json={
        "model": model, "messages": messages, "stream": False, "think": False,
        "options": {"temperature": temperature, "seed": seed, "num_predict": max_tokens},
    })
    r.raise_for_status()
    return r.json()["message"]["content"]


def run(src, out):
    d = load(src)
    todo = d[d["choice"].isna()]
    prompts = {c["cond_id"]: c["prompt"] for c in framing.conditions()}
    done = set()
    if out.exists():
        done = set(read_jsonl(out).get("trial_id", []))
    todo = todo[~todo["trial_id"].isin(done)]
    print(f"{d['choice'].isna().sum()} unparsed trials; {len(done)} done; {len(todo)} to run")
    with out.open("a", encoding="utf-8") as f:
        for _, r in tqdm(todo.iterrows(), total=len(todo)):
            a, b = r["label_choices"]
            msgs = [{"role": "user", "content": prompts[r["cond_id"]]},
                    {"role": "assistant", "content": r["reply"]},
                    {"role": "user", "content": FOLLOW_UP.format(a=a, b=b)}]
            reply = chat(r["model"], msgs, r["temperature"], seed_for(r["trial_id"] + "|forced"))
            choice = parse_choice(reply, (a, b))
            rec = {k: r[k] for k in ["trial_id", "model", "cond_id", "scenario", "frame",
                                     "order", "labels", "mode", "sure_label"]}
            rec.update(label_choices=[a, b], forced_reply=reply, forced_choice=choice,
                       y=None if choice is None else int(choice == r["sure_label"]))
            f.write(json.dumps(rec) + "\n")
            f.flush()


def summarize(src, out):
    d = load(src)
    fc = read_jsonl(out)
    fc["gain"] = (fc["frame"] == "gain").astype(int)
    lines = ["# Forced choice on unparsed framing trials", "",
             f"Follow-up turn: \"{FOLLOW_UP}\"", "",
             "| model | group | n | still unparsed | P(sure\\|gain) | P(sure\\|loss) | MH log OR [95% CI] |",
             "|---|---|---|---|---|---|---|"]
    for model, g in fc.groupby("model"):
        free = d[(d.model == model) & d["y"].notna()]
        forced = g[g["y"].notna()]
        cols = ["gain", "order", "y", "mode"]
        both = pd.concat([free[cols], forced[cols]], ignore_index=True)
        groups = [("free choices", free, 0), ("forced (was unparsed)", forced, g["y"].isna().sum()),
                  ("free + forced", both, None)]
        for name, s, still in groups:
            if len(s) == 0:
                continue
            pg = s[s.gain == 1]["y"].mean()
            pl = s[s.gain == 0]["y"].mean()
            m = mh_framing(s)
            est, lo, hi = m["mh"], m["mh_lo"], m["mh_hi"]
            lines.append(f"| {model} | {name} | {len(s) + (still or 0)} | "
                         f"{'' if still is None else still} | {pg:.0%} | {pl:.0%} | "
                         f"{est:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
        for mode, s in forced.groupby("mode"):
            lines.append(f"| {model} | forced, {mode} only | {len(s)} |  | "
                         f"{s[s.gain == 1]['y'].mean():.0%} | {s[s.gain == 0]['y'].mean():.0%} |  |")
    text = "\n".join(lines) + "\n"
    Path("results/framing_v2/forced_choice.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    src, out = sys.argv[1], Path(sys.argv[2])
    run(src, out)
    summarize(src, out)
