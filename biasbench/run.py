"""Run an experiment against local Ollama models. Resumable: re-running skips
trials already in the output file.

    python -m biasbench.run --experiment framing --models llama3.2:3b gemma3:4b --reps 5
"""

import argparse
import hashlib
import importlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from tqdm import tqdm

OLLAMA = "http://localhost:11434/api/chat"


def parse_choice(text, labels=("A", "B")):
    """Return which of `labels` the reply chose, or None if missing/ambiguous.

    Order of evidence: the last explicit 'Choice:'/'Answer:' line; a reply
    that opens with a label (not 'A or B'); a reply that mentions exactly one
    label. Single letters match case-sensitively so the article 'a' is ignored.
    <think> blocks from reasoning models are dropped first."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    letters = all(len(l) == 1 for l in labels)
    flags = 0 if letters else re.I
    canon = {l.lower(): l for l in labels}
    alt = "|".join(re.escape(l) for l in labels)
    lab = rf"(?:(?i:program|option|statement)\s+)?[\*\(\[\s]*({alt})\b"

    def norm(s):
        return canon[s.lower()]

    explicit = re.findall(rf"(?i:choice|answer)\s*\**\s*[:\-]\s*\**\s*{lab}", text, flags)
    explicit += re.findall(rf"\\boxed\{{\s*(?:\\text\{{)?\s*{lab}", text, flags)  # LaTeX style
    if explicit:
        return norm(explicit[-1])
    m = re.match(rf"^[\W_]*{lab}(?!\s+or\b)", text, flags)
    if m:
        return norm(m.group(1))
    found = {norm(x) for x in re.findall(rf"\b({alt})\b", text, flags)}
    if len(found) == 1:
        return found.pop()
    return None


def read_jsonl(path):
    """Load trial records as a DataFrame, skipping any half-written line."""
    import pandas as pd
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return pd.DataFrame(recs)


def seed_for(trial_id):
    return int(hashlib.sha256(trial_id.encode()).hexdigest()[:8], 16)


def call(model, prompt, temperature, seed, max_tokens):
    r = requests.post(OLLAMA, timeout=600, json={
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "options": {"temperature": temperature, "seed": seed, "num_predict": max_tokens},
    })
    r.raise_for_status()
    return r.json()["message"]["content"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=None)
    ap.add_argument("--sample", type=int, default=0, help="run only N random cells")
    args = ap.parse_args()

    exp = importlib.import_module(f"biasbench.experiments.{args.experiment}")
    out = Path(args.out or f"data/raw/{exp.NAME}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if out.exists():
        with out.open(encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["trial_id"])
                except (json.JSONDecodeError, KeyError):
                    pass  # half-written line from a crash/shutdown: that trial is re-run
        # make sure new records start on a fresh line after a truncated one
        if out.stat().st_size and not out.read_bytes().endswith(b"\n"):
            with out.open("a", encoding="utf-8") as f:
                f.write("\n")

    conds = list(exp.conditions())
    if args.sample:  # deterministic subset of cells, for smoke tests
        import random
        conds = random.Random(0).sample(conds, min(args.sample, len(conds)))
    todo = []
    for model in args.models:
        for c in conds:
            for rep in range(args.reps):
                tid = f"{exp.NAME}|{model}|{c['cond_id']}|t{args.temperature}|r{rep}"
                if tid not in done:
                    todo.append((model, c, rep, tid))
    print(f"{len(conds)} conditions x {len(args.models)} models x {args.reps} reps; "
          f"{len(done)} already done, {len(todo)} to run -> {out}")

    lock = threading.Lock()

    def work(item):
        model, c, rep, tid = item
        t0 = time.time()
        reply = call(model, c["prompt"], args.temperature, seed_for(tid),
                     c.get("max_tokens", args.max_tokens))
        rec = {k: v for k, v in c.items() if k != "prompt"}
        if hasattr(exp, "parse"):  # experiment-specific outcome (e.g. a number)
            choice, y = exp.parse(c, reply)
            extra = {}
        else:  # two-option choice
            labels = c.get("label_choices", ["A", "B"])
            choice = parse_choice(reply, labels)
            y = exp.score(c, choice)
            extra = {"chose_first": None if choice is None else int(choice == labels[0])}
        rec.update(trial_id=tid, experiment=exp.NAME, model=model, rep=rep,
                   temperature=args.temperature, reply=reply, choice=choice, y=y,
                   latency_s=round(time.time() - t0, 3), **extra)
        return rec

    # Run models one at a time so only one is loaded in VRAM.
    with out.open("a", encoding="utf-8") as f:
        for model in args.models:
            batch = [t for t in todo if t[0] == model]
            if not batch:
                continue
            with ThreadPoolExecutor(args.workers) as pool:
                futs = [pool.submit(work, t) for t in batch]
                for fut in tqdm(as_completed(futs), total=len(futs), desc=model):
                    rec = fut.result()
                    with lock:
                        f.write(json.dumps(rec) + "\n")
                        f.flush()


if __name__ == "__main__":
    main()
