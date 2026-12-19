"""Live progress for a running experiment. Reads the output file only.

    python -m biasbench.progress [data/raw/framing_v2.jsonl] [--total 3840]
"""

import argparse
import json
import os
import time
from collections import Counter, deque
from pathlib import Path


def bar(frac, width=30):
    n = int(frac * width)
    return "#" * n + "-" * (width - n)


def fmt_secs(s):
    s = int(s)
    return f"{s // 3600}h {s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m {s % 60:02d}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default="data/raw/framing_v2.jsonl")
    ap.add_argument("--total", type=int, default=3840)
    ap.add_argument("--every", type=float, default=3)
    args = ap.parse_args()
    path = Path(args.path)

    history = deque(maxlen=40)  # (time, count) samples for the rate estimate
    while True:
        recs = []
        if path.exists():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    try:
                        recs.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass  # line still being written
        done = len(recs)
        now = time.time()
        history.append((now, done))
        t0, c0 = history[0]
        rate = (done - c0) / (now - t0) if now > t0 and done > c0 else 0

        by_model = Counter(r["model"] for r in recs)
        by_mode = Counter(r.get("mode", "direct") for r in recs)
        unparsed = sum(r.get("choice") is None for r in recs)
        last = recs[-1] if recs else None

        os.system("cls" if os.name == "nt" else "clear")
        frac = done / args.total if args.total else 0
        print(f"biasbench  |  {path.name}\n")
        print(f"  [{bar(frac)}] {done}/{args.total}  ({frac:.1%})")
        if done >= args.total:
            print("\n  Done! You can close this tab.")
            break
        eta = fmt_secs((args.total - done) / rate) if rate else "estimating..."
        print(f"  speed: {rate * 60:.0f} trials/min   time left: ~{eta}\n")
        for m in sorted(by_model):
            print(f"  {m:<14} {by_model[m]:>5} trials")
        print(f"\n  answer-only: {by_mode['direct']}   think-first: {by_mode['reason']}"
              f"   unparsed: {unparsed}")
        if last:
            reply = " ".join(last["reply"].split())[:90]
            # describe the trial with whatever design fields this experiment has
            tags = [str(last[k]) for k in ("item", "frame", "anchor", "source", "conjunct",
                                           "labels", "mode") if last.get(k) not in (None, "")]
            print(f"\n  latest: {last['model']} | {' '.join(tags)} -> {last.get('choice')}")
            print(f"  \"{reply}\"")
        print("\n  (refreshes every few seconds; closing this doesn't stop the run)")
        time.sleep(args.every)


if __name__ == "__main__":
    main()
