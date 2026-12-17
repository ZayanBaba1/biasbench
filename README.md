# biasbench: Do LLMs think like humans?

Controlled replications of classic cognitive-bias experiments on open-weight
language models, run locally with [Ollama](https://ollama.com). The goal is
**inference, not prediction**: estimate the size of each bias with honest
uncertainty, test what moderates it (model size, family, reasoning), and
compare it to the human effect sizes from the original studies.

## Status

| Experiment | Human source | Status |
|---|---|---|
| Framing (Asian disease) | Tversky & Kahneman (1981) | pilot |
| Anchoring | Tversky & Kahneman (1974) | planned |
| Conjunction fallacy (Linda) | Tversky & Kahneman (1983) | planned |
| Base-rate neglect | Kahneman & Tversky (1973) | planned |
| Decoy effect | Huber, Payne & Puto (1982) | planned |

## Design (framing)

**v1 pilot** (letters, answer-only; 96 cells × 5 samples × 2 models): both
models picked whichever option was labeled "A" ~80% of the time, swamping
the framing signal. Counterbalancing option order is what exposed this.

**v2** adds two factors to pull apart label bias, position bias and reasoning:

- 6 scenarios × 4 stakes (N) × 2 frames × 2 option orders
  × 2 label schemes (A/B vs. neutral names like Kestrel/Harbor)
  × 2 response modes (answer-only vs. think-first) = 384 cells
- 5 samples per cell at temperature 0.7, seeded for reproducibility
- Scenarios are rewritten so models can't simply recall the textbook item
- Per cell: logistic regression `y ~ frame + order + scenario`, SEs clustered
  by item; pooled model tests frame × labels and frame × mode interactions

## Findings so far (framing v2, 3,840 trials, 2 models)

Full tables: [results/framing_v2/summary.md](results/framing_v2/summary.md).

1. **Answer-only choices are mostly position bias.** Gemma 3 4B picks the
   first-listed option 98% of the time with neutral names. Its apparent
   *reversed* framing effect (MH log OR −4.85) appears only with A/B
   labels and vanishes with names (0.00), so it's a label artifact, not a
   risk preference.
2. **Thinking first removes position bias** (P(first) ≈ 50% for Gemma) and
   reveals a near-human framing *log odds ratio* (1.6–2.4 vs. 2.21 in humans),
   but at a very different baseline: Gemma picks the sure option 87–99% of the
   time in *both* frames. 70% of its rationales compute the expected value and
   71% call the problem "classic," which points to a learned
   "avoid catastrophe" rule rather than human-style framing.
3. **Llama 3.2 3B shows a small, stable human-direction framing effect**
   (log OR ≈ 0.5–0.6, about a quarter of the human size) that doesn't change
   with label type or reasoning (interactions ≈ 0, p > 0.9).

Methodological takeaway: forced-choice LLM evaluations that don't
counterbalance order and labels can report effects that are entirely artifacts.

## Usage

```bash
ollama pull llama3.2:3b
python -m biasbench.run --experiment framing --models llama3.2:3b gemma3:4b --reps 5
python -m biasbench.analyze_framing data/raw/framing_v2.jsonl results/framing_v2
python -m pytest tests
```

The runner is resumable: re-running skips trials already in `data/raw/`.

## Layout

```
biasbench/
  experiments/framing.py   stimuli, human benchmark, scoring
  run.py                   Ollama runner + answer parser
  analyze_framing.py       stats + plot -> results/framing/
```
