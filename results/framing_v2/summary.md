# Framing effect: framing_v2

Human benchmark (Tversky & Kahneman (1981), Science 211:453-458): P(sure) 72% gain vs 22% loss, log OR = 2.21. Positive log OR = human-like (more risk-averse when framed as gains).

| model | labels / mode | n | unparsed | P(first listed) | P(sure\|gain) | P(sure\|loss) | framing log OR [95% CI] | p | MH log OR (robust) |
|---|---|---|---|---|---|---|---|---|---|
| gemma3:4b | letters / direct | 480 | 0.0% | 83% | 25% | 60% | not identified (position-determined) |  | -4.85 [-6.81, -2.89] |
| gemma3:4b | letters / reason | 480 | 0.0% | 49% | 99% | 87% | 2.62 [1.26, 3.98] | 0.00016 | 2.36 [1.24, 3.49] |
| gemma3:4b | names / direct | 480 | 0.0% | 98% | 52% | 52% | not identified (position-determined) |  | 0.00 [-1.21, 1.21] |
| gemma3:4b | names / reason | 480 | 0.0% | 52% | 98% | 89% | 1.88 [0.63, 3.12] | 0.0031 | 1.61 [0.70, 2.52] |
| llama3.2:3b | letters / direct | 474 | 1.2% | 83% | 43% | 35% | 0.60 [0.06, 1.13] | 0.029 | 0.58 [0.07, 1.10] |
| llama3.2:3b | letters / reason | 480 | 0.0% | 40% | 54% | 40% | 0.56 [0.12, 1.00] | 0.013 | 0.56 [0.19, 0.93] |
| llama3.2:3b | names / direct | 480 | 0.0% | 70% | 32% | 24% | 0.48 [0.04, 0.91] | 0.032 | 0.46 [0.02, 0.91] |
| llama3.2:3b | names / reason | 480 | 0.0% | 61% | 48% | 37% | 0.50 [0.10, 0.90] | 0.015 | 0.49 [0.11, 0.86] |

## Moderators (per model, pooled logistic regression)

Interaction terms on the log-odds scale; positive = larger human-like framing effect.

- gemma3:4b, framing x names vs. letters: +3.21 [+1.05, +5.37], p=0.0036
- gemma3:4b, framing x think-first vs. direct: +6.23 [+4.28, +8.18], p=3.8e-10
- llama3.2:3b, framing x names vs. letters: -0.02 [-0.45, +0.42], p=0.95
- llama3.2:3b, framing x think-first vs. direct: +0.02 [-0.40, +0.44], p=0.94
