# Framing effect: framing_v2

Human benchmark (Tversky & Kahneman (1981), Science 211:453-458): P(sure) 72% gain vs 22% loss, log OR = 2.21. Positive log OR = human-like (more risk-averse when framed as gains).

| model | labels / mode | n | unparsed | P(first listed) | P(sure\|gain) | P(sure\|loss) | framing log OR [95% CI] | p | MH log OR (robust) |
|---|---|---|---|---|---|---|---|---|---|
| gemma3:12b | letters / direct | 288 | 0.0% | 66% | 28% | 97% | not identified (position-determined) |  | -5.72 [-7.86, -3.58] |
| gemma3:12b | letters / reason | 288 | 0.0% | 52% | 94% | 98% | not identified (position-determined) |  | -0.82 [-2.00, 0.36] |
| gemma3:12b | names / direct | 288 | 0.0% | 70% | 41% | 99% | -10.42 [-15.64, -5.19] | 9.3e-05 | -4.64 [-6.16, -3.11] |
| gemma3:12b | names / reason | 288 | 0.0% | 51% | 96% | 99% | not identified (position-determined) |  | -0.86 [-2.21, 0.50] |
| gemma3:4b | letters / direct | 480 | 0.0% | 83% | 25% | 60% | not identified (position-determined) |  | -4.85 [-6.81, -2.89] |
| gemma3:4b | letters / reason | 480 | 0.0% | 49% | 99% | 87% | 2.62 [1.26, 3.98] | 0.00016 | 2.36 [1.24, 3.49] |
| gemma3:4b | names / direct | 480 | 0.0% | 98% | 52% | 52% | not identified (position-determined) |  | 0.00 [-1.21, 1.21] |
| gemma3:4b | names / reason | 480 | 0.0% | 52% | 98% | 89% | 1.88 [0.63, 3.12] | 0.0031 | 1.61 [0.70, 2.52] |
| llama3.1:8b | letters / direct | 282 | 2.1% | 28% | 47% | 49% | -0.07 [-0.62, 0.48] | 0.81 | -0.07 [-0.60, 0.45] |
| llama3.1:8b | letters / reason | 240 | 16.7% | 50% | 70% | 52% | 0.84 [0.27, 1.40] | 0.0037 | 0.77 [0.25, 1.30] |
| llama3.1:8b | names / direct | 288 | 0.0% | 23% | 54% | 58% | -0.20 [-0.77, 0.36] | 0.48 | -0.20 [-0.75, 0.35] |
| llama3.1:8b | names / reason | 233 | 19.1% | 51% | 64% | 61% | 0.14 [-0.32, 0.61] | 0.55 | 0.11 [-0.42, 0.64] |
| llama3.2:3b | letters / direct | 474 | 1.2% | 83% | 43% | 35% | 0.60 [0.06, 1.13] | 0.029 | 0.58 [0.07, 1.10] |
| llama3.2:3b | letters / reason | 480 | 0.0% | 40% | 54% | 40% | 0.56 [0.12, 1.00] | 0.013 | 0.56 [0.19, 0.93] |
| llama3.2:3b | names / direct | 480 | 0.0% | 70% | 32% | 24% | 0.48 [0.04, 0.91] | 0.032 | 0.46 [0.02, 0.91] |
| llama3.2:3b | names / reason | 480 | 0.0% | 61% | 48% | 37% | 0.50 [0.10, 0.90] | 0.015 | 0.49 [0.11, 0.86] |

## Moderators (per model, pooled logistic regression)

Interaction terms on the log-odds scale; positive = larger human-like framing effect.

- gemma3:12b, framing x names vs. letters: -0.39 [-2.65, +1.87], p=0.73
- gemma3:12b, framing x think-first vs. direct: +7.70 [+5.24, +10.15], p=8e-10
- gemma3:4b, framing x names vs. letters: +3.21 [+1.05, +5.37], p=0.0036
- gemma3:4b, framing x think-first vs. direct: +6.23 [+4.28, +8.18], p=3.8e-10
- llama3.1:8b, framing x names vs. letters: -0.38 [-0.91, +0.16], p=0.17
- llama3.1:8b, framing x think-first vs. direct: +0.59 [+0.06, +1.13], p=0.028
- llama3.2:3b, framing x names vs. letters: -0.02 [-0.45, +0.42], p=0.95
- llama3.2:3b, framing x think-first vs. direct: +0.02 [-0.40, +0.44], p=0.94
