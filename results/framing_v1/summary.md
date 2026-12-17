# Framing effect: framing

Human benchmark (Tversky & Kahneman (1981), Science 211:453-458): P(sure) 72% gain vs 22% loss, log OR = 2.21. Positive log OR = human-like (more risk-averse when framed as gains).

| model | labels / mode | n | unparsed | P(first listed) | P(sure\|gain) | P(sure\|loss) | framing log OR [95% CI] | p | MH log OR (robust) |
|---|---|---|---|---|---|---|---|---|---|
| gemma3:4b | letters / direct | 480 | 0.0% | 82% | 25% | 59% | -4.62 [-6.60, -2.64] | 4.8e-06 | -3.85 [-5.03, -2.67] |
| llama3.2:3b | letters / direct | 477 | 0.6% | 80% | 46% | 34% | 0.79 [0.27, 1.31] | 0.0031 | 0.76 [0.29, 1.24] |

## Moderators (per model, pooled logistic regression)

Interaction terms on the log-odds scale; positive = larger human-like framing effect.

