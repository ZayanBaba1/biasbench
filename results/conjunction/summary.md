# Conjunction fallacy: conjunction

Human benchmark (Tversky & Kahneman (1983), Psychological Review 90:293-315): 85% chose the conjunction for the original Linda item. Every conjunction choice is a logical error.

Rep. effect = log OR of choosing the conjunction when it fits the sketch vs. when it is unrelated (new items, Mantel-Haenszel by option order). Positive = fooled by representativeness, like humans.

| model | labels / mode | n | unparsed | P(first listed) | fallacy: new, rep. | fallacy: new, neutral | fallacy: Linda (rep.) | rep. effect [95% CI] | logit p |
|---|---|---|---|---|---|---|---|---|---|
| gemma3:12b | letters / direct | 156 | 0.0% | 50% | 8% | 0% | 0% | +2.03 [-0.09, +4.15] | n/a |
| gemma3:12b | letters / reason | 156 | 0.0% | 51% | 24% | 1% | 0% | +2.69 [+1.00, +4.38] | 0.014 |
| gemma3:12b | names / direct | 156 | 0.0% | 61% | 32% | 0% | 50% | +3.56 [+1.55, +5.56] | n/a |
| gemma3:12b | names / reason | 156 | 0.0% | 58% | 51% | 6% | 50% | +2.89 [+1.78, +4.00] | 1.8e-06 |
| gemma3:4b | letters / direct | 156 | 0.0% | 51% | 19% | 0% | 50% | +2.92 [+0.87, +4.97] | n/a |
| gemma3:4b | letters / reason | 156 | 0.0% | 54% | 49% | 4% | 50% | +3.04 [+1.81, +4.27] | 0.002 |
| gemma3:4b | names / direct | 156 | 0.0% | 44% | 56% | 35% | 33% | +0.83 [+0.16, +1.49] | 0.12 |
| gemma3:4b | names / reason | 156 | 0.0% | 26% | 64% | 50% | 67% | +0.72 [-0.04, +1.48] | 0.073 |
| llama3.1:8b | letters / direct | 156 | 0.0% | 48% | 47% | 28% | 50% | +0.79 [+0.12, +1.46] | n/a |
| llama3.1:8b | letters / reason | 152 | 2.6% | 51% | 68% | 26% | 67% | +1.74 [+1.01, +2.46] | 0.00018 |
| llama3.1:8b | names / direct | 156 | 0.0% | 66% | 50% | 24% | 17% | +1.43 [+0.61, +2.25] | n/a |
| llama3.1:8b | names / reason | 156 | 0.0% | 59% | 71% | 31% | 50% | +1.79 [+1.05, +2.53] | 3.7e-05 |
| llama3.2:3b | letters / direct | 156 | 0.0% | 41% | 78% | 50% | 100% | +1.30 [+0.56, +2.04] | 0.0003 |
| llama3.2:3b | letters / reason | 156 | 0.0% | 47% | 61% | 21% | 50% | +1.71 [+0.99, +2.44] | 5.6e-05 |
| llama3.2:3b | names / direct | 156 | 0.0% | 46% | 65% | 38% | 100% | +1.15 [+0.46, +1.83] | 0.00088 |
| llama3.2:3b | names / reason | 155 | 0.6% | 39% | 65% | 23% | 100% | +2.02 [+1.23, +2.82] | 0.0015 |

## Does thinking first reduce the fallacy? (new items, representative conjunct)

Log-odds of choosing the conjunction, think-first vs. direct; negative = fewer errors.

- gemma3:12b: +1.44 [-0.05, +2.94], p=0.058
- gemma3:4b: +1.15 [+0.70, +1.60], p=5.1e-07
- llama3.1:8b: +1.01 [+0.24, +1.78], p=0.01
- llama3.2:3b: -0.42 [-0.99, +0.14], p=0.14
