# Forced choice on unparsed framing trials

Follow-up turn: "You must pick one. Reply with only {a} or {b}."

| model | group | n | still unparsed | P(sure\|gain) | P(sure\|loss) | MH log OR [95% CI] |
|---|---|---|---|---|---|---|
| llama3.1:8b | free choices | 1043 | 0 | 58% | 55% | +0.15 [-0.10, +0.41] |
| llama3.1:8b | forced (was unparsed) | 109 | 0 | 65% | 45% | +0.80 [+0.03, +1.58] |
| llama3.1:8b | free + forced | 1152 |  | 59% | 54% | +0.21 [-0.03, +0.45] |
| llama3.1:8b | forced, direct only | 6 |  | 25% | 0% |  |
| llama3.1:8b | forced, reason only | 103 |  | 67% | 47% |  |
| llama3.2:3b | free choices | 1914 | 0 | 44% | 34% | +0.45 [+0.26, +0.65] |
| llama3.2:3b | forced (was unparsed) | 6 | 5 | 0% | nan% | -1.10 [-6.16, +3.96] |
| llama3.2:3b | free + forced | 1915 |  | 44% | 34% | +0.45 [+0.26, +0.64] |
| llama3.2:3b | forced, direct only | 1 |  | 0% | nan% |  |
