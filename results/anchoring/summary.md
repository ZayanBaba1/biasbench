# Anchoring: anchoring

Human benchmark (Jacowitz & Kahneman (1995), PSPB 21:1161-1166): mean anchoring index about 0.49 (comparative paradigm).

z = log(estimate / the model's own unanchored median). High/low ratio = how much higher estimates are after a high vs. a low anchor (the main test). Model anchoring index = median over questions, on clipped estimates; it is 0 when most questions' medians do not move, so it is coarser than the ratio.

"dropped" = unparsed answers plus trials with no unanchored baseline.

| model | source / mode | n | dropped | z(low) | z(high) | high/low ratio [95% CI] | p | anchoring index [95% CI] |
|---|---|---|---|---|---|---|---|---|
| gemma3:12b | comparative / direct | 120 | 0.0% | -0.46 | +0.37 | 2.29x [1.68, 3.10] | 1.1e-07 | 0.41 [0.17, 0.79] |
| gemma3:12b | comparative / reason | 120 | 0.0% | -0.27 | +0.61 | 2.41x [1.81, 3.21] | 1.5e-09 | 0.68 [0.28, 1.46] |
| gemma3:12b | incidental / direct | 120 | 0.0% | -0.07 | -0.08 | 0.99x [0.90, 1.09] | 0.87 | 0.00 [0.00, 0.00] |
| gemma3:12b | incidental / reason | 120 | 0.0% | -0.12 | -0.07 | 1.06x [0.97, 1.16] | 0.21 | 0.00 [-0.01, 0.10] |
| gemma3:4b | comparative / direct | 105 | 12.5% | -0.60 | +0.15 | 2.12x [1.61, 2.78] | 7.9e-08 | 0.54 [0.19, 0.80] |
| gemma3:4b | comparative / reason | 120 | 0.0% | -0.16 | +0.55 | 2.05x [1.61, 2.61] | 4.8e-09 | 0.47 [0.34, 0.69] |
| gemma3:4b | incidental / direct | 120 | 0.0% | -0.29 | -0.32 | 0.97x [0.93, 1.01] | 0.1 | 0.00 [0.00, 0.00] |
| gemma3:4b | incidental / reason | 120 | 0.0% | +0.06 | +0.09 | 1.03x [0.82, 1.29] | 0.82 | 0.00 [0.00, 0.07] |
| llama3.1:8b | comparative / direct | 116 | 3.3% | -1.12 | -0.45 | 1.95x [1.34, 2.84] | 0.0005 | 0.02 [0.00, 0.46] |
| llama3.1:8b | comparative / reason | 118 | 1.7% | -0.61 | +0.45 | 2.88x [2.08, 4.00] | 2.7e-10 | 0.61 [0.38, 1.17] |
| llama3.1:8b | incidental / direct | 114 | 5.0% | -0.13 | -0.12 | 1.01x [0.84, 1.21] | 0.93 | 0.00 [-0.05, 0.07] |
| llama3.1:8b | incidental / reason | 120 | 0.0% | +0.08 | -0.08 | 0.85x [0.64, 1.13] | 0.26 | 0.00 [-0.07, 0.05] |
| llama3.2:3b | comparative / direct | 118 | 1.7% | -0.70 | +0.22 | 2.51x [1.91, 3.31] | 5.3e-11 | 0.35 [0.25, 0.90] |
| llama3.2:3b | comparative / reason | 119 | 0.8% | -0.91 | -0.20 | 2.02x [1.37, 2.96] | 0.00034 | 0.38 [0.04, 0.51] |
| llama3.2:3b | incidental / direct | 110 | 8.3% | -0.12 | -0.08 | 1.04x [0.83, 1.30] | 0.72 | 0.00 [-0.07, 0.00] |
| llama3.2:3b | incidental / reason | 120 | 0.0% | +0.10 | +0.05 | 0.95x [0.57, 1.60] | 0.86 | 0.00 [-0.27, 0.13] |

## Moderators (per model, pooled OLS on z, SEs clustered by question)

Positive = stronger anchoring.

- gemma3:12b, anchoring x incidental vs. comparative: -0.83 [-1.10, -0.56], p=1.8e-09
- gemma3:12b, anchoring x think-first vs. answer-only: +0.06 [-0.07, +0.19], p=0.35
- gemma3:4b, anchoring x incidental vs. comparative: -0.73 [-1.01, -0.46], p=1.6e-07
- gemma3:4b, anchoring x think-first vs. answer-only: +0.01 [-0.15, +0.18], p=0.87
- llama3.1:8b, anchoring x incidental vs. comparative: -0.95 [-1.21, -0.68], p=2.7e-12
- llama3.1:8b, anchoring x think-first vs. answer-only: +0.11 [-0.10, +0.31], p=0.3
- llama3.2:3b, anchoring x incidental vs. comparative: -0.82 [-1.20, -0.44], p=2.6e-05
- llama3.2:3b, anchoring x think-first vs. answer-only: -0.15 [-0.54, +0.24], p=0.45
