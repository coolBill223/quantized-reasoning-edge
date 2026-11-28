# Truncation and accuracy, RTX 5080 reproduction (vLLM, MATH-500 500 problems, seeds 42/43/44, 32k cap)

Mean ± sample std over the 3 seeds. *untruncated* = accuracy over the problems that finished (easier problems, so not comparable across methods); *Δ finished by both* = accuracy − BF16 on the problems that finished in both the quantized and the BF16 run of the same seed (paired); *truncated & wrong* = share of all problems that are truncated and graded wrong (the upper bound of what stopping on time could recover).

| method | truncated % | acc % (all) | acc % (untruncated) | Δ acc vs BF16, all (pp) | Δ acc vs BF16, finished by both (pp) | n finished by both | truncated & wrong % |
|---|---|---|---|---|---|---|---|
| BF16 | 3.6 ± 0.4 | 85.0 ± 1.3 | 87.9 ± 1.1 | 0.0 ± 0.0 | 0.0 ± 0.0 | 482 ± 2 | 3.3 ± 0.3 |
| GPTQ-W4 | 6.1 ± 0.8 | 83.4 ± 1.4 | 88.0 ± 0.6 | -1.6 ± 0.7 | -0.7 ± 0.5 | 459 ± 4 | 5.3 ± 0.9 |
| AWQ-W4 | 5.2 ± 0.9 | 82.5 ± 0.5 | 86.2 ± 1.2 | -2.5 ± 1.8 | -2.2 ± 1.3 | 460 ± 4 | 4.3 ± 0.8 |
| GPTQ-W3 | 12.6 ± 1.6 | 74.4 ± 0.7 | 83.0 ± 0.7 | -10.6 ± 1.6 | -6.2 ± 0.6 | 427 ± 6 | 10.7 ± 1.3 |
| AWQ-W3 | 57.5 ± 4.8 | 44.6 ± 0.7 | 73.7 ± 2.5 | -40.4 ± 1.6 | -17.9 ± 3.2 | 208 ± 24 | 44.1 ± 2.3 |
