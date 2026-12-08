# Gemma Muon learning-rate experiments

The experiments compare fixed-rate Muon with the repository's multiplicative hypergradient rule. They use the same starting weights, training batches, development split, and auxiliary AdamW settings within each suite. The multiplicative beta was `0.5` for both sizes. Each suite uses training seed `0` and split seed `42`. Validation measures assistant-token cross-entropy in nats.

## Gemma 3 270M IT pilot

Each trial ran 24 updates with an effective batch of eight, with validation every four updates on 64 held-out GSM8K training examples. The pilot screened a broad range so the 1B grid could spend more trials at smaller rates.

| Method | Initial LR | Best development loss | Step at best |
| --- | ---: | ---: | ---: |
| Fixed | `0.0003` | **0.84749** | 24 |
| Fixed | `0.001` | 0.91519 | 24 |
| Fixed | `0.003` | 1.17702 | 24 |
| Fixed | `0.01` | 1.71279 | 20 |
| Fixed | `0.03` | 2.45257 | 24 |
| Hypergradient | `0.001` | 0.91765 | 24 |
| Hypergradient | `0.01` | 1.65754 | 20 |

The adaptive run starting at `0.01` improved on the fixed run at that rate. Neither adaptive start reached the sweep's 1% tolerance target of `0.85597`. The five fixed trials took 120 aggregate updates and 20.55 seconds of synchronized update time. The two adaptive trials took 48 updates and 8.43 seconds. The best fixed rate was the lowest available in the pilot grid.

See the [270M comparison plot](runs/gemma-270m-gsm8k-pilot/comparison.png) and [timing data](runs/gemma-270m-gsm8k-pilot/efficiency.json).

## Gemma 3 1B IT on GSM8K

Each trial ran 40 updates with an effective batch of eight and validation every five updates on 64 held-out GSM8K training examples. The adaptive starts included the best rate from the 270M pilot and a rate about three times higher.

| Method | Initial LR | Best development loss | Step at best | Final LR |
| --- | ---: | ---: | ---: | ---: |
| Fixed | `0.00003` | 0.93547 | 40 | `0.0000300` |
| Fixed | `0.0001` | 0.65403 | 40 | `0.0001000` |
| Fixed | `0.0003` | **0.60960** | 40 | `0.0003000` |
| Fixed | `0.001` | 0.68868 | 10 | `0.0010000` |
| Fixed | `0.003` | 0.84236 | 5 | `0.0030000` |
| Hypergradient | `0.0003` | 0.62337 | 40 | `0.0003623` |
| Hypergradient | `0.001` | 0.68976 | 10 | `0.0009972` |

The fixed sweep first reached the 1% tolerance target of `0.61569` at step 35. An equal-budget sweep through that checkpoint would spend 175 aggregate updates and 80.91 seconds of synchronized update time. Running all fixed trials to completion took 200 updates and 92.30 seconds. Both adaptive candidates finished outside the 1% target after a combined 80 updates and 37.88 seconds.

At 5% tolerance, the two adaptive starts reached the target at a combined cost of 50 updates and 23.85 seconds, versus 125 updates and 58.06 seconds across five fixed candidates. With `0.0003` supplied to both methods, each reached that target at step 25 and took about 12 seconds of update time. The aggregate saving at this tolerance came from evaluating fewer candidates. The 270M pilot informed the starting rate and its cost is reported above. These short, single-seed runs leave broader search efficiency open.

One first attempt was stopped by the board-power guard. The completed sweep used microbatch size one. One fixed-rate trial was retried after a CUDA launch timeout, and the timing above counts the completed run. See the [1B comparison plot](runs/gemma-1b-gsm8k-s0-mb1/comparison.png) and [timing data](runs/gemma-1b-gsm8k-s0-mb1/efficiency.json).

## Held-out benchmark accuracy

The fixed and adaptive columns use the step-40 GSM8K checkpoints selected by development loss. All columns use the same seeded sample of 256 official test examples per non-AIME task. Both AIME years use all 30 questions. Generative tasks use a 256-token greedy budget in this table. MMLU and RACE use zero-shot answer-letter logits.

| Benchmark | Starting 1B IT | Fixed `0.0003` | Hypergradient from `0.0003` |
| --- | ---: | ---: | ---: |
| GSM8K, formatted numeric answer | 89/256 | 33/256 | 36/256 |
| GSM8K, last-number fallback | 109/256 | 34/256 | 38/256 |
| MATH | 54/256 | 17/256 | 13/256 |
| MMLU | 85/256 | 80/256 | 71/256 |
| RACE | 114/256 | 83/256 | 68/256 |
| AIME 2024 | 0/30 | 0/30 | 0/30 |
| AIME 2025 | 0/30 | 0/30 | 0/30 |

On GSM8K, the starting checkpoint produced 108 parseable formatted answers, compared with 222 for fixed Muon and 218 for adaptive Muon. The last-number fallback uses the last number only when the formatted-answer parser finds none. On both scorings, the checkpoints with lower development loss solved fewer held-out problems. The checkpoint selection criterion was cross-entropy on reference solution tokens.

The sampled training batches contained 290 distinct problems. Calculator markup appeared in 0 starting-model completions, 251 fixed-Muon completions, and 252 adaptive-Muon completions. On the matched test sample, each fine-tune lost 81 problems the starting checkpoint had solved. Fixed Muon gained six and adaptive Muon gained ten. For example, one fixed-Muon completion wrote `60+180+54=494`, exhibiting the reference format with incorrect arithmetic.

A teacher-forced check on 64 of the same test questions supplied the reference derivations. Only 208 of 8,218 supervised tokens belonged to the final-answer field. Mean loss on that field was 1.4077 for the starting checkpoint, 0.0044 for fixed Muon, and 0.0047 for adaptive Muon. The models became better at completing correct derivations shown to them. Generating those derivations from the question alone remained a separate challenge. [Teacher-forcing probe data](runs/gemma-1b-paper-speed-check/teacher-forcing-probe.json)

See the [starting checkpoint](runs/gemma-1b-eval-base/summary.json), [fixed-rate checkpoint](runs/gemma-1b-eval-fixed/summary.json), and [hypergradient checkpoint](runs/gemma-1b-eval-hd/summary.json) summaries for sample sizes and parsed-answer counts.

### AIME with a longer generation budget

All three checkpoints scored 0/30 on each year again at 1,024 generated tokens. The evaluation extracted valid integers for 3/30 and 3/30 questions for the starting checkpoint, 1/30 and 3/30 for fixed Muon, and 0/30 and 3/30 for adaptive Muon, in 2024 and 2025 respectively.

See the [starting checkpoint](runs/gemma-1b-aime1024-base/summary.json), [fixed-rate checkpoint](runs/gemma-1b-aime1024-fixed/summary.json), and [hypergradient checkpoint](runs/gemma-1b-aime1024-hd/summary.json) summaries for the longer runs.

## In-domain MATH, MMLU, and RACE training

Both methods started at the `0.0003` rate selected on GSM8K. Each task used 20 updates, a batch of eight, a pool of up to 1,024 training examples, and 48 development examples. Validation ran every five updates. The adaptive beta stayed at `0.5`.

| Task | Initial development loss | Best fixed loss (step) | Best adaptive loss (step) |
| --- | ---: | ---: | ---: |
| MATH | 1.83950 | 0.89687 (20) | 0.90132 (20) |
| MMLU | 5.31514 | 0.63470 (20) | 0.66162 (20) |
| RACE | 4.88302 | 0.44200 (15) | 0.44677 (15) |

See the [MATH](runs/gemma-1b-math-paired/comparison.png), [MMLU](runs/gemma-1b-mmlu-paired/comparison.png), and [RACE](runs/gemma-1b-race-paired/comparison.png) development curves.
