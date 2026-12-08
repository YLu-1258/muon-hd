# Learning-rate search coverage

The poster's fixed-LR baseline already reports winners from the finer search.
“Best tested fixed LR” is the correct label; these experiments do not establish
a globally optimal rate. The small LR table reports chosen hyperparameters,
whereas the main results table reports their validation losses and test scores.

| Search | Candidate rates | Replication |
|---|---|---|
| Original coarse fixed grid, all four tasks | 0.002, 0.006, 0.02, 0.06, 0.2 | Training seed 0 |
| Finer GSM8K fixed grid | 0.00025, 0.0005, 0.001, 0.0015, 0.001791, 0.00186, 0.002 | All seven candidates on seeds 1, 2, 3; 120 updates each |
| Finer MATH/MMLU/RACE fixed grid | 0.0005, 0.001, 0.00125, 0.0015, 0.00175 | All five candidates on seed 0; selected rate confirmed on seeds 1, 2, 3; 250 updates each |
| GSM8K cosine peak grid | 0.0005, 0.001, 0.0015, 0.001791, 0.002 | All five peaks on seeds 1, 2, 3; 120 updates each |
| MATH/MMLU/RACE cosine | 0.002 | Seeds 1, 2, 3; no peak sweep |

Additional controls include fixed restarts at learned rates, linear decay,
cosine warmup, and learned-peak cosine restarts. The three-seed GSM8K follow-up
also compared multiplicative beta values 0.02, 0.1, 0.5, 0.75, 0.95 and additive
beta values 1e-6, 1e-5, 1e-4, 0.001, each starting at LR 0.002.

## Finer GSM8K fixed-rate validation results

| Fixed LR | Mean best validation loss | Sample SD |
|---|---:|---:|
| 0.00025 | 0.61268 | 0.00289 |
| 0.0005 | 0.61393 | 0.00361 |
| 0.001 | 0.63267 | 0.00428 |
| 0.0015 | 0.65222 | 0.00395 |
| 0.001791 | 0.66442 | 0.00317 |
| 0.00186 | 0.66728 | 0.00328 |
| 0.002 | 0.67257 | 0.00250 |

The GSM8K poster baseline selects the rate separately within each seed, then
averages test results. Its LR entry “0.00025–0.0005” means seeds selected either
of those discrete candidates. MATH, MMLU, and RACE selected 0.0005 using seed-0
discovery and held that selection fixed for the three confirmation seeds.

Selection used validation loss, not test accuracy. Full-test evaluation was
performed for selected conditions, not every rate in every grid. The winning
fixed rates lie at the lower edge of the tested grids; still smaller rates
remain an open comparison. Cosine peak tuning was only expanded on GSM8K.

Source: `experiments/llama/reviewer.py` and
`results/llama-20261207/FINAL_RESULTS.md`, plus the cosine campaign's saved
configs and evaluation selection manifest.

## Learned final rates used in fixed-rate restart controls

| Task | Minimum over three seeds | Maximum over three seeds |
|---|---:|---:|
| GSM8K | 0.0017519892 | 0.0017824907 |
| MATH | 0.0013203726 | 0.0013643752 |
| MMLU | 0.0011623659 | 0.0013740167 |
| RACE | 0.0010430897 | 0.0011456818 |

GSM8K uses multiplicative beta 0.75 donors; the other tasks use their selected
multiplicative-HD settings. These are the rates actually recorded in the
matched-endpoint restart configs, not the learned 20-update cosine peaks.
All donors started at 0.002. These ranges summarize variation across seeds,
not continuous search intervals.
