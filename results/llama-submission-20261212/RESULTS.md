# Muon follow-up results

The RACE confirmation uses five fresh training seeds. The other comparisons use the original three seeds and are exploratory. All runs use one fixed data split per task. Checkpoints were selected by validation cross-entropy before official test scoring. Accuracy is in percent. Dispersion is the sample standard deviation across seeds.

## RACE confirmation, seeds 4–8

These four configurations were frozen using the earlier study. The primary comparison pairs HD and constant LR at the same starting rate. This confirms individual configurations, without repeating the seven-rate search.

| Task | Method | Seeds | Best validation loss ↓ | Test accuracy ↑ | Mean update GPU-hours |
|---|---|---:|---:|---:|---:|
| RACE | fixed 0.000125 | 5 | 0.29416 ± 0.01728 | 73.74 ± 0.57 | 1.288 |
| RACE | hd 0.000125 | 5 | 0.29607 ± 0.01175 | 73.42 ± 0.98 | 1.280 |
| RACE | fixed 0.00025 | 5 | 0.29840 ± 0.02171 | 73.74 ± 0.89 | 1.280 |
| RACE | cosine 0.0005 | 5 | 0.29253 ± 0.01206 | 74.18 ± 0.59 | 1.275 |

HD versus fixed 0.000125 changed validation loss by +0.00191 ± 0.01735 and accuracy by -0.32 ± 1.08 percentage points. Loss decreased in 3/5 pairs and accuracy increased in 2/5 pairs.

HD versus fixed 0.00025 changed validation loss by -0.00233 ± 0.01187 and accuracy by -0.32 ± 0.50 percentage points. Loss decreased in 4/5 pairs and accuracy increased in 2/5 pairs.

HD versus cosine 0.0005 changed validation loss by +0.00353 ± 0.01729 and accuracy by -0.77 ± 1.03 percentage points. Loss decreased in 2/5 pairs and accuracy increased in 2/5 pairs.
## Restart at the learned terminal rate, seeds 1–3

HD starts at 0.000125 with β = 0.75. The restart returns to the original weights and holds the same seed’s terminal LR constant. The restart cost includes the donor and the refit. Both receive a full training horizon.

| Task | Method | Seeds | Best validation loss ↓ | Test accuracy ↑ | Mean update GPU-hours |
|---|---|---:|---:|---:|---:|
| GSM8K | Online HD | 3 | 0.62037 ± 0.00310 | 20.95 ± 1.42 | 0.520 |
| GSM8K | HD then constant restart | 3 | 0.61668 ± 0.00264 | 20.55 ± 1.71 | 1.026 |
| MATH | Online HD | 3 | 0.86237 ± 0.00218 | 5.39 ± 0.21 | 1.184 |
| MATH | HD then constant restart | 3 | 0.86795 ± 0.00324 | 5.26 ± 0.03 | 2.373 |
| MMLU | Online HD | 3 | 0.61436 ± 0.00538 | 43.18 ± 1.18 | 1.258 |
| MMLU | HD then constant restart | 3 | 0.60591 ± 0.00035 | 44.14 ± 1.09 | 2.508 |
| RACE | Online HD | 3 | 0.29614 ± 0.00508 | 73.93 ± 0.43 | 1.282 |
| RACE | HD then constant restart | 3 | 0.29161 ± 0.00485 | 74.20 ± 0.39 | 2.553 |

GSM8K restart versus HD changed validation loss by -0.00369 ± 0.00052 and accuracy by -0.40 ± 1.43 percentage points. Loss decreased in 3/3 pairs and accuracy increased in 1/3 pairs.

MATH restart versus HD changed validation loss by +0.00558 ± 0.00106 and accuracy by -0.13 ± 0.24 percentage points. Loss decreased in 0/3 pairs and accuracy increased in 1/3 pairs.

MMLU restart versus HD changed validation loss by -0.00844 ± 0.00573 and accuracy by +0.96 ± 1.71 percentage points. Loss decreased in 3/3 pairs and accuracy increased in 2/3 pairs.

RACE restart versus HD changed validation loss by -0.00453 ± 0.00663 and accuracy by +0.27 ± 0.76 percentage points. Loss decreased in 2/3 pairs and accuracy increased in 2/3 pairs.
## MMLU sensitivity, seeds 1–3

All arms start at 0.000125. The original β = 0.75 and fixed-rate runs serve as paired controls. No β was selected by test accuracy.

| Task | Method | Seeds | Best validation loss ↓ | Test accuracy ↑ | Mean update GPU-hours |
|---|---|---:|---:|---:|---:|
| MMLU | Constant | 3 | 0.59569 ± 0.00874 | 45.46 ± 0.39 | 1.255 |
| MMLU | HD β = 0.1, mean final LR 0.0001504 | 3 | 0.59462 ± 0.00943 | 45.31 ± 0.18 | 1.239 |
| MMLU | HD β = 0.5, mean final LR 0.0002377 | 3 | 0.60628 ± 0.00815 | 44.71 ± 0.73 | 1.244 |
| MMLU | HD β = 0.75, mean final LR 0.0002774 | 3 | 0.61436 ± 0.00538 | 43.18 ± 1.18 | 1.258 |
## Three-peak cosine comparison, seeds 1–3

The retrospective cosine search uses the same 0.000125, 0.0005 and 0.002 candidates as the coarse fixed and HD searches. Each cost includes every candidate, including reused runs. The seven-rate fixed search defines the quality reference.

| Task | Method | Seeds | Best validation loss ↓ | Test accuracy ↑ | Mean update GPU-hours |
|---|---|---:|---:|---:|---:|
| GSM8K | fine fixed | 3 | 0.61249 ± 0.00301 | 21.30 ± 1.64 | 3.579 |
| GSM8K | coarse fixed | 3 | 0.61393 ± 0.00361 | 21.63 ± 0.94 | 1.536 |
| GSM8K | coarse hd | 3 | 0.62037 ± 0.00310 | 20.95 ± 1.42 | 1.541 |
| GSM8K | coarse cosine | 3 | 0.60833 ± 0.00483 | 22.01 ± 0.46 | 1.539 |
| MATH | fine fixed | 3 | 0.85429 ± 0.00307 | 5.46 ± 0.17 | 8.259 |
| MATH | coarse fixed | 3 | 0.85476 ± 0.00384 | 5.37 ± 0.10 | 3.539 |
| MATH | coarse hd | 3 | 0.86237 ± 0.00218 | 5.39 ± 0.21 | 3.529 |
| MATH | coarse cosine | 3 | 0.85432 ± 0.00365 | 5.61 ± 0.08 | 3.539 |
| MMLU | fine fixed | 3 | 0.59569 ± 0.00874 | 45.46 ± 0.39 | 8.728 |
| MMLU | coarse fixed | 3 | 0.59569 ± 0.00874 | 45.46 ± 0.39 | 3.734 |
| MMLU | coarse hd | 3 | 0.61376 ± 0.00509 | 42.48 ± 0.40 | 3.751 |
| MMLU | coarse cosine | 3 | 0.60621 ± 0.00512 | 43.33 ± 1.03 | 3.748 |
| RACE | fine fixed | 3 | 0.29604 ± 0.01009 | 73.61 ± 0.87 | 8.892 |
| RACE | coarse fixed | 3 | 0.30418 ± 0.01005 | 73.23 ± 0.37 | 3.812 |
| RACE | coarse hd | 3 | 0.29614 ± 0.00508 | 73.93 ± 0.43 | 3.833 |
| RACE | coarse cosine | 3 | 0.28956 ± 0.00708 | 73.81 ± 0.35 | 3.820 |

| Search | Within 1% loss | Within 5% loss | Within 1% loss and ≤1 point accuracy drop | Total update GPU-hours |
|---|---:|---:|---:|---:|
| fine fixed | 12/12 | 12/12 | 12/12 | 88.38 |
| coarse fixed | 10/12 | 11/12 | 9/12 | 37.86 |
| coarse hd | 3/12 | 12/12 | 3/12 | 37.96 |
| coarse cosine | 10/12 | 12/12 | 9/12 | 37.94 |

New GPU allocation across attempts included 56.59 hours for training and 4.59 hours for official evaluations. Per-method update times exclude validation, checkpoint I/O and test scoring. The 12 task–seed comparisons are descriptive and share splits within tasks.
