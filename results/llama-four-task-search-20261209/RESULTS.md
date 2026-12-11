# Four-task cosine and HD search results

All candidates receive full training. Selection uses validation CE, never test accuracy. Means below are across three seeds; see results.json for paired results, timing, and quality targets.

| Task | Search | Candidates/seed | Best validation CE | Test accuracy (%) | Search GPU hours (updates) | Within 1% / 5% CE |
|---|---|---:|---:|---:|---:|---|
| GSM8K | fine_fixed | 7 | 0.61249 | 21.30 ± 1.64 | 3.579 | 3/3 / 3/3 |
| GSM8K | coarse_fixed | 3 | 0.61393 | 21.63 ± 0.94 | 1.536 | 3/3 / 3/3 |
| GSM8K | coarse_hd | 3 | 0.62037 | 20.95 ± 1.42 | 1.541 | 0/3 / 3/3 |
| GSM8K | cosine | 9 | 0.60813 | 21.53 ± 0.53 | 4.616 | 3/3 / 3/3 |
| MATH | fine_fixed | 7 | 0.85429 | 5.46 ± 0.17 | 8.259 | 3/3 / 3/3 |
| MATH | coarse_fixed | 3 | 0.85476 | 5.37 ± 0.10 | 3.539 | 3/3 / 3/3 |
| MATH | coarse_hd | 3 | 0.86237 | 5.39 ± 0.21 | 3.529 | 1/3 / 3/3 |
| MATH | cosine | 9 | 0.85422 | 5.61 ± 0.08 | 10.613 | 3/3 / 3/3 |
| MMLU | fine_fixed | 7 | 0.59569 | 45.46 ± 0.39 | 8.728 | 3/3 / 3/3 |
| MMLU | coarse_fixed | 3 | 0.59569 | 45.46 ± 0.39 | 3.734 | 3/3 / 3/3 |
| MMLU | coarse_hd | 3 | 0.61376 | 42.48 ± 0.40 | 3.751 | 0/3 / 3/3 |
| MMLU | cosine | 9 | 0.60367 | 45.08 ± 1.12 | 11.232 | 2/3 / 3/3 |
| RACE | fine_fixed | 7 | 0.29604 | 73.61 ± 0.87 | 8.892 | 3/3 / 3/3 |
| RACE | coarse_fixed | 3 | 0.30418 | 73.23 ± 0.37 | 3.812 | 1/3 / 2/3 |
| RACE | coarse_hd | 3 | 0.29614 | 73.93 ± 0.43 | 3.833 | 2/3 / 3/3 |
| RACE | cosine | 9 | 0.28956 | 73.81 ± 0.35 | 11.462 | 3/3 / 3/3 |

## Interpretation

A smaller search only supports an efficiency claim if it reaches comparable quality. Compare coarse HD with both coarse fixed (same starts) and fine fixed. Beta 0.75 and all grids use prior information; no claim of eliminating prior tuning. Three seeds provide descriptive variation, not proof of statistical equivalence. Logged run GPU seconds include validation/checkpoint work; official evaluation time is reported separately.

GSM8K: coarse HD reached the 1% validation target with less update GPU time in 0/3 seeds; also retaining test accuracy within 1 percentage point in 0/3 seeds.
MATH: coarse HD reached the 1% validation target with less update GPU time in 1/3 seeds; also retaining test accuracy within 1 percentage point in 1/3 seeds.
MMLU: coarse HD reached the 1% validation target with less update GPU time in 0/3 seeds; also retaining test accuracy within 1 percentage point in 0/3 seeds.
RACE: coarse HD reached the 1% validation target with less update GPU time in 2/3 seeds; also retaining test accuracy within 1 percentage point in 2/3 seeds.

## Low-start adaptation

| Run | Initial LR | Final LR | Final / initial | Closer to prior fixed target? |
|---|---:|---:|---:|---|
| gsm8k/seed-1/hd-0.000125 | 0.000125 | 0.0005928456 | 4.743 | True |
| math/seed-1/hd-0.000125 | 0.000125 | 0.0005091434 | 4.073 | True |
| mmlu/seed-1/hd-0.000125 | 0.000125 | 0.0002743933 | 2.195 | True |
| race/seed-1/hd-0.000125 | 0.000125 | 0.0002605993 | 2.085 | True |
| gsm8k/seed-2/hd-0.000125 | 0.000125 | 0.0006005876 | 4.805 | True |
| math/seed-2/hd-0.000125 | 0.000125 | 0.0004991641 | 3.993 | True |
| mmlu/seed-2/hd-0.000125 | 0.000125 | 0.0002744066 | 2.195 | True |
| race/seed-2/hd-0.000125 | 0.000125 | 0.0002542067 | 2.034 | True |
| gsm8k/seed-3/hd-0.000125 | 0.000125 | 0.0006006761 | 4.805 | True |
| math/seed-3/hd-0.000125 | 0.000125 | 0.0004887573 | 3.910 | True |
| mmlu/seed-3/hd-0.000125 | 0.000125 | 0.0002833871 | 2.267 | True |
| race/seed-3/hd-0.000125 | 0.000125 | 0.0002597503 | 2.078 | True |
| gsm8k/seed-1/hd-6.25e-05 | 6.25e-05 | 0.000544535 | 8.713 | True |
| math/seed-1/hd-6.25e-05 | 6.25e-05 | 0.0004622699 | 7.396 | True |
| mmlu/seed-1/hd-6.25e-05 | 6.25e-05 | 0.0002117332 | 3.388 | True |
| race/seed-1/hd-6.25e-05 | 6.25e-05 | 0.0002246636 | 3.595 | True |
| gsm8k/seed-2/hd-6.25e-05 | 6.25e-05 | 0.0005505368 | 8.809 | True |
| math/seed-2/hd-6.25e-05 | 6.25e-05 | 0.0004535663 | 7.257 | True |
| mmlu/seed-2/hd-6.25e-05 | 6.25e-05 | 0.0002372883 | 3.797 | True |
| race/seed-2/hd-6.25e-05 | 6.25e-05 | 0.0002168226 | 3.469 | True |
| gsm8k/seed-3/hd-6.25e-05 | 6.25e-05 | 0.0005467252 | 8.748 | True |
| math/seed-3/hd-6.25e-05 | 6.25e-05 | 0.0004382515 | 7.012 | True |
| mmlu/seed-3/hd-6.25e-05 | 6.25e-05 | 0.0002293647 | 3.670 | True |
| race/seed-3/hd-6.25e-05 | 6.25e-05 | 0.0002152787 | 3.444 | True |

Grid-edge selections do not establish global optimality. See design.json and plan.json for the full protocol.
