# Reviewer follow-up results

Only completed trials contribute to statistics. Mean ± sample standard deviation uses training seeds as the unit; n is shown explicitly.

| Condition | n | Best development CE | Step 20 CE | Final CE |
| --- | ---: | ---: | ---: | ---: |
| add-0.0001 | 3 | 1.358029 ± 0.438071 | 4.454735 ± 2.951176 | 2.465968 ± 1.382251 |
| add-0.001 | 3 | 6.945096 ± 5.069570 | 33.367078 ± 46.249923 | 30.397674 ± 45.203239 |
| add-1e-05 | 3 | 0.681924 ± 0.004419 | 0.683477 ± 0.004421 | 0.722427 ± 0.006511 |
| add-1e-06 | 3 | 0.676717 ± 0.003358 | 0.678367 ± 0.003110 | 0.750004 ± 0.003796 |
| cosine-0.001 | 3 | 0.620596 ± 0.004949 | 0.642991 ± 0.004535 | 0.627458 ± 0.005407 |
| cosine-0.002 | 3 | 0.657045 ± 0.004808 | 0.671391 ± 0.003394 | 0.659846 ± 0.007406 |
| cosine-warmup12 | 3 | 0.672063 ± 0.004624 | 0.685808 ± 0.004071 | 0.674496 ± 0.006650 |
| endpoint-best_dev | 3 | 0.668481 ± 0.007624 | 0.669880 ± 0.008332 | 0.742931 ± 0.013746 |
| endpoint-best_final | 3 | 0.662119 ± 0.003719 | 0.663966 ± 0.004479 | 0.732792 ± 0.007560 |
| endpoint-beta75 | 3 | 0.663549 ± 0.003678 | 0.664971 ± 0.004442 | 0.732439 ± 0.007343 |
| fixed-0.00025 | 3 | 0.612683 ± 0.002889 | 0.720372 ± 0.001219 | 0.643899 ± 0.006157 |
| fixed-0.0005 | 3 | 0.613925 ± 0.003607 | 0.658400 ± 0.001339 | 0.654397 ± 0.007986 |
| fixed-0.001 | 3 | 0.632673 ± 0.004281 | 0.643575 ± 0.004918 | 0.681062 ± 0.008207 |
| fixed-0.0015 | 3 | 0.652219 ± 0.003954 | 0.654329 ± 0.004100 | 0.712558 ± 0.005335 |
| fixed-0.001791 | 3 | 0.664417 ± 0.003167 | 0.665457 ± 0.003911 | 0.729109 ± 0.008713 |
| fixed-0.00186 | 3 | 0.667285 ± 0.003282 | 0.668643 ± 0.003989 | 0.739977 ± 0.002117 |
| fixed-0.002 | 3 | 0.672568 ± 0.002503 | 0.674678 ± 0.002943 | 0.750950 ± 0.003355 |
| linear-0.001 | 3 | 0.618497 ± 0.004366 | 0.641850 ± 0.004175 | 0.633546 ± 0.004420 |
| linear-0.002 | 3 | 0.654735 ± 0.004701 | 0.664912 ± 0.003294 | 0.659767 ± 0.005012 |
| math/cosine-0.002 | 3 | 0.943247 ± 0.004562 | 0.952061 ± 0.005809 | 1.067599 ± 0.004209 |
| math/fixed-selected | 3 | 0.867952 ± 0.003451 | 0.887136 ± 0.002338 | 1.054125 ± 0.006196 |
| math/hd-selected | 3 | 0.935741 ± 0.001725 | 0.942173 ± 0.005309 | 1.133639 ± 0.011005 |
| math/matched-endpoint | 3 | 0.912667 ± 0.004079 | 0.916995 ± 0.004310 | 1.114666 ± 0.014947 |
| mmlu/cosine-0.002 | 3 | 0.680905 ± 0.013368 | 0.712035 ± 0.028427 | 0.730937 ± 0.015240 |
| mmlu/fixed-selected | 3 | 0.615490 ± 0.007192 | 0.695860 ± 0.024434 | 0.636173 ± 0.016316 |
| mmlu/hd-selected | 3 | 0.684987 ± 0.006089 | 0.709081 ± 0.022264 | 0.710959 ± 0.010515 |
| mmlu/matched-endpoint | 3 | 0.667233 ± 0.004720 | 0.704590 ± 0.029739 | 0.717525 ± 0.019076 |
| mult-0.02 | 3 | 0.672438 ± 0.002789 | 0.673966 ± 0.003378 | 0.748107 ± 0.005841 |
| mult-0.1 | 3 | 0.672271 ± 0.002945 | 0.673890 ± 0.003312 | 0.748705 ± 0.008405 |
| mult-0.5 | 3 | 0.673635 ± 0.002422 | 0.675453 ± 0.002279 | 0.740039 ± 0.005389 |
| mult-0.75 | 3 | 0.673023 ± 0.003322 | 0.674324 ± 0.003800 | 0.738364 ± 0.008538 |
| mult-0.95 | 3 | 0.673198 ± 0.003401 | 0.674288 ± 0.003630 | 0.734213 ± 0.004657 |
| race/cosine-0.002 | 3 | 0.518852 ± 0.055240 | 0.681242 ± 0.037589 | 0.519818 ± 0.055195 |
| race/fixed-selected | 3 | 0.327314 ± 0.010528 | 0.557661 ± 0.002583 | 0.343844 ± 0.010592 |
| race/hd-selected | 3 | 0.501292 ± 0.040459 | 0.658689 ± 0.042578 | 0.510963 ± 0.052354 |
| race/matched-endpoint | 3 | 0.433723 ± 0.010425 | 0.565861 ± 0.014862 | 0.451903 ± 0.019242 |

## Full-test evaluations

| Evaluation | Task | Correct / total | Accuracy |
| --- | --- | ---: | ---: |
| aime-seed-1-cosine-0.002 | aime24 | 0/30 | 0.00% |
| aime-seed-1-cosine-0.002 | aime25 | 0/30 | 0.00% |
| aime-seed-1-fixed-selected | aime24 | 0/30 | 0.00% |
| aime-seed-1-fixed-selected | aime25 | 0/30 | 0.00% |
| aime-seed-1-hd-selected | aime24 | 0/30 | 0.00% |
| aime-seed-1-hd-selected | aime25 | 0/30 | 0.00% |
| aime-seed-1-matched-endpoint | aime24 | 0/30 | 0.00% |
| aime-seed-1-matched-endpoint | aime25 | 0/30 | 0.00% |
| aime-seed-2-cosine-0.002 | aime24 | 0/30 | 0.00% |
| aime-seed-2-cosine-0.002 | aime25 | 0/30 | 0.00% |
| aime-seed-2-fixed-selected | aime24 | 0/30 | 0.00% |
| aime-seed-2-fixed-selected | aime25 | 0/30 | 0.00% |
| aime-seed-2-hd-selected | aime24 | 0/30 | 0.00% |
| aime-seed-2-hd-selected | aime25 | 0/30 | 0.00% |
| aime-seed-2-matched-endpoint | aime24 | 0/30 | 0.00% |
| aime-seed-2-matched-endpoint | aime25 | 0/30 | 0.00% |
| aime-seed-3-cosine-0.002 | aime24 | 0/30 | 0.00% |
| aime-seed-3-cosine-0.002 | aime25 | 0/30 | 0.00% |
| aime-seed-3-fixed-selected | aime24 | 1/30 | 3.33% |
| aime-seed-3-fixed-selected | aime25 | 0/30 | 0.00% |
| aime-seed-3-hd-selected | aime24 | 0/30 | 0.00% |
| aime-seed-3-hd-selected | aime25 | 0/30 | 0.00% |
| aime-seed-3-matched-endpoint | aime24 | 0/30 | 0.00% |
| aime-seed-3-matched-endpoint | aime25 | 1/30 | 3.33% |
| gsm8k-seed-1-adaptive | gsm8k | 177/1319 | 13.42% |
| gsm8k-seed-1-additive | gsm8k | 164/1319 | 12.43% |
| gsm8k-seed-1-beta75 | gsm8k | 179/1319 | 13.57% |
| gsm8k-seed-1-fixed | gsm8k | 256/1319 | 19.41% |
| gsm8k-seed-1-fixed-literal | gsm8k | 179/1319 | 13.57% |
| gsm8k-seed-1-matched-endpoint | gsm8k | 180/1319 | 13.65% |
| gsm8k-seed-1-schedule | gsm8k | 293/1319 | 22.21% |
| gsm8k-seed-2-adaptive | gsm8k | 169/1319 | 12.81% |
| gsm8k-seed-2-additive | gsm8k | 173/1319 | 13.12% |
| gsm8k-seed-2-beta75 | gsm8k | 180/1319 | 13.65% |
| gsm8k-seed-2-fixed | gsm8k | 294/1319 | 22.29% |
| gsm8k-seed-2-fixed-literal | gsm8k | 188/1319 | 14.25% |
| gsm8k-seed-2-matched-endpoint | gsm8k | 192/1319 | 14.56% |
| gsm8k-seed-2-schedule | gsm8k | 325/1319 | 24.64% |
| gsm8k-seed-3-adaptive | gsm8k | 200/1319 | 15.16% |
| gsm8k-seed-3-additive | gsm8k | 182/1319 | 13.80% |
| gsm8k-seed-3-beta75 | gsm8k | 200/1319 | 15.16% |
| gsm8k-seed-3-fixed | gsm8k | 293/1319 | 22.21% |
| gsm8k-seed-3-fixed-literal | gsm8k | 207/1319 | 15.69% |
| gsm8k-seed-3-matched-endpoint | gsm8k | 187/1319 | 14.18% |
| gsm8k-seed-3-schedule | gsm8k | 321/1319 | 24.34% |
| historical-gsm8k-replication-beta75-endpoint | gsm8k | 212/1319 | 16.07% |
| historical-gsm8k-reviewer-literal | gsm8k | 215/1319 | 16.30% |
| historical-gsm8k-winning-beta-endpoint | gsm8k | 160/1319 | 12.13% |
| historical-math-winning-beta-endpoint | math | 223/5000 | 4.46% |
| historical-mmlu-winning-beta-endpoint | mmlu | 5081/14042 | 36.18% |
| historical-race-winning-beta-endpoint | race | 3007/4934 | 60.94% |
| math-seed-1-cosine-0.002 | math | 193/5000 | 3.86% |
| math-seed-1-fixed-selected | math | 265/5000 | 5.30% |
| math-seed-1-hd-selected | math | 188/5000 | 3.76% |
| math-seed-1-matched-endpoint | math | 191/5000 | 3.82% |
| math-seed-2-cosine-0.002 | math | 188/5000 | 3.76% |
| math-seed-2-fixed-selected | math | 243/5000 | 4.86% |
| math-seed-2-hd-selected | math | 178/5000 | 3.56% |
| math-seed-2-matched-endpoint | math | 214/5000 | 4.28% |
| math-seed-3-cosine-0.002 | math | 198/5000 | 3.96% |
| math-seed-3-fixed-selected | math | 251/5000 | 5.02% |
| math-seed-3-hd-selected | math | 207/5000 | 4.14% |
| math-seed-3-matched-endpoint | math | 209/5000 | 4.18% |
| mmlu-seed-1-cosine-0.002 | mmlu | 4219/14042 | 30.05% |
| mmlu-seed-1-fixed-selected | mmlu | 5958/14042 | 42.43% |
| mmlu-seed-1-hd-selected | mmlu | 4340/14042 | 30.91% |
| mmlu-seed-1-matched-endpoint | mmlu | 5407/14042 | 38.51% |
| mmlu-seed-2-cosine-0.002 | mmlu | 4562/14042 | 32.49% |
| mmlu-seed-2-fixed-selected | mmlu | 5818/14042 | 41.43% |
| mmlu-seed-2-hd-selected | mmlu | 4619/14042 | 32.89% |
| mmlu-seed-2-matched-endpoint | mmlu | 5063/14042 | 36.06% |
| mmlu-seed-3-cosine-0.002 | mmlu | 3751/14042 | 26.71% |
| mmlu-seed-3-fixed-selected | mmlu | 5897/14042 | 42.00% |
| mmlu-seed-3-hd-selected | mmlu | 3833/14042 | 27.30% |
| mmlu-seed-3-matched-endpoint | mmlu | 5215/14042 | 37.14% |
| race-seed-1-cosine-0.002 | race | 2923/4934 | 59.24% |
| race-seed-1-fixed-selected | race | 3492/4934 | 70.77% |
| race-seed-1-hd-selected | race | 2870/4934 | 58.17% |
| race-seed-1-matched-endpoint | race | 3047/4934 | 61.76% |
| race-seed-2-cosine-0.002 | race | 2838/4934 | 57.52% |
| race-seed-2-fixed-selected | race | 3520/4934 | 71.34% |
| race-seed-2-hd-selected | race | 2702/4934 | 54.76% |
| race-seed-2-matched-endpoint | race | 2979/4934 | 60.38% |
| race-seed-3-cosine-0.002 | race | 2276/4934 | 46.13% |
| race-seed-3-fixed-selected | race | 3410/4934 | 69.11% |
| race-seed-3-hd-selected | race | 2469/4934 | 50.04% |
| race-seed-3-matched-endpoint | race | 3039/4934 | 61.59% |

## Training curves

![adaptive](figures/adaptive.png)

![additive](figures/additive.png)

![fixed](figures/fixed.png)

![schedules](figures/schedules.png)

Machine-readable evidence: paired-seed-results.json, search-costs.json, overhead-results.json, attempt-costs.json, and benchmark-results.json.
The declared plan is design.json. Endpoint controls have separate provenance records. The prior seed-0 study informed candidate choices.
