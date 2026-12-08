# Llama experiments: brief summary and results

Completed December 6, 2026, at 10:30 p.m. Pacific.

We completed **126 Llama 3.2 1B training runs and six MNIST reference runs**. Experiments included learning-rate and multiplicative-beta sweeps, fixed controls using learned rates, short pilots, a 120-update paper reproduction, and a 250-update campaign on GSM8K, MATH, MMLU, and RACE. All 15 full-test evaluation jobs completed, including AIME 2024/2025.

## Full-test results

Each task uses its own fine-tuned checkpoints, selected by development loss. The selected fixed checkpoints use the final rate of that task's beta-0.5 trajectory. Accuracy is measured with the same prompts and scoring across model variants.

| Task | Original Llama | Selected fixed Muon | Selected adaptive Muon |
| --- | ---: | ---: | ---: |
| GSM8K, formatted numeric | 5/1,319 (0.38%) | **197/1,319 (14.94%)** | 195/1,319 (14.78%) |
| MATH | 173/5,000 (3.46%) | **222/5,000 (4.44%)** | 194/5,000 (3.88%) |
| MMLU | 3,767/14,042 (26.83%) | **4,708/14,042 (33.53%)** | 4,472/14,042 (31.85%) |
| RACE | 1,355/4,934 (27.46%) | 2,672/4,934 (54.15%) | **2,720/4,934 (55.13%)** |
| AIME 2024 | 0/30 | 0/30 | 0/30 |
| AIME 2025 | 0/30 | 0/30 | 0/30 |

GSM8K flexible numeric scoring: original 49/1,319 (3.71%); fixed 199/1,319 (15.09%); adaptive 197/1,319 (14.94%). AIME uses the selected **MATH** checkpoints. GSM8K/MATH allow 512 generated tokens; AIME allows 1,024. These are base-Llama results under this evaluation protocol.

| Task | Best fixed development loss | Best adaptive development loss | Selected adaptive beta |
| --- | ---: | ---: | ---: |
| GSM8K | **0.65804** | 0.67171 | 0.1 |
| MATH | **0.93166** | 0.94370 | 0.95 |
| MMLU | **0.67568** | 0.68142 | 0.75 |
| RACE | 0.47959 | **0.46839** | 0.95 |

## What the results support

- Learned rates are useful: fixed training at the learned endpoint led on three tasks; ongoing adaptation led on RACE. Controls matching the winning adaptive beta are still needed.
- In the short GSM8K sweep, the two-start adaptive search reached a loss within 5% of the best fixed result with 40 aggregate updates / 70.7 training GPU-seconds, versus 125 / 220.8 for the five-rate fixed search. Neither adaptive run reached the stricter 1% target. These figures exclude pilot and beta-selection costs and do not establish an end-to-end tuning advantage.
- Additive Muon was unstable at the one tested beta (0.001). This does not rule out smaller additive betas.
- MNIST final test error improved from 1.56% with Adam to 1.38% with Adam-HD, and from 1.77% with AdamW to 1.32% with AdamW-HD.
- All completed Llama configurations used seed 0. Small differences are provisional until matched multi-seed comparisons finish.

## Reviewer follow-ups

**Running; final follow-up results pending:** three fresh matched seeds, finer fixed rates, smaller additive betas, cosine/linear schedule baselines, matched endpoint controls, equal-budget search accounting, and measured time/memory overhead. See [the declared plan](../../REVIEWER_FOLLOWUP_PLAN.md) and [live progress](campaigns/llama-review-followup-20261207/PROGRESS.md).

A separate cosine extension compares five peak rates with a peak learned from 20 adaptive updates, then restarts training from the original weights. It includes constant-rate and 120-update discovery controls, three matched seeds, and explicit discovery costs. For the user's Monday 6 p.m. Pacific deadline, this extension and full GSM8K evaluations are prioritized before the longer cross-task work. These are pending experiments, not evidence of an optimal LR or a search-efficiency advantage. Fresh completed results are published in [the deadline report](MONDAY_RESULTS.md) and its [PDF](MONDAY_RESULTS.pdf), with incomplete comparisons labeled.

## Why development loss rises, and why MATH is weak

The curves are consistent with overfitting. For fixed-rate MATH training at 0.002, training loss falls from 0.931 at update 12 to 0.145 at update 250, while development loss rises from 0.951 to 1.164. Evaluation already uses the best development checkpoint, so late overfitting alone does not explain the low test accuracy.

MATH answer extraction succeeds on over 95% of completions, but inspected solutions contain basic arithmetic/algebra errors. About 79% of original-model, 40% of fixed-model, and 50% of adaptive-model completions are near the 512-token limit (at least 500 tokens when re-tokenized). A paired 512-versus-1,024-token diagnostic on 256 questions is included in the follow-up plan. Longer output is not assumed to fix incorrect reasoning.

Detailed evidence: [full run results](campaigns/llama-reproduction-20261206-experiments/RESULTS.md), [campaign summary](campaigns/llama-reproduction-20261206-experiments/full250/summary.json), and [execution record](../../LLAMA_EXECUTION.md).

## Training charts

The curves below show completed single-seed experiments; they do not imply run-to-run uncertainty estimates. Training loss is logged every update and development loss every two updates. Stars identify the checkpoints selected for evaluation.

![Training loss, development loss, and learning rates across four tasks](../../figures/llama_completed/training_curves.png)

![Development-loss detail after the initial drop, updates 10–250](../../figures/llama_completed/development_zoom.png)

![Initial learning-rate sweep and learned fixed controls](../../figures/llama_completed/lr_sweep.png)

![Development loss and learning-rate trajectories across multiplicative betas](../../figures/llama_completed/beta_curves.png)

![Full-test accuracy of the original and selected models](../../figures/llama_completed/benchmark_accuracy.png)

Regenerate with `.venv/bin/python scripts/plot_completed_experiments.py`. Follow-up mean/standard-deviation curves will be generated separately once the new matched-seed runs finish.
