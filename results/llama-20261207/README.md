# Llama experiment results — December 7, 2026

Final snapshot taken **2026-12-08T05:08:58.134857+00:00**. All reviewer and cosine-extension stages completed. The manifest lists 3,075 records. The Git archive contains 3,070 of them. The two Monday reports, two final reports and one duplicate Monday source file were excluded by the original ignore rules.

## Reports

- [Three-seed reviewer follow-up](campaigns/llama-review-followup-20261207/RESULTS.md)
- [Cosine schedule results](campaigns/llama-review-cosine-transfer-20261207/RESULTS.md)
- [Original completed campaign](EXPERIMENT_SUMMARY.md) / [standalone PDF](EXPERIMENT_SUMMARY.pdf)
- [Declared follow-up plan](../../REVIEWER_FOLLOWUP_PLAN.md)
- [Execution and recovery record](../../LLAMA_EXECUTION.md)
- [Per-file SHA-256 manifest and captured campaign states](SNAPSHOT.json)

## Current findings

The stronger fixed-rate baselines outperform adaptive-only training on development loss. Across three fresh seeds, selected fixed rates achieve mean best development CE of **0.86795 on MATH, 0.61549 on MMLU, and 0.32731 on RACE**, versus **0.93574, 0.68499, and 0.50129** for the selected adaptive configurations. These are training/development results; see the follow-up report above for test evaluations.

On full GSM8K test evaluation, mean accuracy across three seeds is **21.30% for selected fixed rates**, **13.80% for selected adaptive-only runs**, **23.73% for selected linear decay**, and **23.78% for short adaptive discovery followed by cosine decay**. The development-selected cosine sweep scores **22.01%**. The 0.05-percentage-point difference against linear decay does not establish superiority.

The short learned-peak cosine route costs 140 updates per seed as a simulated policy, compared with 600 for the five-peak cosine sweep. However, it **fails the predeclared 1% and 5% development-loss targets in all three seeds**. These results do not establish a tuning-efficiency advantage or a globally optimal learned LR. Its pilot changes the initial rate by less than 1%; decay may explain most of its accuracy benefit. Full donor runs and all alternative routes cost more than the individual simulated policy.

Multiplicative adaptation adds approximately **0.51% update time** in the short profiling experiment, while peak allocated memory rises from **17.54 to 21.16 GiB**. This is optimizer overhead, not an end-to-end search-cost result.

## Completion status

| Campaign or stage | Status at snapshot |
| --- | --- |
| Original 126 Llama and six MNIST runs, plus 15 full-test jobs | Complete |
| GSM8K reviewer comparisons: 21 conditions × three seeds | Complete |
| GSM8K matched learned-endpoint controls and priority test evaluations | Complete |
| Learned cosine peak: 18 new training runs and 12 full-test jobs | Complete |
| Time/memory profiling, MATH generation-length diagnostic, finer-rate discovery | Complete |
| MATH/MMLU/RACE confirmation: 27 runs × 250 updates | Complete |
| Nine matched cross-task endpoint controls | Complete |
| Remaining cross-task/full-test evaluations | Complete |

## Raw evidence

| Campaign | Entry points |
| --- | --- |
| Initial reproduction | [Results](campaigns/llama-reproduction-20261206-experiments/RESULTS.md), [files](campaigns/llama-reproduction-20261206-experiments/) |
| Reviewer follow-up | [Results](campaigns/llama-review-followup-20261207/RESULTS.md), [paired seed results](campaigns/llama-review-followup-20261207/paired-seed-results.json), [search costs](campaigns/llama-review-followup-20261207/search-costs.json), [files](campaigns/llama-review-followup-20261207/) |
| Cosine transfer | [Results](campaigns/llama-review-cosine-transfer-20261207/RESULTS.md), [measured costs and scores](campaigns/llama-review-cosine-transfer-20261207/results.json), [pilot provenance](campaigns/llama-review-cosine-transfer-20261207/pilot-provenance.json), [files](campaigns/llama-review-cosine-transfer-20261207/) |

The evidence includes per-update loss and LR logs, trial configurations, sampled-data fingerprints, split records, best-checkpoint metadata, complete available per-question predictions, summaries, failed-attempt logs, source snapshots and environment locks. Files from active trials are provisional prefixes. The snapshot is taken file by file, not by stopping training; its start/end timestamps and campaign states are recorded in `SNAPSHOT.json`.

Excluded: model weights, checkpoints (including temporary writes), caches, original dataset downloads, process IDs, empty runtime locks, and synthetic smoke campaigns. Preflight artifacts inside a production campaign remain available but are not scientific results. The portable archive uses repository-relative paths. The manifest records exported hashes and preserves the original capture hashes where available.

## Reproduction

Follow the [repository setup and training instructions](../../README.md). Historical source snapshots describe the software at launch with local paths removed. Use the current top-level scripts for new runs.
