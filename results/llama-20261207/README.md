# Llama experiment results — December 7, 2026

Snapshot taken **December 7 at 5:04 p.m. Pacific** (December 8, 01:04 UTC). This snapshot contains **2,887 evidence files**, approximately 215 MB before Git compression, plus this index and the snapshot manifest. Remaining runs continue on the experiment node; this commit does not claim they have finished.

## Reports

- [Current three-seed results and training charts](MONDAY_RESULTS.md) / [standalone PDF](MONDAY_RESULTS.pdf)
- [Original completed campaign](EXPERIMENT_SUMMARY.md) / [standalone PDF](EXPERIMENT_SUMMARY.pdf)
- [Declared follow-up plan](../../REVIEWER_FOLLOWUP_PLAN.md)
- [Execution and recovery record](../../LLAMA_EXECUTION.md)
- [Per-file SHA-256 manifest and captured campaign states](SNAPSHOT.json)

## Current findings

The stronger fixed-rate baselines outperform adaptive-only training on development loss. Across three fresh seeds, selected fixed rates achieve mean best development CE of **0.86795 on MATH, 0.61549 on MMLU, and 0.32731 on RACE**, versus **0.93574, 0.68499, and 0.50129** for the selected adaptive configurations. These are training/development results; the follow-up cross-task test evaluations are still pending.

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
| Nine matched cross-task endpoint controls | Running |
| Remaining cross-task/full-test evaluations | Pending |

## Raw evidence

| Campaign | Entry points |
| --- | --- |
| Initial reproduction | [Results](campaigns/llama-reproduction-20261206-experiments/RESULTS.md), [files](campaigns/llama-reproduction-20261206-experiments/) |
| Reviewer follow-up | [Results](campaigns/llama-review-followup-20261207/RESULTS.md), [paired seed results](campaigns/llama-review-followup-20261207/paired-seed-results.json), [search costs](campaigns/llama-review-followup-20261207/search-costs.json), [files](campaigns/llama-review-followup-20261207/) |
| Cosine transfer | [Results](campaigns/llama-review-cosine-transfer-20261207/RESULTS.md), [measured costs and scores](campaigns/llama-review-cosine-transfer-20261207/results.json), [pilot provenance](campaigns/llama-review-cosine-transfer-20261207/pilot-provenance.json), [files](campaigns/llama-review-cosine-transfer-20261207/) |

The evidence includes per-update loss and LR logs, trial configurations, sampled-data fingerprints, split records, best-checkpoint metadata, complete available per-question predictions, summaries, failed-attempt logs, source snapshots and environment locks. Files from active trials are provisional prefixes. The snapshot is taken file by file, not by stopping training; its start/end timestamps and campaign states are recorded in `SNAPSHOT.json`.

Excluded: model weights, checkpoints (including temporary writes), caches, original dataset downloads, process IDs, empty runtime locks, and synthetic smoke campaigns. Preflight artifacts inside a production campaign remain available but are not scientific results. Markdown links are converted to repository-relative paths; raw JSON retains original node paths for provenance. The manifest records both original and exported hashes where applicable.

## Reproduction

The experiment code and tests are committed alongside these results. Launch scripts in `scripts/` record the actual node settings and contain node-specific model/cache paths; adapt those paths to another machine. The raw source snapshots preserve the code used at launch. Training requires separately obtaining the Llama weights and datasets; these are not distributed here.

Refresh this evidence snapshot on the experiment node with:

```bash
.venv/bin/python scripts/snapshot_llama_results.py
```

Update this index's timestamp and completion statements when publishing a later snapshot. Run the protocol checks with:

```bash
.venv/bin/python -m unittest tests.test_llama_protocol tests.test_reviewer_followup tests.test_cosine_transfer
```
