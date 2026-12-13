# RACE confirmation and four-task controls

The frozen December 12 UTC batch comprises 38 full training runs and 42 new official evaluations. Eight previously scored cosine checkpoints complete the retrospective three-peak comparison. All comparisons use the same Llama 3.2 1B weights and preprocessing as the [four-task study](../llama-four-task-search-20261209/RESULTS.md).

## Comparisons

- **RACE confirmation.** Five new minibatch seeds (4–8) each have four frozen conditions. The primary paired comparison is multiplicative HD (β = 0.75) versus constant LR, both starting at 0.000125. The two reference conditions use constant 0.00025 and cosine decay from 0.0005. This tests individual settings selected from earlier work. It cannot independently validate the cost or success rate of redoing the full search.
- **Learned-rate restarts.** On each task and each original seed (1–3), start again from the base model using the terminal rate of the matching HD trial from 0.000125, β = 0.75. Keep the rate constant for the whole refit. Compare with the original online HD run and count the original discovery run in the two-run cost.
- **MMLU sensitivity.** At 0.000125, compare β = 0.1 and 0.5 with the existing β = 0.75 and constant controls on seeds 1–3. Report each setting individually.
- **Equal-budget cosine.** Restrict the existing peak sweep to 0.000125, 0.0005 and 0.002 retrospectively. Select the lowest post-update validation loss separately for each task and seed. Evaluate all missing winners on the official tests. Include the GPU update time of all three candidates.

## Protocol

Each new run uses 250 updates except GSM8K (120), effective batch 128, context 1,024, and validation every two updates. Keep the split fixed at seed 42. Check paired batch fingerprints and full test coverage. Each checkpoint is selected using validation cross-entropy. Report mean and sample SD with per-seed results. All sample variation is over training seeds on one data split.

The CPU-only plan check uses the archived configuration, checkpoint, evaluation and metric records. A detached controller immediately queues each successful run's test evaluation, retries failed jobs once, and preserves attempt logs. The final report and evidence are scheduled for publication here. Model weights remain local.

Run from the repository root on the experiment node with the existing prior run directories mounted.

```sh
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m scripts.launch_submission_batch --plan
.venv/bin/python -m scripts.launch_submission_batch --run
```

The run command also resumes interrupted work. The controller uses an exclusive lock. Live status is recorded in `runs/llama-submission-20261212/status.json`, with 80 jobs in the recorded run. The number of evaluations on a new machine depends on the available matching checkpoints. See the [current reproduction instructions](../../README.md).
