# Four-task search campaign — queued December 9, 2026

Persistent launcher: `scripts/launch_four_task_search.py`. All ten allocated RTX A5000s are used for full training and official evaluations. The configuration check ran in CPU-only `--plan` mode, without importing torch or loading a model.

- Tasks: GSM8K, MATH, MMLU, RACE; seeds 1, 2, 3.
- Full horizons: GSM8K 120 updates; other tasks 250 updates; batch 128, context 1024, validation every 2 updates.
- Fine fixed rates: 0.0000625, 0.000125, 0.00025, 0.0005, 0.001, 0.002, 0.004.
- Coarse fixed and coarse multiplicative HD: 0.000125, 0.0005, 0.002. HD beta is fixed at 0.75 using prior evidence; no hidden beta sweep.
- Additional low-start HD diagnostic: 0.0000625. Both low starts are evaluated on the full official test sets.
- Cosine peaks: the seven fine fixed rates plus 0.0015 and 0.001791. Decay to zero, no warmup.
- 240 configurations total; 189 new full training runs, 51 completed matching runs reused.
- A run's checkpoint and the search winner are chosen only by post-update validation loss. Official test scoring uses all questions, with 512 generated tokens for GSM8K/MATH and answer-choice scoring for MMLU/RACE. Identical selected checkpoints are evaluated once and referenced by multiple comparisons.

Primary comparison: coarse HD versus fine fixed. Report whether validation loss is within 1% (primary) and 5% (secondary), whether GPU time is lower, and descriptive test-accuracy differences, including a 1-percentage-point margin. Compare coarse HD against coarse fixed with identical starts to distinguish the value of adaptation from the candidate grid itself. Three seeds do not establish statistical equivalence.

Costs charge every candidate, including reused runs. Report summed measured update GPU seconds, logged run seconds including validation/checkpoint work, official evaluation time, and new process allocation time including failed attempts separately. Low-start diagnostics are additional study costs, not silently charged to the three-candidate deployment portfolio. Initial rates and beta were informed by the earlier study; no zero-prior tuning claim.

Track final/initial LR, distance to prior successful fixed rates, and whether the trajectory enters a 10% neighborhood of those rates. GSM8K's prior target interval is 0.00025–0.0005; the other tasks' prior target is 0.0005. A boundary winner is not globally optimal.

The launcher retries failed jobs once, preserves failed attempt outputs, checks complete metrics and matched sample fingerprints, and writes full results and per-seed efficiency verdicts. Current runs save locally by default. See the [reproduction instructions](../../README.md). Weights remain on the node.

Monitor: `runs/llama-four-task-search-20261209/status.json` and `launcher.log`.
Resume: `.venv/bin/python -m scripts.launch_four_task_search --run --output runs/llama-four-task-search-20261209 --gpus 0 1 2 3 4 5 6 7 8 9`

Initial estimate from historical runs: approximately 253 GPU-hours of new training (25–30 hours on ten GPUs), plus official evaluations. This is not a completion guarantee.
