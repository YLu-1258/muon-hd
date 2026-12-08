# Reviewer follow-up: declared experiment plan

Prepared December 7, 2026 (Pacific), before launching the follow-up training. This is an informed follow-up to the completed seed-0 study, not a blind hyperparameter search. Outcomes, including null and negative results, will be reported without changing the candidate sets after seeing new results.

The user authorized launching reviewer-response experiments on the node's ten A5000s and requested a concise Markdown/PDF report with training charts. The prior campaign and its artifacts remain separate. The report for completed experiments is `EXPERIMENT_SUMMARY.md` / `.pdf`.

## Common protocol

- Local Llama 3.2 1B base starting weights; unchanged Muon/auxiliary AdamW implementation and model split.
- Three **fresh training seeds: 1, 2, 3**. Split seed 42 stays fixed. Sampling seed is training seed + 1. Within each seed, conditions see identical sampled batches. Split and batch-stream fingerprints are saved and checked.
- Effective batch 128, training microbatch 1, development microbatch 4, context 1,024; full eligible training pool and 256 development examples.
- FP32 parameters, BF16 autocast, gradient checkpointing, Nesterov momentum .95, five Newton–Schulz iterations, auxiliary AdamW rate 2e-5 and betas (.9,.95); zero weight decay/clipping.
- Checkpoint selection: lowest **post-update** development loss. Report that, step 20, step 120, final loss, best step, and final rate separately. Full-budget training continues for diagnostic curves even after development loss rises.
- Every new 120-/250-update main run validates every two updates. The two literal seed-0 paper controls use the original ten-update cadence. No settings are selected using official test accuracy.
- Save actual per-update rates, hypergradient signals reconstructed from rate changes, synchronized update time, peak allocated/reserved GPU memory, runtime metadata, and BF16 best checkpoints. Release training gradients before validation.
- Each scheduled baseline changes **Muon** rates only; auxiliary AdamW remains fixed. Linear/cosine schedules decay from their stated peak to zero at the last update. A separate cosine condition warms up linearly for 12 updates.

## Training inventory

| Stage | Conditions | Runs |
| --- | --- | ---: |
| `core120` | GSM8K, 120 updates, 21 conditions × 3 seeds | 63 |
| `core-endpoints` | Per seed, rerun fixed at the endpoint of beta .75, best-development beta, and best-final beta; reuse identical donors | 3–9 |
| `fine-discovery` | Five new fixed rates on MATH/MMLU/RACE at seed 0 and 250 updates; four fixed controls matching the previous selected adaptive betas; two literal GSM8K paper controls | 21 |
| `cross250` | MATH/MMLU/RACE: selected fixed rate, selected adaptive beta, cosine from .002; three fresh seeds each | 27 |
| `cross-endpoints` | Fixed control at each cross250 adaptive run's **own** endpoint, with matching seed | 9 |
| `overhead` | Fixed, additive, multiplicative; three repetitions of eight full-batch updates, serial on one GPU in rotated order | 9 |

Total: **132–138 training runs**, including nine short overhead measurements. Preflight/synthetic runs are excluded from scientific results. This can extend beyond one night; it is configured to run unattended and resume completed work.

### GSM8K conditions

- Fixed: .00025, .0005, .001, .0015, **.001791**, **.00186**, .002.
- Multiplicative from .002: beta .02, .1, .5, **.75**, .95.
- Additive from .002: beta **1e-6, 1e-5, 1e-4**, .001.
- Baseline schedules: cosine and linear from .002 and .001; cosine from .002 with 12-update warmup.

The .001791 fixed condition directly addresses the reviewers' requested rate. A separate seed-0 literal control at .001791 and a control at the reproduced beta-.75 endpoint are compared with the completed 120-update archive. Per-seed matched endpoints avoid conflating different adaptive beta trajectories.

### Fine rates and cross-task confirmation

The additional seed-0 rates for MATH, MMLU, and RACE are **.0005, .001, .00125, .0015, .00175**, using the same 250-update protocol as the completed study. Select the fixed rate from these candidates and the previous best fixed result (which already includes the coarse grid and beta-.5 endpoint).

Freeze this selected fixed rate and the prior seed-0 selected adaptive beta **before** running seeds 1–3. This tests transfer across minibatch orders. Also run cosine decay from .002. Each new adaptive trajectory then receives a fixed control using its own final rate. These confirmation runs are not the equal-budget search test below.

## Declared search-cost comparison

For each fresh GSM8K seed, compare:

- Fixed search: **five** rates [.0005, .001, .0015, .001791, .002].
- Adaptive search: **five** betas [.02, .1, .5, .75, .95], all starting at .002.

Each candidate receives 120 updates: **600 total updates per search family**, the same training protocol, and the same validation cadence. Report best development loss at equal aggregate-update budgets, actual aggregate training GPU-seconds, and cumulative run-seconds. Define 1%/5% targets relative to the completed declared fixed-search best. At an intermediate point, charge all five candidates, including unsuccessful ones. The extra .00025 and .00186 controls are explicitly outside this five-candidate comparison.

For learn-then-freeze, charge the complete discovery run before the fixed refit. The predeclared beta-.75 route costs 120 discovery + up to 120 refit updates. Choosing the best beta from five trials costs 600 discovery + up to 120 refit updates. Report failure/retry compute separately; recorded failed-update time is a lower bound. Historical seed-0 information informed both candidate sets; do not describe this as eliminating all prior tuning cost.

## Evaluation and diagnostics

- Evaluate development-selected fixed/adaptive/additive/schedule GSM8K checkpoints, the literal fixed .00186 condition, beta .75, and its matched endpoint on all 1,319 official GSM8K test questions per seed.
- Evaluate cross-task confirmation and matched-endpoint checkpoints on the full official MATH/MMLU/RACE test splits. Evaluate the MATH checkpoints on AIME 2024/2025 as well; no AIME training.
- Full-test evaluation batch 16, greedy generation with 512 new tokens for GSM8K/MATH and 1,024 for AIME; answer-letter scoring for MMLU/RACE. Record per-question predictions and verify complete ordered coverage.
- Separate MATH generation-budget probe: use the **previous** original/fixed/adaptive checkpoints on the same 256 questions, comparing their existing 512-token predictions with new 1,024-token predictions at the same batch size 4. Keep this diagnostic separate from full-test scores.
- Dedicated overhead runs share one GPU and rotate method order. Discard the first three update timings; summarize the remaining per-update times and allocated/reserved memory across three repetitions. Checkpoint/validation time is excluded from update timing.

## Analysis and reproducibility

Report mean ± **sample standard deviation across training seeds**, paired adaptive-minus-fixed losses at steps 20 and 120, and paired comparisons against matched endpoints. Standard-deviation bands are not confidence intervals. The same development split is retained for comparability, so this studies minibatch-order robustness, not split variability. Training/validation/LR charts, negative-rate counts, and hypergradient signal sizes are saved.

Code changes for this campaign add fixed-mode schedules and instrumentation; constant-mode optimization remains unchanged. Unit tests check schedule endpoints/warmup, loss/gradient equivalence, local-model prompts, and the logged hypergradient reconstruction. A synthetic end-to-end campaign and real-model cosine/validation checks precede launch. An evaluation preflight checks batch 16.

Source snapshots, SHA-256 manifests, environment lock, commands, stage events, per-run configs, and failed-attempt archives are stored under `runs/llama-review-followup-20261207` (node-local storage via symlink). The controller retries incomplete stages up to three times, preserving verified completed trials. Numerical divergence is a reported outcome rather than an infrastructure retry.

Run/resume with `bash scripts/run_reviewer_followup.sh`. Inspect `status.json`, `launcher.log`, and `PROGRESS.md`; scientific results appear in `RESULTS.md`, `paired-seed-results.json`, `search-costs.json`, `benchmark-seed-statistics.json`, and `overhead-results.json`.

## Cosine peak discovery extension (declared after launch)

The user requested testing whether adaptive Muon can supply useful rates for cosine decay. This is a separate extension, declared while the main campaign's first training wave is running. It does not change that campaign's candidate sets or consume its GPUs concurrently. Source, logs, commands, provenance and results live under `runs/llama-review-cosine-transfer-20261207`. Start/resume with `bash scripts/run_cosine_transfer.sh`; the controller waits for successful main-campaign completion and holds its lock during the extension.

On GSM8K, use the same 120-update protocol and fresh seeds 1, 2, 3:

| Comparison | Definition | Updates charged per seed |
| --- | --- | ---: |
| Cosine peak sweep | Peaks .0005, .001, .0015, .001791, .002; lowest post-update development CE selects checkpoint and peak | 600 |
| Short discovery then cosine | Beta .75, starting .002, supplies its rate at update 20; restart original model and optimizer, apply cosine decay from that peak for 120 updates | 140 |
| Short discovery then constant | Same discovered rate and restart, held constant for 120 updates | 140 |
| Full discovery then cosine | Use beta-.75 rate at update 120, restart and apply cosine for 120 updates | 240 |

All cosine refits decay to zero without warmup. Auxiliary AdamW stays at 2e-5, matching the existing isolated-Muon comparison. The main campaign separately includes cosine with 12-update warmup; a comprehensive warmup/peak/floor sweep is not claimed here. A practical whole-optimizer schedule and matched warmup variants remain follow-up questions.

Reuse the six exact .001/.002 cosine baselines already in the main plan. Add **18 training runs**: nine missing cosine-grid members, three short-discovery cosine refits, three short-discovery constant refits, and three full-discovery cosine refits. Evaluate the selected grid checkpoint and all three refit routes on the full GSM8K test split for each seed (**12 evaluation jobs**), retaining per-question predictions. Selection uses development CE only. Log paired development differences, mean/sample SD, rate/loss curves, cumulative updates and measured GPU-update seconds. Measure closeness at 1% and 5% relative to the best declared cosine grid loss; do not call the grid winner globally optimal.

The 20-update pilot is an explicitly simulated early-stop policy using the first 20 rows of a donor that was actually trained for 120 updates in the main study. No later donor measurements choose the pilot rate. Charge 20 updates for that hypothetical policy, 120 for the full-discovery policy, and retain the actual full experiment costs separately. Each route is reported on its own; selecting the best route after observing results would require charging all attempted routes. Beta .75, initial .002 and candidate peaks use prior-study information. A late learned rate need not be a good starting peak: failure to transfer is a valid result.

Possible later direction, **not implemented or queued**: learn a positive LR amplitude while a fixed cosine envelope controls decay, with applied rate eta(t) = amplitude(t) × cosine(t). This requires deriving the hypergradient with the envelope's chain-rule factor, keeping amplitude separate from applied LR, testing behavior near a zero envelope, and logging both. Naively assigning a scheduler LR over the adaptive LR would erase adaptation. This direction should be compared with both tuned cosine and adaptive-only controls, including its own tuning costs.

Background: [cosine annealing in SGDR](https://arxiv.org/abs/1608.03983) and [online hypergradient LR adaptation](https://arxiv.org/abs/1703.04782). These establish related approaches, not novelty or success of this proposed Muon combination.

## Deadline amendment: Monday December 7, 6 p.m. Pacific

The user set a firm 6 p.m. deadline after launch. This amendment changes execution order only, superseding the earlier requirement to wait until the entire main campaign finishes before the cosine extension. Candidate sets, seeds, training budgets, validation cadence, checkpoint selection and test scoring stay unchanged. All original work remains scheduled; no favorable results are required for inclusion.

Priority order: finish `core120`, then `core-endpoints`, full GSM8K evaluations, the cosine extension, and the short serial overhead measurements. Follow with the MATH generation-budget diagnostic, fine-rate discovery, cross-task confirmation, matched cross-task endpoints, and remaining full-test evaluations. The original final evaluation stage reuses already verified GSM8K predictions without recomputing them.

`scripts/transition_deadline_priority.py` pauses only the original parent scheduler, lets its existing ten workers finish, and then hands the remaining queue to `scripts/run_deadline_priority.sh`. Completed work is validated and reused. The standalone waiting cosine controller is superseded; the priority controller runs that extension on the same ten GPUs under its own exclusive lock. A failed pre-handoff check resumes the original parent. The transition, process IDs, and new source snapshot are recorded in the main run directory.

The deadline runner passed an end-to-end CPU smoke test covering reused baseline trials, early evaluation commands, the cosine extension, provenance/cost reporting and completion states. Seven protocol/unit tests pass. A waiting-to-running state initialization fix adds missing stage metadata; it does not change optimizer math.

`scripts/publish_monday_results.py` reads verified completed trials and full evaluations, refreshes `MONDAY_RESULTS.md` and `.pdf` once a minute, preserves a snapshot from 5:45 p.m., and freezes the deadline package at 6 p.m. in `reports/monday-20261207`. The PDF is replaced atomically after rendering. Incomplete comparisons are explicitly pending; completed subset statistics show their seed count. This is a report-delivery deadline, not a promise that every expanded experiment will finish by then.

New evidence available when setting this priority: the completed fixed .00025/.0005 conditions average roughly .613/.614 best development CE across seeds 1–3, while beta .75 averages .673. This makes a universal adaptive-superiority claim untenable on current evidence and increases the importance of reporting tuned-baseline comparisons faithfully.
