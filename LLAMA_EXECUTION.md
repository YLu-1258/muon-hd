# Llama execution record — 2026-12-06

## Completion

The entire scheduled reproduction completed at **2026-12-07 06:30:27 UTC (December 6, 10:30:27 p.m. Pacific)**. All **126 Llama training trials and six MNIST trials** completed, including the full250 campaign's 60 grid trials, 20 beta trials, and five controls. All 15 full-test evaluation jobs completed, covering the original/fixed/adaptive variants and both AIME years. Earlier memory failures were recovered; no failed or unfinished production trials remain. Final results and detailed summaries are in `runs/llama-reproduction-20261206-experiments/RESULTS.md`, `summary.json`, and `full250/summary.json`. Earlier progress entries below are historical.

The user authorized reproducing the Gemma experiments with Llama, completing all handoff experiments, and using all ten RTX A5000 GPUs on this node. They requested unattended execution and documentation/logging of all work.

## Model and source

- Starting branch: `gemma-lr-sweep-benchmarks`, commit `a3f2053`, two commits ahead of master.
- All language-model conditions start independently from the local `Llama-3.2-checkpoints/Llama-3.2-1B` base model. The 3B Instruct checkpoint is not used.
- Model hashes, environment lock, source snapshot, commands, and event logs live in the execution output directory.
- Archived Llama and MNIST results are preserved without modification.

## Experiment inventory

| Output | Protocol | Training trials |
| --- | --- | ---: |
| `pilot24` | Gemma 270M pilot protocol transferred to **Llama 1B**: 24 updates, batch 8, dev 64, context 512, train pool 1,536; fixed rates 0.0003/0.001/0.003/0.01/0.03; multiplicative beta 0.5 at 0.001/0.01 | 7 |
| `short40` | Gemma 1B short protocol: 40 updates, batch 8, dev 64, context 512, train pool 1,536; fixed rates 0.00003/0.0001/0.0003/0.001/0.003; multiplicative beta 0.5 at 0.0003/0.001 | 7 |
| `paired20` | Independent MATH/MMLU/RACE fine-tuning, 20 updates, batch 8, dev 48, train pool 1,024, context 1,024; fixed and multiplicative beta 0.5 at literal rate 0.0003 | 6 |
| `sampled256` | Original model and best fixed/adaptive short40 checkpoints; 256 test examples each on GSM8K/MATH/MMLU/RACE, all 30 per AIME year; 256 generated tokens | — |
| `aime1024` | Same three model variants on both AIME years with 1,024 generated tokens | — |
| `diagnostics` | Teacher-forced reference/final-answer loss on 64 matched GSM8K test questions; calculator-markup counts; gained/lost answers; distinct training draws | — |
| `mnist` | Fresh six-optimizer reference, 100 epochs, original MLP (not a Llama experiment) | 6 |
| `paper120` | Literal GSM8K paper grid: 15 trials, 5 extra betas at the fixed 0.002 anchor, fixed 0.00186 control; 120 updates, batch 128, dev 256, context 1,024, dev every 10 updates | 21 |
| `full250` | Four independent tasks; 15 grid trials + 5 extra betas per task; beta anchor selected from each fixed grid; learned-endpoint controls and literal GSM8K 0.00186 control | up to 85 |
| `full250/evaluation` | Original model and selected fixed/adaptive checkpoints on full official tests; 512 generation tokens for GSM8K/MATH; AIME uses selected **MATH** checkpoints with 1,024 tokens | — |

Total: up to 126 language-model training trials plus six MNIST trials. The pilot model-size difference is intentional and must not be described as a 270M result. The short paired protocols are reconstructed from RESULTS.md; their raw Gemma configurations are unavailable, so context 1,024 is explicitly chosen. Llama short-sweep checkpoint selection uses Llama development loss rather than copying Gemma's winning rate.

All Llama runs use training microbatch 1, development-evaluation microbatch 4, FP32 training parameters, BF16 autocast, gradient checkpointing, fixed auxiliary AdamW 2e-5, seed 0, split seed 42, sampler seed 1, and BF16 saved checkpoints. This preserves effective batches while fitting 24 GB cards. Training gradients are released before validation. Short Gemma runs previously disabled gradient checkpointing; enabling it changes resource use, not the intended objective. Full250 validates every two updates and preserves step-120 comparisons at the original 10-update cadence.

## Compatibility and memory changes

- Campaign accepts local model paths and revisions instead of restricting to Gemma.
- Evaluation falls back to plain Question/Answer prompts when the tokenizer has no chat template. GSM8K matches the archived base-Llama prompt. Task instructions and answer choices remain present for other tasks.
- Non-GSM8K training drops examples exceeding context rather than supervising incomplete solutions. GSM8K retains the archived truncation behavior. Every actual split is recorded.
- Project the vocabulary head only at supervised positions for Llama, as already done for Gemma. A numerical test verifies loss and gradients against Transformers' standard masked causal loss.
- Release the temporary list of previous Muon directions after hypergradient computation. Previously, it retained all old directions while allocating replacements and caused an avoidable memory peak. The update rule is unchanged.
- Cache prepared datasets by model/tokenizer, dataset revision, split/context settings, and data-code hash, with a file lock to prevent concurrent partial cache writes.

## Preflight evidence

See `runs/llama-reproduction-20261206/` for logs and artifacts.

- Installed a dedicated `.venv`: Python 3.11, PyTorch 2.7.1+cu126, Transformers 4.57.6, Datasets 4.8.5, Math-Verify 0.9.0. The complete package lock is saved.
- Downloaded pinned datasets and checked all full-test counts: GSM8K 1,319; MATH 5,000; MMLU 14,042; RACE 4,934; AIME 30 each. MNIST 60,000/10,000.
- Real Llama training completed two updates and saved a loadable checkpoint.
- Loaded that checkpoint and exercised evaluation on every task (small sample/token budget; preflight scores are not scientific results).
- Synthetic CPU campaign exercised grids, beta/control phases, selection, plots, and evaluation-plan creation.
- Three protocol tests passed, including loss/gradient equivalence and local-Llama prompting.
- Initial maximum-context memory stress failed on GPU 1, which already had a 1.78 GiB process. After the Muon reference-lifetime fix and expandable allocation segments, three adaptive updates passed at 1,024 tokens: peak allocated 19.55 GiB, peak reserved 21.00 GiB. Existing processes were not stopped.
- Maximum-context development validation at microbatch 4 also passed alongside that existing process (20.90 GiB peak allocation across the combined stress test).
- The teacher-forcing diagnostic completed its full 64-question preflight sample, covering 6,747 reference tokens and 199 final-answer-field tokens.

## Running and restarting

Launched at 2026-12-06 10:01:24 UTC. Initial launcher PID: `4009703`; progress monitor PID: `4009704`. The first seven pilot trials were observed training on GPUs 0–6. The allocation includes all ten cards; phases with fewer jobs naturally leave cards idle. The local model weight SHA-256 is `68a2e4be76fa709455a60272fba8e512c02d81c46e6c671cc9449e374fd6809a`.

At 10:03:49 UTC all seven pilot24 trials had completed successfully, their selections/efficiency reports/plots were written, and the launcher automatically advanced to short40. No Python source changed between launch and this verification. The remaining stages are queued in the launcher, not yet completed.

### Follow-up at 21:30 UTC

All stages through the 120-update paper reproduction completed. The full250 grid had 52 completed trials, six running RACE trials, and two MATH failures caused by CUDA out-of-memory on GPU 1 alongside the existing 1.78 GiB process. A similar paired20 failure had already recovered automatically.

At 21:31:19 UTC, `scripts/retry_math_oom.py` (PID 1714606) archived the two failed MATH attempts and restarted their identical commands on idle GPUs 8 and 9. Only the parent scheduler (PID 4009703) was suspended with SIGSTOP to prevent duplicate retries; its six existing GPU workers continue normally. The recovery supervisor resumes the parent in a `finally` block when both recovery workers finish. No training settings or training code changed. See `math-oom-recovery.json` and `math-oom-recovery.log` for commands, state, and eventual resume timestamp.

The user highlighted search efficiency as the main argument. `interim-efficiency-audit.json` records the current accounting: at the short40 5% loss tolerance, the two-start adaptive portfolio costs 40 aggregate updates / 70.70 update-seconds versus 125 / 220.77 for the five-rate fixed grid. With the same 0.0003 start supplied, adaptive reaches that target at 20 updates / 35.45 seconds versus fixed at 25 / 43.45. Neither adaptive start reaches the stricter 1% target. These are conditional comparisons: the pilot/start-selection and beta-tuning costs must also be reported. Since full250 selects its beta anchor from the fixed grid, it cannot on its own establish that adaptive search eliminates that grid.

The production output is `runs/llama-reproduction-20261206-experiments`, a symlink to `/data/local/smahapatra/muon-hd/llama-reproduction-20261206-experiments`. Local disk has sufficient capacity and avoids slow network-home checkpoint writes.

Launch/restart the same settings with:

```bash
bash scripts/run_llama_reproduction.sh
```

The launcher holds an exclusive lock, records stage status and events, skips completed stages, and retries failed stages up to three times. Training stages retain verified complete trials and archive interrupted attempts before restarting them from the starting weights. Numerical divergence is recorded separately and excluded from model selection. If retries fail, the stage is marked failed and independent subsequent stages still run. The overall status cannot be complete if any stage failed.

Monitor:

```bash
tail -f runs/llama-reproduction-20261206-experiments/launcher.log
cat runs/llama-reproduction-20261206-experiments/status.json
.venv/bin/python -m report runs/llama-reproduction-20261206-experiments/full250/gsm8k/grid --watch
```

Per-job configs, splits, metrics, checkpoints and logs are retained. `training-inventory.json`, `summary.json`, and `RESULTS.md` are refreshed at stage boundaries. Full-campaign selection, benchmark counts, and predictions are under `full250/`. `PROGRESS.md` is maintained by a separate read-only monitoring process. A background process continues independently of this chat, but node reboots or external process termination require restarting the command above.

## Reviewer follow-up and cosine extension, December 7 UTC

The initial campaign completed at 06:30:27 UTC (December 6, 10:30 p.m. Pacific). The reviewer campaign launched at 09:41 UTC with parent PID 3733008, using all ten GPUs. Its first ten trials are active; commands and snapshots are under `runs/llama-review-followup-20261207`. `REVIEWER_FOLLOWUP_PLAN.md` declares the additional matched seeds, fine rates, additive betas, schedule controls, evaluations and budget accounting.

The subsequent user request adds a separate cosine peak-discovery extension. It waits for the reviewer campaign to finish before launching 18 additional training jobs and 12 full-test jobs. It reuses six identical baseline trials and explicitly accounts for the adaptive discovery prefixes. The extension uses the existing training implementation without modifying the running campaign. A CPU end-to-end smoke run checks baseline reuse, learned-rate provenance, refit commands, selection, budget accounting and charts; synthetic outcomes do not enter the paper. Initial smoke testing exposed an external-reference path assumption, fixed in the extension's result reader before production launch. See the extension's own `status.json`, `launcher.log`, source snapshot, and `results.json` under `runs/llama-review-cosine-transfer-20261207`.

### Deadline priority amendment

At approximately 3:10 a.m. Pacific, the user specified Monday December 7 at 6 p.m. Pacific as the delivery deadline. The earlier stage ordering above is superseded by `REVIEWER_FOLLOWUP_PLAN.md`'s deadline amendment. The new controller brings core GSM8K test evaluation, cosine-transfer runs, and overhead measurements before the longer cross-task stages, preserving every original experiment and its settings.

The scheduler handoff drains already-running workers and reuses their completed results. Detailed transition state lives in `deadline-transition.json`; the replacement controller logs to `deadline-launcher.log`. Launch/resume the new order with `bash scripts/run_deadline_priority.sh`. Do not run both controllers concurrently; the shared orchestrator lock prevents duplicate scheduling. The waiting standalone cosine controller is superseded by the priority controller's cosine stage.

An independent CPU publisher refreshes `MONDAY_RESULTS.md` and `.pdf`, with 5:45/6 p.m. Pacific snapshots under `reports/monday-20261207`. Full-test rows require verified complete coverage, and partial seed counts are labeled. Its process/status/log are kept in that report directory. The new small-LR three-seed baseline results are better than the completed beta-.75 adaptive results; the report records that finding explicitly rather than presuming an adaptive advantage.

### GitHub publication

On December 7 at approximately 5 p.m. Pacific, the user requested pushing all available results and automatically pushing the remaining results on completion. The portable evidence snapshot is `results/llama-20261207`, with raw metrics/predictions/logs, reports, source snapshots and SHA-256 manifests. Model weights, checkpoints, caches and temporary checkpoint writes are excluded. The snapshot includes in-progress trial prefixes with their running status.

`scripts/finalize_llama_results.py --watch` runs as a detached node process and checks hourly. Once both campaigns and every declared stage are complete, it verifies official evaluation coverage, regenerates final Markdown/PDF reports, refreshes the evidence snapshot, commits only result artifacts and the README completion status, pushes to `origin/gemma-lr-sweep-benchmarks`, and verifies the remote SHA. It refuses a changed branch/remote, unrelated tracked or staged edits, or divergent remote history; it never force-pushes. The watcher stops after a verified push. Its PID/log/status live under `reports/final-github-push` and are excluded from Git. The current deadline snapshots remain separate from the eventual final report.
