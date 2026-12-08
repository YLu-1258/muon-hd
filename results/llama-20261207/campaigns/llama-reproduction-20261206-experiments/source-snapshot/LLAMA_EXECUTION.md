# Llama execution record — 2026-12-06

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

## Running and restarting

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
