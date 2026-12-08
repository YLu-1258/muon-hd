# Muon hypergradient experiments

## December 2026 Llama results

The expanded Llama 3.2 1B study covers GSM8K, MATH, MMLU, RACE, and AIME evaluation, with three-seed reviewer follow-ups, tuned fixed rates, additive/multiplicative adaptation, schedule controls, and a learned-cosine-peak experiment.

- [Results index and completion status](results/llama-20261207/README.md)
- [Latest results and charts](results/llama-20261207/MONDAY_RESULTS.md) / [PDF](results/llama-20261207/MONDAY_RESULTS.pdf)
- [Original completed campaign](results/llama-20261207/EXPERIMENT_SUMMARY.md) / [PDF](results/llama-20261207/EXPERIMENT_SUMMARY.pdf)
- [Declared follow-up plan and deadline amendment](REVIEWER_FOLLOWUP_PLAN.md)

The committed evidence includes per-run metrics/configs, predictions, summaries, logs, figures, source snapshots and environment records. Model weights and checkpoints are excluded. Some endpoint controls and cross-task test evaluations are still in progress at this snapshot; see the results index before interpreting completion. The sections below describe the original protocols; the declared follow-up plan documents the expanded protocols and scheduled baselines.

The MNIST suite is in `experiments/mnist/`. The three GSM8K experiments share the training loop in `experiments/llama/`. Both suites log their settings and metrics, and the launcher queues one job on each listed GPU.

| Experiment | Model and task | Comparison |
| --- | --- | --- |
| 1 | Paper MLP on MNIST | Adam vs. Adam-HD as the paper reference, plus AdamW vs. AdamW-HD |
| 2 | Llama 3.2 1B base on GSM8K | Fixed learning rate at five values |
| 3 | Same Llama and data | Additive HD from the same five initial rates |
| 4 | Same Llama and data | Multiplicative HD from the same five initial rates |

## Run on arti

From the repo root, use the environment's interpreter directly. The Llama run uses the pinned Hugging Face model snapshot and needs cache access or prior access to the gated model. MNIST downloads its IDX files on first use.

```bash
cd /data/alexl/muon-hd
PY=/data/alexl/miniconda3/env/muonp/bin/python
"$PY" run.py mnist --gpus 1
"$PY" run.py llama --gpus 1 2 3 4
```

To run just the two multiplicative MNIST variants on a free GPU:

```bash
"$PY" run.py mnist --gpus 4 --mnist-methods adam-hdm adamw-hdm
```

Both use the normalized multiplicative rule with beta 0.02, an initial rate of
0.001, and the same 100-epoch MNIST setup. Adam-HDM uses coupled L2 decay and
AdamW-HDM uses decoupled decay. The launcher creates a fresh results directory by default.
To include the new jobs in an existing MNIST dashboard and comparison plot, use:

```bash
"$PY" run.py mnist --gpus 4 --mnist-methods adam-hdm adamw-hdm \
  --append --output runs/<existing-mnist-directory>
```

The launcher starts only the named new jobs and rejects names already in the suite.
Wait for GPU 4 to become free before using it again.

Run either suite independently. The launcher prints an absolute run path and a monitor command. Open the monitor in another terminal from the repo root.

```bash
"$PY" -m report /absolute/path/to/run --watch
```

Each suite writes `comparison.png` after its jobs finish. Use `"$PY" -m report /absolute/path/to/run --plot` to regenerate it. Each job writes `config.json`, `metrics.jsonl`, and a status file. Training logs are under `logs/`. Llama's optional `--save-best` saves one full model state dict per job by lowest post-update development loss. Enable it via `--train-args --save-best`.

`--modes fixed`, `--modes additive`, and `--modes multiplicative` select individual sweeps. `--rates` takes distinct positive values. Put shared training overrides last, for example `--train-args --steps 120 --eval-every 10 --microbatch 1`. Use `--train-args --granularity matrix` for separate adaptive rates per eligible weight matrix. The default is one shared Muon rate. Every actual rate is recorded, and the plot shows the matrix mean and min–max range when applicable.

`run.py mnist --smoke` and `run.py llama --smoke` exercise the full launcher and plotting paths using synthetic CPU data without model or dataset downloads.

## Multiplicative beta ablation

```bash
"$PY" run.py llama --gpus 5 6 7 --initial-lr 0.002 --betas 0.1 0.2 0.5 \
  --reference-suite runs/llama-20261122-202528-711272
```

The new suite trains only the requested betas. The dashboard and PNG reuse the
completed fixed and beta 0.02 results at the same initial rate. New jobs inherit
the reference training settings, and the plot shows the percentage change in LR.

## Experimental settings

**MNIST.** The official PyTorch MLP is 784 → 1000 → 1000 → 10 with ReLU. We use MNIST normalization (0.1307, 0.3081), 100 epochs, batch size 128, initial LR 0.001, decay 0.0001, Adam betas (0.9, 0.999), and HD beta 1e-7, matching the published MLP Adam commands. The validation series is cross-entropy on the official MNIST test split, following the authors' terminology. We log test error as well. Adam-HD retains the authors' per-parameter sequential rate updates. Its compatibility port changes the legacy PyTorch calls and turns the scalar hypergradient into a Python number. AdamW is the requested extension with decoupled decay. AdamW-HD sums the gradient dot products before applying one shared rate, using the previous AdamW direction including the decay term.

**GSM8K.** All three modes run 120 updates with validation at step 0 and every 10 steps, effective batch 128, microbatch 1, and max length 1024. The objective is next-token cross-entropy on answer tokens including EOS. Prompts and padding are masked. A seeded split holds out 256 examples from GSM8K main's training split as development data. All jobs see the same sampled training examples. The official GSM8K test split is unused, and the plotted score is answer-token loss. Training uses BF16 autocast and gradient checkpointing with FP32 parameters.

The default Muon rates are **0.002, 0.006, 0.02, 0.06, 0.2**, a screening grid around upstream Muon's 0.02 default. They are explicit, changeable settings. Muon uses upstream's five Newton–Schulz iterations, momentum 0.95 with Nesterov, and upstream shape scaling on hidden matrices. Embeddings, the output head, and vector parameters use fixed AdamW at 2e-5 with betas (0.9, 0.95). Both optimizers use zero weight decay in the Llama runs. There is no warmup, scheduler, or clipping.

Let `D_prev` be the previous Muon direction after Newton–Schulz and shape scaling, and `g` the current training gradient. For a weight update `W -= lr * D`, the estimated hypergradient is `-dot(g, D_prev)`. Additive HD uses `lr += beta * dot(g, D_prev)`, with a starting beta of 0.001. Multiplicative HD uses `lr *= 1 + beta * cosine(g, D_prev)`, with beta 0.02. Global cosine uses the concatenated gradient and direction across all eligible matrices. The first step uses the initial rate. Later steps reuse the normal training backward pass. Additive HD can produce negative rates, which are recorded directly.

The upstream source revisions are recorded in `vendor/sources.json`. The Baydin repo is the authors' PyTorch reimplementation of their original LuaTorch experiments. See the [paper](https://arxiv.org/abs/1703.04782), [authors' code](https://github.com/gbaydin/hypergradient-descent), and [upstream Muon](https://github.com/KellerJordan/Muon).

## Gemma learning-rate comparison

The `gemma` suite defaults to `google/gemma-3-1b-it`. Set `--model google/gemma-3-270m-it` after `--train-args` for a faster pilot. The two model revisions and benchmark dataset revisions are pinned in the code. Hugging Face requires accepting Google's Gemma terms for access to the official weights.

See [RESULTS.md](RESULTS.md) for the earlier completed sweeps and benchmark scores. Use [HANDOFF.md](HANDOFF.md) for the full multi-GPU 250-update campaign, full-split evaluation, and restart instructions.

```bash
python run.py gemma --gpus 0 --output runs/gemma-1b-gsm8k \
  --rates 0.00003 0.0001 0.0003 0.001 0.003 \
  --hd-starts 0.0003 0.001 --hd-beta 0.5 \
  --train-args --steps 40 --eval-every 5 --batch-size 8 --microbatch 1 \
    --val-size 64 --train-size 1536 --max-length 512 --no-gradient-checkpointing --save-best
python -m experiments.llama.compare runs/gemma-1b-gsm8k
```

The fixed and multiplicative HD runs use identical initial weights, example sampling, development examples, and fixed AdamW settings. Gemma uses its chat template and supervises the complete assistant response. Examples that exceed the training context are counted in `split.json`. `best.json` records the step of the lowest post-update development loss if `--save-best` is set.

The cost report measures the updates and synchronized training time to get within 1% of the best post-update fixed-rate development loss. It reports each HD starting rate and also charges both runs for an HD portfolio. For either portfolio, the cost to target assumes all candidates get equal budget at each validation point. The report includes the full exhaustive cost and each run's initial, best, and terminal scores. `run_seconds` includes validation, loading, and any checkpoint writes after the training log starts. `update_seconds` includes forward, backward, and optimizer updates.

### Reproduce the paper protocol with Gemma 1B

```bash
python run.py gemma --gpus 0 --output runs/gemma-1b-paper-grid \
  --modes fixed additive multiplicative --train-args \
    --steps 120 --eval-every 10 --prompt-format plain --microbatch 4
python run.py gemma --gpus 0 --output runs/gemma-1b-paper-beta \
  --initial-lr 0.002 --betas 0.1 0.2 0.5 0.75 0.95 \
  --fixed-control-lr 0.00186 --reference-suite runs/gemma-1b-paper-grid
```

The first command crosses the five paper rates with fixed Muon, additive HD at beta `0.001`, and multiplicative HD at beta `0.02`. The second reuses the fixed and beta `0.02` runs at `0.002` and inherits their training settings. The paper used microbatch one and gradient checkpointing. The commands above keep its 128-example effective batch and use microbatch four with checkpointing enabled. Use `--microbatch 1` to match the archived setting. `--prompt-format plain` uses the original GSM8K Question/Answer format.

## Benchmarks

```bash
python -m experiments.llama.evaluate --output runs/gemma-1b-base-eval --limit 256 --batch-size 16
python -m experiments.llama.evaluate --checkpoint runs/gemma-1b-gsm8k/<job> \
  --output runs/gemma-1b-selected-eval --limit 256 --batch-size 16
```

Choose checkpoints using development loss before scoring the test questions. Remove `--limit` for full test splits. `--tasks` accepts `gsm8k`, `math`, `mmlu`, `race`, `aime24`, and `aime25`.

| Task | Data used for fine-tuning and development | Held-out scoring |
| --- | --- | --- |
| GSM8K | Seeded split of GSM8K Main train | Greedy generation and numeric accuracy, with a last-number fallback reported separately |
| MATH | Seeded split of the combined seven training subjects | Greedy generation and Math-Verify equivalence |
| MMLU | Auxiliary train and official validation | Zero-shot accuracy over the four answer-letter logits |
| RACE | Official `all` train and validation | Zero-shot accuracy over the four answer-letter logits |
| AIME | Evaluation only | Exact integer accuracy on all 30 questions per year for 2024 and 2025 |

Pass `--task math`, `--task mmlu`, or `--task race` after `--train-args` for in-domain experiments. Use a context that accommodates the longer passages and solutions. The evaluator writes per-question predictions and a summary recording the test split, dataset revision, example counts, and parsed-answer counts. The zero-shot prompts and decoding limit define these scores.
