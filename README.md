# Online learning-rate adaptation for Muon

This repository compares fixed learning rates, multiplicative hypergradient descent (HD), and cosine decay while fine-tuning **Llama 3.2 1B base** on GSM8K, MATH, MMLU, and RACE. The original MNIST, GSM8K and Gemma experiments are documented below.

- [Per-seed paper results](results/paper/search-by-seed.csv) and [full sweep ledger](results/paper/sweep-runs.csv)
- [Four-task design](results/llama-four-task-search-20261209/design.json) and [training results](results/llama-four-task-search-20261209/RESULTS.md)
- [Follow-up experiments](results/llama-submission-20261212/RESULTS.md) and [grading notes](results/paper/README.md)

**Which scores to use.** The campaign reports preserve the original evaluator. The paper ledger applies final-answer grader v2.1 to saved GSM8K and MATH generations. For instance, the three-start MATH HD score changes from 5.39% to 4.86%. MMLU and RACE use the original answer-letter scores. Validation loss and checkpoint selection are unchanged.

## Quick paper check on CPU

With Python 3.11, run the following from a fresh directory. These commands rebuild the tables and plots from recorded metrics and grading counts. They require neither a model download nor training.

```bash
git clone --depth 1 --branch review/paper-reproduction https://github.com/YLu-1258/muon-hd.git
cd muon-hd
python3 -m venv .venv
source .venv/bin/activate
python -m pip install matplotlib==3.10.8
python -m scripts.build_paper_results
python -m scripts.build_sweep_appendix
```

Open `reports/paper-reproduction/matched-summary.json` for the paper's main comparisons, including the starting-rate groups and local search. The expected pooled loss gaps are 8.90% for HD and 11.36% for fixed rates. The full training environment below is needed for the optimizer tests, rescoring and new training.

## Recreate the environment

Use Bash on Linux, Python 3.11 and [uv](https://docs.astral.sh/uv/). Run commands from the repository root. The recorded environment used PyTorch 2.7.1 with CUDA 12.6 and Transformers 4.57.6. The first install selects the CUDA build of PyTorch. The second installs the rest of the [pinned environment](results/llama-20261207/campaigns/llama-review-followup-20261207/environment.lock.txt).

```bash
git clone --branch review/paper-reproduction https://github.com/YLu-1258/muon-hd.git
cd muon-hd
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install --no-deps --index-url https://download.pytorch.org/whl/cu126 torch==2.7.1+cu126
uv pip install -r results/llama-20261207/campaigns/llama-review-followup-20261207/environment.lock.txt
uv pip check
```

For CPU-only checks on another platform, install a compatible PyTorch build and use `uv pip install -r requirements.txt` in the activated environment. This is a less tightly pinned setup. The optional historical PDF exporter also needs `reportlab`.

## Verify results without training

No model download or GPU is needed for the following commands. The tokenizer integration test skips when the local tokenizer is absent.

```bash
python -m unittest discover -s tests
python run.py mnist --smoke --output runs/repro-mnist-smoke
python run.py llama --smoke --rates 0.002 --output runs/repro-llama-smoke
python -m scripts.build_paper_results
python -m scripts.build_sweep_appendix
```

The smoke tests use synthetic CPU data and require fresh output directories. The last two commands read the committed records, regenerate the two CSV ledgers under `results/paper/`, and write twelve PDF figures and LaTeX tables under `reports/paper-reproduction/`. They check the hashes of all 46 response files against the v2.1 ledgers and use the archived grading counts. See [matched starts](results/paper/README.md#matched-starts) for the single-run analysis and the retrospective local search. To repeat the answer grading itself, see [Rescore saved generations](#rescore-saved-generations).

## Reproduce the four-task study

### Model, datasets and hardware

Use an NVIDIA driver compatible with CUDA 12.6 and a GPU with BF16 support. We used one 24 GB RTX A5000 per job and ran up to ten jobs concurrently. One GPU can run jobs sequentially. The example uses GPU 0. To use more, supply the allocated device IDs, e.g. `--gpus 0 1 2 3`. The launcher sets CUDA visibility separately for each worker. Keep enough disk for checkpoints, datasets, and logs. A clean search plus follow-up retains about 690 GB of BF16 checkpoints alone (278 runs at about 2.47 GB each).

Request access to the [base model](https://huggingface.co/meta-llama/Llama-3.2-1B), then download it once. If the model is already available locally, export `MUON_MODEL` pointing to that directory and skip the download. Use the same model and environment for planning, execution, and resume.

```bash
export MUON_MODEL="$PWD/Llama-3.2-checkpoints/Llama-3.2-1B"
hf auth login
hf download meta-llama/Llama-3.2-1B \
  --revision 4e20de362430cd3b72f300e6b0f18e50e7166e08 \
  --exclude 'original/*' --local-dir "$MUON_MODEL"
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(), torch.cuda.is_bf16_supported())'
```

The download uses the revision in [train.py](experiments/llama/train.py). Compare the files with the [recorded SHA-256 hashes](results/llama-20261207/campaigns/llama-review-followup-20261207/model-manifest.json). The dataset loader fetches the [pinned dataset revisions](experiments/llama/data.py) on demand. Set `HF_HOME` before login to relocate the Hugging Face cache, and `MUON_DATA_CACHE` to relocate the encoded examples. Leave offline mode disabled until the data are cached.

### Plan, train and evaluate

```bash
SEARCH=runs/repro-search
FOLLOWUP=runs/repro-followup
python -m scripts.launch_four_task_search --plan --output "$SEARCH"
```

The plan is CPU-only and needs no weights. Inspect `design.json` and `plan.json` in the output directory before allocating GPUs. Each task and seed (1–3) gets seven fixed rates, four HD starts with β = 0.75, and nine cosine peaks. The three-rate comparison uses 1.25e-4, 5e-4, and 2e-3. HD from 6.25e-5 is a separate diagnostic. A fresh checkout schedules 240 full training runs. The original study reused 51 earlier matching checkpoints. Local training outputs in `runs/` may be reused when their configurations and completion checks match.

```bash
python -m scripts.launch_four_task_search --run --output "$SEARCH" --gpus 0
python -m scripts.launch_submission_batch --plan --prior "$SEARCH" --output "$FOLLOWUP"
python -m scripts.launch_submission_batch --run --prior "$SEARCH" --output "$FOLLOWUP" --gpus 0
```

- Each candidate trains for 120 updates on GSM8K or 250 elsewhere with batch 128, context 1,024, and validation every two updates. Each search selects the lowest post-update validation loss per task and seed. The launcher evaluates selected checkpoints on the full official tests and shares duplicate evaluations.
- The follow-up requires the completed search and its local checkpoints. It runs 38 additional fits for the RACE confirmation, learned-rate restarts, and MMLU β controls. It evaluates any missing three-peak cosine winners and fixed MMLU controls. The number of test jobs depends on the selected checkpoints.
- Read `status.json`, `events.jsonl`, `logs/`, and `RESULTS.md` under each output directory. To resume, repeat the corresponding `--run` command from the same checkout. A plan records local paths and the interpreter. Use a new output directory and plan after moving machines. Do not run inside `results/`.
- These commands keep outputs local. The original maintainers' publication step requires explicit `--publish` and a matching project branch and remote.

### Rescore saved generations

Use the same pinned datasets. The following CPU command grades the committed search and follow-up outputs and saves separate reports, including `search.csv` and `per_seed.csv`. To grade a new reproduction, replace the two input paths with `"$SEARCH"` and `"$FOLLOWUP"`. Use a separate output directory for each comparison.

```bash
python -m scripts.rescore_v2 --workers 4 \
  --search results/llama-four-task-search-20261209 \
  --followup results/llama-submission-20261212 \
  --output reports/accuracy-v2-reproduction
```

## Earlier protocols

For the earlier Llama pilot, reviewer, and schedule studies, use the same environment and model. Run these scripts in order with the allocated GPU IDs as positional arguments. The four-task study above can also run independently.

```bash
bash scripts/run_llama_reproduction.sh 0
bash scripts/run_reviewer_followup.sh 0
bash scripts/run_cosine_transfer.sh 0
```

See the [earlier campaign report](results/llama-20261207/EXPERIMENT_SUMMARY.md), [execution record](LLAMA_EXECUTION.md), and [reviewer plan](REVIEWER_FOLLOWUP_PLAN.md). Archived paths are relative to the repository root. Hostnames have been removed. The archives are evidence for analysis and exclude model weights. Use the top-level launchers to create new plans.

### Original MNIST and GSM8K suites

MNIST downloads its IDX files on first use. The original Llama launcher uses the gated Hugging Face model by default. To run the suites independently with a local model, use the following commands.

```bash
python run.py mnist --gpus 0
python run.py llama --gpus 0 --output runs/repro-gsm8k \
  --train-args --model "$MUON_MODEL" --model-revision local
python -m report runs/repro-gsm8k --plot
```

Use `--watch` in place of `--plot` to monitor a running suite. Each job writes its configuration, metrics and status. Use `--mnist-methods adam-hdm adamw-hdm` for just the multiplicative MNIST variants. For Llama, select individual modes with `--modes fixed`, `--modes additive` or `--modes multiplicative`. Put training overrides after `--train-args` at the end of the command.

## Multiplicative beta ablation

```bash
python run.py llama --gpus 0 --initial-lr 0.002 --betas 0.1 0.2 0.5 \
  --reference-suite runs/repro-gsm8k
```

The new suite trains only the requested betas. The dashboard and PNG reuse the
completed fixed and beta 0.02 results at the same initial rate. New jobs inherit
the reference training settings, and the plot shows the percentage change in LR.

## Experimental settings

**MNIST.** The official PyTorch MLP is 784 → 1000 → 1000 → 10 with ReLU. We use MNIST normalization (0.1307, 0.3081), 100 epochs, batch size 128, initial LR 0.001, decay 0.0001, Adam betas (0.9, 0.999), and HD beta 1e-7, matching the published MLP Adam commands. The validation series is cross-entropy on the official MNIST test split, following the authors' terminology. We log test error as well. Adam-HD retains the authors' per-parameter sequential rate updates. Its compatibility port changes the legacy PyTorch calls and turns the scalar hypergradient into a Python number. AdamW is the requested extension with decoupled decay. AdamW-HD sums the gradient dot products before applying one shared rate, using the previous AdamW direction including the decay term.

**GSM8K.** All three modes run 120 updates with validation at step 0 and every 10 steps, effective batch 128, microbatch 1, and max length 1024. The objective is next-token cross-entropy on answer tokens including EOS. Prompts and padding are masked. A seeded split holds out 256 examples from GSM8K main's training split as validation data. All jobs see the same sampled training examples. The official GSM8K test split is unused, and the plotted score is answer-token loss. Training uses BF16 autocast and gradient checkpointing with FP32 parameters.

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

The fixed and multiplicative HD runs use identical initial weights, example sampling, development examples, and fixed AdamW settings. Gemma uses its chat template and supervises the complete assistant response. Examples that exceed the training context are counted in `split.json`. `best.json` records the step of the lowest post-update validation loss if `--save-best` is set.

The cost report measures the updates and synchronized training time to get within 1% of the best post-update fixed-rate validation loss. It reports each HD starting rate and also charges both runs for an HD portfolio. For either portfolio, the cost to target assumes all candidates get equal budget at each validation point. The report includes the full exhaustive cost and each run's initial, best, and terminal scores. `run_seconds` includes validation, loading, and any checkpoint writes after the training log starts. `update_seconds` includes forward, backward, and optimizer updates.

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

Choose checkpoints using validation loss before scoring the test questions. Remove `--limit` for full test splits. `--tasks` accepts `gsm8k`, `math`, `mmlu`, `race`, `aime24`, and `aime25`.

| Task | Data used for fine-tuning and validation | Held-out scoring |
| --- | --- | --- |
| GSM8K | Seeded split of GSM8K Main train | Greedy generation and numeric accuracy, with a last-number fallback reported separately |
| MATH | Seeded split of the combined seven training subjects | Greedy generation and Math-Verify equivalence |
| MMLU | Auxiliary train and official validation | Zero-shot accuracy over the four answer-letter logits |
| RACE | Official `all` train and validation | Zero-shot accuracy over the four answer-letter logits |
| AIME | Evaluation only | Exact integer accuracy on all 30 questions per year for 2024 and 2025 |

Pass `--task math`, `--task mmlu`, or `--task race` after `--train-args` for in-domain experiments. Use a context that accommodates the longer passages and solutions. The evaluator writes per-question predictions and a summary recording the test split, dataset revision, example counts, and parsed-answer counts. The zero-shot prompts and decoding limit define these scores.
