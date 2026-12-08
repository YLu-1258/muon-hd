# Multi-GPU Gemma sweep handoff

Run this campaign on a Linux host with allocated NVIDIA GPUs. Use the archived Llama configs and step logs as the paper reference. The full Gemma campaign extends that protocol to 250 updates. The earlier Gemma pilots and the two completed 120-update reference runs are separate experiments. Report results from completed runs at the requested budget.

## Set up the checkout

If you received the Git bundle, clone it locally.

```bash
git clone -b gemma-lr-sweep-benchmarks muon-hd-gemma-multigpu.bundle muon-hd
cd muon-hd
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count()); assert torch.cuda.is_available()'
hf auth login
```

Use a CUDA-enabled PyTorch build compatible with the host's driver and GPU. Accept the Gemma model terms on Hugging Face with the account used by `hf auth login`. The model and dataset revisions are pinned in the checkout. Define `HF_HOME` on a sufficiently large local scratch volume if the default cache is small. Allow roughly 200 GB for the BF16 checkpoints, cached weights, and outputs of the four-task campaign. [PyTorch installer](https://pytorch.org/get-started/locally/) · [Gemma 3 1B IT](https://huggingface.co/google/gemma-3-1b-it)

## Launch and monitor

The optional CPU smoke command checks the scheduler and output formats with synthetic training. It writes the intended evaluation commands without running inference.

```bash
python -m experiments.llama.campaign --smoke --tasks gsm8k math \
  --output runs/gemma-campaign-smoke
```

Use only allocated GPUs. The launcher schedules one independent model per GPU and distributes the jobs from all four datasets across those GPUs at each stage. On a scheduler that sets `CUDA_VISIBLE_DEVICES`, omit `--gpus` to use the inherited allocation. On an unmasked host, use the actual GPU indices or UUIDs shown by `nvidia-smi`.

```bash
python -m experiments.llama.campaign --gpus 0 1 2 3 \
  --output runs/gemma-multigpu --steps 250 --eval-every 2 \
  --microbatch 4 --eval-batch-size 16
```

`--microbatch` changes the number of examples processed together and leaves the effective batch at 128. Use the same microbatch throughout one campaign. Monitor the per-task progress in a second terminal. The phase names are `grid`, `beta`, and `control`. The corresponding directories appear when each phase is scheduled.

```bash
python -m report runs/gemma-multigpu/gsm8k/grid --watch
python -m report runs/gemma-multigpu/gsm8k/grid --plot --plot-every 2
```

Keep the same scientific settings when restarting. `--resume` keeps verified complete trials and reruns incomplete ones from the starting weights. It archives the interrupted attempt so failures remain diagnosable. The allocation can change between invocations.

```bash
python -m experiments.llama.campaign --gpus 0 1 2 3 \
  --output runs/gemma-multigpu --steps 250 --eval-every 2 \
  --microbatch 4 --eval-batch-size 16 --resume
```

For separate machines, run task subsets with `--tasks` and use a distinct `--output` on each machine. Include `math` on the machine that should also evaluate AIME. Keep the model, training settings, and benchmark settings the same across machines. The code produces aggregate summaries for the tasks in each output root.

## Scientific protocol

- GSM8K, MATH, MMLU, and RACE each get independent training runs. Every condition starts from the pinned Gemma 3 1B IT checkpoint and uses only that task's training data. The launcher uses the full eligible training pools, samples with replacement, and applies the 1,024-token training limit. Each trial takes 32,000 training draws over 250 updates. Use each run's `split.json` for the actual retained train and development counts.
- For each task, the grid crosses `0.002`, `0.006`, `0.02`, `0.06`, and `0.2` with fixed Muon, additive HD at beta `0.001`, and multiplicative HD at beta `0.02`. From the completed fixed grid, select the rate with the lowest post-update development loss. At that rate, run the multiplicative beta ablation at `0.1`, `0.2`, `0.5`, `0.75`, and `0.95`, reusing the corresponding fixed and beta `0.02` grid trials.
- Use the final LR of the beta `0.5` trajectory as an additional fixed-rate control when it differs from rates already tested. GSM8K also runs the paper's literal fixed `0.00186` control. This is 80 grid and beta trials plus up to five distinct fixed controls. Any numerical divergence is reported separately from completed training and excluded from checkpoint selection.
- Log training loss and the applied rate at every update. Measure reference-token development cross-entropy at step 0 and every 2 updates through step 250 and plot both curves at that interval. The summary preserves step 120 and the best loss through step 120 at the paper's original 10-update cadence. A synchronized update time excludes validation and checkpoint writes. Report sums across trials as aggregate GPU time and report elapsed wall time separately.
- Select the best fixed and adaptive checkpoint for each task using post-update development cross-entropy. Score those two checkpoints and the original model on the task's entire official test split. GSM8K uses the paper's plain question/answer prompt and reports formatted and flexible numeric accuracy. MATH uses greedy generation and Math-Verify. MMLU and RACE use zero-shot answer-letter scoring. Each variant in a benchmark uses the same prompts and scoring. Generative GSM8K and MATH runs allow 512 new tokens.
- AIME uses the original model and the two selected **MATH** checkpoints. Score all 30 questions from each of 2024 and 2025 using 1,024 new tokens and exact integer scoring. The AIME exam questions are held out from fine-tuning.

| Official scoring pool | Expected examples per model |
| --- | ---: |
| GSM8K | 1,319 |
| MATH | 5,000 |
| MMLU | 14,042 |
| RACE | 4,934 |
| AIME 2024 | 30 |
| AIME 2025 | 30 |

## Verify and report back

- Check the campaign's top-level `training-summary.json` and `summary.json`. Each training phase has a manifest, per-job `config.json`, `split.json`, `metrics.jsonl`, `best.json`, `best.pt`, and `results.json` for the phase. The phase plots are named `comparison.png` and the grid's first-to-target analysis is in `efficiency.json` when every grid trial completes.
- Verify actual update counts and evaluation cadence, the independent checkpoints per task, and the full test denominators above. The launcher checks that completed trials within each task used identical train and development row IDs. Evaluation writes one result folder per task and model variant and saves per-question predictions and scoring metadata. The launcher checks that results cover the complete ordered test split before writing the campaign summary.
- Report each condition's best post-update and final development loss, best step, final LR, and any divergence. Compare retained checkpoint accuracy against the original model using counts and percentages. For the efficiency claim, compare the same starting rate and consider the costs of the fixed grid and beta tuning. Use the step-120 results for comparison with the archived Llama runs.
- If a job fails for infrastructure reasons, inspect the matching `logs/*.log`, restore the allocation or environment, and resume. Use a fresh campaign output if you change the training settings. Paths under `runs/gemma-*` are local outputs and model weights are kept out of Git.

## Reference runs and optional checks

The paper's original fixed grid and beta runs remain under `runs/llama-*`. To rerun the literal 120-step GSM8K protocol with Gemma, including the paper's `0.002` beta anchor and `0.00186` fixed control, use the separate two-stage command in the README. The broader campaign above chooses a beta anchor from each task's own completed grid. [Original settings and data audit](PAPER_REPLICATION.md) · [Repository commands](README.md)

Run the original MNIST optimizer reference independently if required. It uses its own MLP and six Adam variants.

```bash
python run.py mnist --gpus 0 1 2 3 --output runs/gemma-paper-mnist-reference \
  --mnist-methods adam adam-hd adam-hdm adamw adamw-hd adamw-hdm
```

The separate Gemma 270M IT pilot can check the pipeline quickly. Use a different output root to keep the pilot visibly separate from the full campaign.

```bash
python run.py gemma --gpus 0 1 2 3 --output runs/gemma-270m-pilot \
  --rates 0.0003 0.001 0.003 0.01 0.03 --hd-starts 0.001 0.01 --hd-beta 0.5 \
  --train-args --model google/gemma-3-270m-it --steps 24 --eval-every 4 \
    --batch-size 8 --microbatch 2 --val-size 64 --train-size 1536 --max-length 512
```
