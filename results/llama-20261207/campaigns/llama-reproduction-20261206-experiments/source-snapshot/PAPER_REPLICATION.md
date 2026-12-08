# Gemma 1B replication of the GSM8K paper experiments

## Archived Llama runs

The original learning-rate grid and beta ablation contain 21 distinct completed runs. All 21 have metrics for steps 0 through 120 and development loss at steps 0, 10, …, 120. The two suites share the same 7,217 training row IDs and 256 development row IDs from the 7,473 GSM8K training examples. The official 1,319-question test split was outside the paper protocol. [Original LR grid manifest](runs/llama-20261122-202528-711272/suite.json) · [Original beta manifest](runs/llama-beta-lr0.002/suite.json)

| Setting | Archived value |
| --- | --- |
| Model | Llama 3.2 1B base, revision `4e20de362430cd3b72f300e6b0f18e50e7166e08` |
| Training budget | 120 updates, batch 128, microbatch 1, context 1,024 |
| Split and sampling | Split seed 42, run seed 0, batch sampler seed 1, sampling with replacement |
| Examples processed per run | 15,360 draws covering 6,369 distinct training rows |
| Selection metric | Reference-answer token-weighted development cross-entropy, including EOS |
| Muon settings | One global rate across 112 hidden matrices, Nesterov momentum 0.95, five Newton–Schulz iterations, upstream scaling |
| Auxiliary AdamW | Fixed LR `2e-5`, betas `(0.9, 0.95)` |
| Other optimizer settings | Zero weight decay, zero warmup, zero clipping, no LR schedule |
| Precision | FP32 weights, BF16 autocast, gradient checkpointing |

The first sweep crossed `0.002`, `0.006`, `0.02`, `0.06`, and `0.2` with fixed Muon, additive HD at beta `0.001`, and multiplicative HD at beta `0.02`. The second tested beta `0.1`, `0.2`, `0.5`, `0.75`, and `0.95` at initial rate `0.002`. It reused the fixed and beta `0.02` controls at `0.002` and added fixed `0.00186`, selected from the beta `0.5` trajectory.

The Gemma run uses the exact archived split row IDs and seeded effective batches. Gemma 3 1B IT has 182 eligible hidden matrices. The reproduction keeps the plain Question/Answer prompts and reference responses. The two completed 120-update Gemma controls used microbatch 16 with gradient checkpointing disabled for throughput. Both kept the effective batch at 128.

| Completed 120-update Gemma control | Best development loss | Update at best | Development loss at 120 |
| --- | ---: | ---: | ---: |
| Fixed `0.002` | 0.59136 | 20 | 0.65665 |
| Multiplicative from `0.002`, beta `0.02` | 0.59226 | 20 | 0.65953 |

The full campaign uses 250 updates, evaluates development loss every two updates, and keeps the original effective batch, context limit, and optimizer settings. Tokenization and GPU hardware differ from the Llama runs, so compare how the methods rank within each model. [Full campaign commands](HANDOFF.md)

## Dataset splits for the same protocol

The same 120-update, batch-128, context-1,024 settings and 10-step validation cadence apply when running the protocol on a different training dataset. Use a training pool without a manual cap, reserve or sample 256 development examples, and select checkpoints with development loss. The table gives the source sizes before filtering examples for context length.

| Dataset | Training pool | Development source | Full held-out scoring pool |
| --- | ---: | --- | ---: |
| GSM8K | 7,217 | 256 held out from the 7,473 training problems | 1,319 |
| MATH | 7,244 | 256 held out from 7,500 problems across seven training subjects | 5,000 |
| MMLU | 99,842 auxiliary training examples | 256 sampled from 1,531 official validation examples | 14,042 |
| RACE | 87,866 | 256 sampled from 4,887 official validation examples | 4,934 |
| AIME 2024 and 2025 | Evaluation only | — | 30 per year |

For the new datasets, `--task math`, `--task mmlu`, and `--task race` select these training and development sources. Omitting `--limit` in the evaluator scores the full held-out split. The earlier short Gemma trials are documented separately. [Run instructions](README.md) · [Earlier Gemma results](RESULTS.md)
