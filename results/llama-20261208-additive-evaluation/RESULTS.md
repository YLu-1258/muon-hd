# Single-seed additive HD test evaluation

Checkpoints selected only by validation loss from the original five-rate additive sweep. Training seed 0, beta 0.001, 250 training updates. Full official test sets; same evaluator and 512-token generation budget as the final comparison. MATH is split into eight disjoint shards; merged coverage is checked for duplicates and missing examples.

| Task | Test accuracy | Correct / total | Best validation loss | Starting LR |
|---|---:|---:|---:|---:|
| MATH | 1.60% | 80 / 5000 | 2.726539 | 0.002 |
| MMLU | 22.98% | 3227 / 14042 | 0.691114 | 0.2 |
| RACE | 24.18% | 1193 / 4934 | 0.689023 | 0.2 |
