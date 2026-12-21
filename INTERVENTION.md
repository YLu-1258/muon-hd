# LR intervention overlay
Copy the three Python files into the original repository at their existing relative paths. Run from repo root with the original environment and identical local Llama checkpoint. Keep original archived results available. No checkpoints are saved by the new runs; validation is every two updates as before.

```bash
python -m experiments.llama.intervention --model Llama-3.2-checkpoints/Llama-3.2-1B --output results/intervention-pilot --gpus 0 1 2 3 --plan-only
# Remove --plan-only to launch. Repeat identical command to retry incomplete runs.
python -m experiments.llama.intervention --model Llama-3.2-checkpoints/Llama-3.2-1B --output results/intervention-pilot --gpus 0 1 2 3
```
Full campaign: use a separate output directory and add `--tasks gsm8k math mmlu race --switches 5 20 40`. This repeats the pilot; to avoid repetition use separate campaigns for missing task/switch combinations. `--forced-hd` adds HD resets to the fixed switch jobs. Switch after k completed updates; update k+1 uses exact target; HD resumes adaptation on k+2. Momentum and auxiliary AdamW are preserved. No optimizer-state reset.

Outputs: plan.json, per-run logs, summary.csv (paired final and best losses and prefix discrepancy), curves.csv. Inspect prefix discrepancies before interpreting results. Historical GSM8K reused runs lack model.json; verify identical local model weights manually. Split and sampling metadata are required to match. GPU execution and end-to-end report generation not tested here. CPU smoke tests passed for fixed and HD switching; archived plans generated for 12 and 72 runs. No generated-answer evaluation or plotting included yet.
