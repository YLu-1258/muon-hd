# Paper result files

Run `python -m scripts.build_paper_results` from the muon-hd root with NumPy and Matplotlib. The script regenerates the plots and three numerical tables in `reports/paper-reproduction/figures` and the search ledger here. It reads archived training and evaluation logs. No GPU or checkpoints are required.

- `final-answer-v2.1.csv` contains the per-file counts from the v2.1 follow-up rescore for the two latest campaigns plus the reused GSM8K cosine evaluation from seed 2. The hashes identify the original response files. Version fingerprint `dfeae13d4de83a4ea1b6f4b9cd25656a631c8a28fa0715c320045279e1134668`.
- `search-by-seed.csv` contains the 60 selected checkpoints for five strategies, four tasks and three seeds. Some searches share a checkpoint. The methods fine_fixed, coarse_fixed, coarse_hd, cosine3 and cosine mean seven fixed rates, three fixed rates, three HD starts, three cosine peaks and nine cosine peaks, respectively.

In the search ledger, rate is the full initial rate, step is the validation-selected update, loss is answer-token validation cross-entropy, and accuracy is a percentage. Gap is the percentage loss change from the seven-rate reference and delta is the accuracy change in percentage points. Update, logged and evaluation are GPU-hours. Logged time includes updates. Evaluation time is for the winner. Each strategy pays for all of its candidates, including reused runs.

The paper's remaining follow-up results use `results/llama-submission-20261212/paired-results.json`. For MATH and GSM8K use the updated counts above in place of the original correct counts. The path cleanup preserves the logged metrics and predictions.

## Numerical appendix

Run `python -m scripts.build_sweep_appendix` after the main figure script. It writes `reports/paper-reproduction/sweep-appendix.tex` and `results/paper/sweep-runs.csv`. The CSV records each archived campaign entry, including the 51 reused training records in the 240-entry main grid. It is not a count of independent model fits. For the two MNIST executions, the loss columns refer to the test split. The other loss columns refer to validation. Step zero is excluded. One row represents one completed configuration and seed within a campaign. The table generator checks that each included record appears in the appendix. Rates in the CSV are unscaled. The `additive-v2.1.csv` file records the rescored GSM8K additive predictions and eight MATH shards.
