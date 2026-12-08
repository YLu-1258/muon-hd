# Learning a cosine peak: results

Fresh seeds 1–3; all refits start from original model weights. Smoke runs are synthetic.

| Method | Best dev CE, mean ± sample SD |
| --- | ---: |
| learn20-cosine | 0.657195 ± 0.005607 |
| learn20-constant | 0.672309 ± 0.002836 |
| learn120-cosine | 0.647232 ± 0.003212 |
| cosine-grid-selected | 0.608325 ± 0.004826 |

Pilot prefix cost is a simulated early-stop policy; the donor was actually run for 120 updates.
Beta .75 and initial LR .002 were informed by prior experiments; no claim of zero prior tuning.
The 120-update endpoint route costs 240 updates and is a diagnostic, not a cheap pilot.
Failures/retries and this whole study cost more than any individual policy. Raw attempt logs are retained.
Seed-matched refits restart model and optimizer. This is not within-run continuation.
No warmup in this matched comparison; auxiliary AdamW LR stays fixed.

Full evaluation counts and paired losses: `results.json`.

![Training, development, and applied rates](training-curves.png)
