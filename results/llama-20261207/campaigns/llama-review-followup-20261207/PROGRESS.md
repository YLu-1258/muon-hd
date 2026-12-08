# Llama reproduction progress

2026-12-08 01:04:12 UTC

Overall state: **running**; launcher PID: 4047365

| Stage | State | Attempts | Elapsed hours |
| --- | --- | ---: | ---: |
| core120 | complete | 1 | 2.42 |
| core-endpoints | complete | 1 | 0.59 |
| priority-evaluation | complete | 1 | 0.35 |
| cosine-extension | complete | 1 | 1.46 |
| overhead | complete | 1 | 0.35 |
| math-budget-probe | complete | 1 | 0.31 |
| fine-discovery | complete | 1 | 3.43 |
| cross250 | complete | 1 | 4.45 |
| cross-endpoints | running | 1 | 0.00 |

Training job states: {'complete': 128, 'running': 9}

| Active training run | Last logged step | Budget |
| --- | ---: | ---: |
| cross-endpoints/math/seed-1/matched-endpoint | 19 | 250 |
| cross-endpoints/math/seed-2/matched-endpoint | 19 | 250 |
| cross-endpoints/math/seed-3/matched-endpoint | 19 | 250 |
| cross-endpoints/race/seed-1/matched-endpoint | 15 | 250 |
| cross-endpoints/race/seed-2/matched-endpoint | 12 | 250 |
| cross-endpoints/race/seed-3/matched-endpoint | 10 | 250 |
| cross-endpoints/mmlu/seed-3/matched-endpoint | 14 | 250 |
| cross-endpoints/mmlu/seed-1/matched-endpoint | 10 | 250 |
| cross-endpoints/mmlu/seed-2/matched-endpoint | 18 | 250 |

```text
index, memory.used [MiB], utilization.gpu [%]
0, 19831 MiB, 90 %
1, 19870 MiB, 91 %
2, 20201 MiB, 8 %
3, 20163 MiB, 98 %
4, 20181 MiB, 98 %
5, 476 MiB, 0 %
6, 19890 MiB, 98 %
7, 19750 MiB, 100 %
8, 19768 MiB, 95 %
9, 19830 MiB, 91 %
```

Full logs: launcher.log, events.jsonl, per-stage logs/. Verified results: RESULTS.md.
