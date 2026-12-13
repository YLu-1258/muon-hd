import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import matched_results as mr


class MatchedResultsTest(unittest.TestCase):
    def test_log_distance_and_boundaries(self):
        grid = [1, 2, 4, 8, 16]
        self.assertEqual(mr.local_grid(grid, 0.1), [1, 2, 4])
        self.assertEqual(mr.local_grid(grid, 2.9), [2, 4, 8])
        self.assertEqual(mr.local_grid(grid, 40), [4, 8, 16])

    def test_archived_pairs(self):
        base = Path("results/llama-four-task-search-20261209")
        design = json.loads((base / "design.json").read_text())

        def load(t, s, family, r):
            files = [
                base / part / t / f"seed-{s}" / f"{family}-{r:g}" / "metrics.jsonl"
                for part in ("training", "reused")
            ]
            (p,) = [path for path in files if path.is_file()]
            return [json.loads(line) for line in p.read_text().splitlines()]

        def best(run):
            return min(
                (v for v in run[1:] if "validation_loss" in v),
                key=lambda v: v["validation_loss"],
            )

        with tempfile.TemporaryDirectory() as d, patch.object(mr, "figures"):
            mr.compare(Path(d) / "figures", base, design, load, best)
            results = json.loads((Path(d) / "matched-summary.json").read_text())
        self.assertEqual(results["all"]["n"], 48)
        self.assertEqual(results["all"]["sweep_wins"], 44)
        self.assertAlmostEqual(results["all"]["overhead_pct"], 0.239, places=3)
        self.assertEqual(results["low"]["local_matches"], 23)
        self.assertEqual(results["0.002"]["local_matches"], 0)
        near = results["within_factor_two"]
        far = results["factor_four_or_more"]
        self.assertEqual(
            (near["n"], near["best_wins"], near["hd_wins_vs_cosine"]), (23, 7, 11)
        )
        self.assertEqual((far["n"], far["agree_20"], far["best_wins"]), (25, 18, 16))
        for task in design["tasks"]:
            gap = results[task]["gap_pct"]
            self.assertEqual(gap["hd"] < gap["fixed"], task == "race")
