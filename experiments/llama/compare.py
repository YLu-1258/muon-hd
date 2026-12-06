"""Measure learning-rate search cost from a completed suite's validation curves."""
import argparse
import json
import math
from pathlib import Path

from report import metrics, run_paths, runs


def cost(rows):
    result = dict(updates=sum(row["step"] for row in rows), run_seconds=sum(row["seconds"] for row in rows))
    if all("update_seconds" in row or row["step"] == 0 for row in rows):
        result["update_seconds"] = sum(row.get("update_seconds", 0) for row in rows)
    return result


def compare(root, tolerance):
    configs, curves = {}, {}
    for name, path in run_paths(root, runs(root)).items():
        if json.loads((path / "status.json").read_text())["state"] != "complete":
            raise ValueError(f"Run {name} did not complete")
        configs[name] = json.loads((path / "config.json").read_text())
        curves[name] = {row["step"]: row for row in metrics(path / "metrics.jsonl") if "validation_loss" in row}
    shared = [{k: v for k, v in config.items() if k not in ("mode", "beta", "lr", "output")}
              for config in configs.values()]
    if not shared or any(settings != shared[0] for settings in shared[1:]):
        raise ValueError("Runs must have the same training and evaluation settings")
    steps = sorted(next(iter(curves.values())))
    if len(steps) < 2 or steps[0] != 0 or any(sorted(curve) != steps for curve in curves.values()):
        raise ValueError("Runs must have matching validation steps starting at zero")
    fixed = [name for name, cfg in configs.items() if cfg["mode"] == "fixed"]
    adaptive = [name for name, cfg in configs.items() if cfg["mode"] != "fixed"]
    if len(fixed) < 2 or not adaptive:
        raise ValueError("Compare at least two fixed rates and one adaptive run")

    best = {name: min((curves[name][step] for step in steps[1:]), key=lambda row: row["validation_loss"])
            for name in curves}
    best_fixed = min(fixed, key=lambda name: best[name]["validation_loss"])
    best_adaptive = min(adaptive, key=lambda name: best[name]["validation_loss"])
    target = best[best_fixed]["validation_loss"] * (1 + tolerance)
    hits = {name: next((row for row in curve.values() if row["validation_loss"] <= target), None)
            for name, curve in curves.items()}

    def portfolio(names):
        first = min((hits[name]["step"] for name in names if hits[name] is not None), default=None)
        return dict(first_hit_step=first,
                    cost_to_target=None if first is None else cost([curves[name][first] for name in names]),
                    full_cost=cost([curves[name][steps[-1]] for name in names]))

    return dict(settings=shared[0], tolerance=tolerance, target_loss=target, best_fixed=best_fixed,
                best_adaptive=best_adaptive, fixed_sweep=portfolio(fixed), adaptive_portfolio=portfolio(adaptive),
                runs={name: dict(initial_loss=curves[name][0]["validation_loss"], mode=config["mode"],
                                 beta=config["beta"], start_lr=config["lr"], best=best[name],
                                 final=curves[name][steps[-1]], first_hit=hits[name],
                                 cost_to_target=None if hits[name] is None else cost([hits[name]]))
                      for name, config in configs.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--tolerance", type=float, default=0.01,
                        help="Relative tolerance above the best post-update fixed development loss")
    args = parser.parse_args()
    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error("Tolerance must be finite and nonnegative")
    print(json.dumps(compare(args.suite, args.tolerance), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
