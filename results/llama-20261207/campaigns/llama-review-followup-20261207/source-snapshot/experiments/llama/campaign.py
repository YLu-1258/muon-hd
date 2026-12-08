"""Run and verify a full Gemma learning-rate campaign on allocated GPUs."""
import argparse
import fcntl
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

from experiments.llama.compare import compare
from experiments.llama.data import REVISIONS, TRAIN_TASKS
from experiments.llama.train import GEMMA, LLAMA, LLAMA_REVISION
from report import metrics, plot
from run import MODES, RATES, Job, beta_jobs, execute_jobs, lr_jobs

BETAS = (.1, .2, .5, .75, .95)
TEST_SIZES = dict(gsm8k=1319, math=5000, mmlu=14042, race=4934, aime24=30, aime25=30)


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def check_manifest(path, expected):
    if path.exists() and read_json(path) != expected:
        raise ValueError(f"Settings differ from the existing manifest at {path}")
    write_json(path, expected)


def archive_incomplete(output, log):
    paths = [path for path in (output, log, log.with_suffix(".failed")) if path.exists()]
    if paths:
        archive = output.parent / "attempts" / output.name / str(time.time_ns())
        archive.mkdir(parents=True)
        for path in paths:
            path.rename(archive / path.name)


def training_args(args, task):
    result = ["--model", args.model, "--model-revision", args.model_revision, "--task", task,
              "--dataset-revision", REVISIONS[task], "--steps", str(args.steps),
              "--eval-every", str(args.eval_every), "--microbatch", str(args.microbatch),
              "--batch-size", "128", "--val-size", "256", "--max-length", "1024",
              "--seed", "0", "--split-seed", "42", "--aux-lr", "2e-5", "--granularity", "global",
              "--prompt-format", "plain" if task == "gsm8k" else "auto",
              "--save-best", "--checkpoint-dtype", "bfloat16"]
    if args.smoke:
        result.extend(["--smoke", "--device", "cpu", "--batch-size", "4"])
    result.extend(getattr(args, "training_overrides", []))
    return result


def trial_result(path, args):
    state = read_json(path / "status.json")
    diverged = state.get("error_type") == "FloatingPointError"
    if state.get("state") != "complete" and not diverged:
        return None
    rows = metrics(path / "metrics.jsonl")
    dev = [row for row in rows if "validation_loss" in row]
    best = min((row for row in dev if row["step"] > 0), key=lambda row: row["validation_loss"], default=None)
    if not diverged:
        expected_dev = sorted({*range(0, args.steps + 1, args.eval_every), args.steps})
        if ([r["step"] for r in rows] != list(range(args.steps + 1))
                or [r["step"] for r in dev] != expected_dev or not best
                or not (path / "best.pt").is_file()
                or read_json(path / "best.json").get("step") != best["step"]):
            return None
    config = read_json(path / "config.json")
    split = read_json(path / "split.json").get("indices", {})
    paper_rows = [r for r in dev if 0 < r["step"] <= 120 and r["step"] % 10 == 0]
    return dict(path=str(path.relative_to(args.output)), mode=config["mode"], beta=config["beta"],
                initial_lr=config["lr"], state="diverged" if diverged else "complete",
                error=state.get("error"), split_rows={name: len(indices) for name, indices in split.items()},
                split_sha256=hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest(),
                best=best, step120=next((r for r in dev if r["step"] == 120), None),
                best_through_120_at_10=min(paper_rows, key=lambda r: r["validation_loss"], default=None),
                last=rows[-1] if rows else None)


def train_stage(args, phase, plans):
    scheduled = []
    for task, (jobs, references) in plans.items():
        directory = args.output / task / phase
        logs = directory / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        extra = training_args(args, task)
        check_manifest(directory / "suite.json", dict(suite="llama" if "llama" in args.model.lower() else "gemma", jobs=jobs, extra=extra, references=references))
        for name, options in jobs.items():
            output, log = directory / name, logs / f"{name}.log"
            if trial_result(output, args) is None:
                archive_incomplete(output, log)
                command = [sys.executable, "-m", "experiments.llama.train", *extra, *options, "--output", str(output)]
                scheduled.append(Job(f"{task}/{phase}/{name}", command, log))
    print(f"{phase}: {len(scheduled)} training jobs queued", flush=True)
    execute_jobs(scheduled, args.gpus)

    results, incomplete = {}, []
    for task, (jobs, _) in plans.items():
        directory = args.output / task / phase
        results[task] = {name: trial_result(directory / name, args) for name in jobs}
        for name, result in results[task].items():
            if result is None:
                incomplete.append(str(directory / "logs" / f"{name}.log"))
        write_json(directory / "results.json", results[task])
        if jobs:
            plot(directory, every=args.eval_every)
    if incomplete:
        raise RuntimeError("Incomplete training jobs. Inspect these logs and use --resume:\n" + "\n".join(incomplete))
    return results


def best_run(runs, fixed):
    candidates = [r for r in runs if r["state"] == "complete" and (r["mode"] == "fixed") == fixed]
    if not candidates:
        raise RuntimeError(f"No complete {'fixed' if fixed else 'adaptive'} trial to select")
    return min(candidates, key=lambda r: r["best"]["validation_loss"])


def evaluation_plan(selections):
    plan = {}
    for task, choices in selections.items():
        plan[task] = {"base": None, **{role: run["path"] for role, run in choices.items()}}
    if "math" in plan:
        plan["aime"] = plan["math"].copy()
    return plan


def eval_result(output, tasks):
    result = read_json(output / "summary.json")
    if set(result.get("tasks", {})) != set(tasks) or result.get("limit_per_non_aime_task") is not None:
        return None
    for task in tasks:
        predictions = output / f"{task}.jsonl"
        score = result["tasks"][task]
        if (score["total"] != TEST_SIZES[task] or score["available"] != score["total"]
                or not predictions.is_file()):
            return None
        with predictions.open() as rows:
            ids = [json.loads(row)["index"] for row in rows]
        if ids != list(range(score["total"])):
            return None
    return result


def evaluate(args, plan):
    directory = args.output / "evaluation"
    logs = directory / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    evaluation_jobs = {}
    for task, choices in plan.items():
        tasks = ["aime24", "aime25"] if task == "aime" else [task]
        for role, checkpoint in choices.items():
            name = f"{task}-{role}"
            output = directory / name
            command = [sys.executable, "-m", "experiments.llama.evaluate", "--tasks", *tasks,
                       "--model", args.model, "--model-revision", args.model_revision,
                       "--output", str(output), "--batch-size", str(args.eval_batch_size),
                       "--prompt-format", "plain" if task == "gsm8k" else "auto",
                       "--max-new-tokens", "1024" if task == "aime" else "512"]
            if checkpoint:
                command.extend(["--checkpoint", str(args.output / checkpoint)])
            evaluation_jobs[name] = (output, tasks, Job(name, command, logs / f"{name}.log"))
    check_manifest(directory / "plan.json", {name: job.command for name, (_, _, job) in evaluation_jobs.items()})
    if args.smoke:
        print("CPU smoke completed. Evaluation commands recorded without running model inference.", flush=True)
        return {}
    pending = []
    for output, tasks, job in evaluation_jobs.values():
        if eval_result(output, tasks) is None:
            archive_incomplete(output, job.log)
            pending.append(job)
    print(f"evaluation: {len(pending)} full-split jobs queued", flush=True)
    execute_jobs(pending, args.gpus)
    results = {name: eval_result(output, tasks) for name, (output, tasks, _) in evaluation_jobs.items()}
    incomplete = [name for name, result in results.items() if result is None]
    if incomplete:
        raise RuntimeError(f"Incomplete evaluation jobs: {', '.join(incomplete)}. Inspect {logs} and use --resume.")
    return results


def run_campaign(args):
    started = time.monotonic()
    rates = (.002, .006) if args.smoke else RATES
    betas = (.1, .5) if args.smoke else BETAS
    grid = train_stage(args, "grid", {task: (lr_jobs(rates, MODES), {}) for task in args.tasks})
    anchors = {task: best_run(trials.values(), fixed=True)["initial_lr"] for task, trials in grid.items()}
    beta_plans = {}
    for task, anchor in anchors.items():
        beta_plans[task] = (beta_jobs(anchor, betas), {
            "Fixed at ablation start": f"../grid/fixed-{anchor:g}",
            "Multiplicative beta=0.02": f"../grid/multiplicative-{anchor:g}",
        })
    beta = train_stage(args, "beta", beta_plans)
    control_plans, endpoint_rates = {}, {}
    for task in args.tasks:
        jobs = {}
        if task == "gsm8k":
            jobs["paper-control"] = ["--mode", "fixed", "--lr", "0.00186"]
        trial = beta[task]["beta-0.5"]
        rate = float(f"{trial['last']['rates']['global']:.8g}") if trial["state"] == "complete" else None
        endpoint_rates[task] = rate
        if rate is not None and rate not in rates and not (task == "gsm8k" and rate == .00186):
            jobs["learned-endpoint"] = ["--mode", "fixed", "--lr", str(rate)]
        control_plans[task] = (jobs, {})
    control = train_stage(args, "control", control_plans)

    selections = {}
    for task, trials in grid.items():
        candidates = [*trials.values(), *beta[task].values(), *control[task].values()]
        if len({r["split_sha256"] for r in candidates if r["state"] == "complete"}) != 1:
            raise RuntimeError(f"Inconsistent training or development splits in {task}")
        selections[task] = {"fixed": best_run(candidates, fixed=True), "hd": best_run(candidates, fixed=False)}
        if all(r["state"] == "complete" for r in trials.values()):
            directory = args.output / task / "grid"
            write_json(directory / "efficiency.json", compare(directory, tolerance=.01))
    plan = evaluation_plan(selections)
    report = dict(smoke=args.smoke, beta_starting_rates=anchors, beta_half_endpoint_rates=endpoint_rates,
                  selections=selections, train=dict(grid=grid, beta=beta, control=control))
    write_json(args.output / "training-summary.json", report)
    report["evaluation"] = evaluate(args, plan)
    report["invocation_wall_seconds"] = time.monotonic() - started
    write_json(args.output / "summary.json", report)
    print(f"Campaign summary: {args.output / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", nargs="+", help="Allocated CUDA device indices or GPU UUIDs")
    parser.add_argument("--tasks", nargs="+", choices=TRAIN_TASKS, default=list(TRAIN_TASKS))
    parser.add_argument("--model", default="google/gemma-3-1b-it")
    parser.add_argument("--model-revision")
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--resume", action="store_true", help="Keep complete jobs and retry incomplete jobs")
    parser.add_argument("--smoke", action="store_true", help="Run a synthetic CPU smoke test only")
    args = parser.parse_args()
    if Path(args.model).is_dir():
        args.model = str(Path(args.model).resolve())
    if args.model_revision is None:
        args.model_revision = LLAMA_REVISION if args.model == LLAMA else GEMMA.get(args.model, "main")
    if min(args.steps, args.eval_every, args.microbatch, args.eval_batch_size) < 1:
        parser.error("Steps, evaluation interval, and batch sizes must be positive")
    if len(set(args.tasks)) != len(args.tasks):
        parser.error("Tasks must be distinct")
    if args.smoke:
        if args.gpus:
            parser.error("--smoke runs on CPU")
        args.steps, args.eval_every, args.microbatch, args.gpus = 4, 2, 2, [""]
    else:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        allocated = visible.split(",") if visible else []
        args.gpus = args.gpus or allocated
        if (not args.gpus or len(set(args.gpus)) != len(args.gpus)
                or any(not gpu.isdecimal() and not gpu.startswith(("GPU-", "MIG-")) for gpu in args.gpus)):
            parser.error("Provide distinct allocated GPU indices or UUIDs using --gpus or CUDA_VISIBLE_DEVICES")
        if visible is not None and not set(args.gpus) <= set(allocated):
            parser.error("--gpus must use identifiers from the existing CUDA_VISIBLE_DEVICES allocation")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=args.resume)
    # Treat a graceful external stop like Ctrl-C so the shared launcher reaps its workers.
    def stop(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    with (args.output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"A campaign is already using {args.output}")
        check_manifest(args.output / "plan.json", {key: value for key, value in vars(args).items()
                                                  if key not in ("output", "resume", "gpus")})
        run_campaign(args)


if __name__ == "__main__":
    main()
