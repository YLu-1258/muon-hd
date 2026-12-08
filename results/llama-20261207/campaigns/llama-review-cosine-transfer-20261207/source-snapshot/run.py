"""Queue experiment jobs with one process per GPU."""
import argparse
import fcntl
import json
import math
import os
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

RATES = [.002, .006, .02, .06, .2]
MODES = ["fixed", "additive", "multiplicative"]


@dataclass
class Job:
    name: str
    command: list[str]
    log: Path


def execute_jobs(jobs, gpus):
    """Schedule at most one subprocess on each listed device."""
    pending = deque(jobs)
    active = {}
    failed = []
    try:
        while pending or active:
            for gpu, (job, proc) in list(active.items()):
                code = proc.poll()
                if code is not None:
                    if code:
                        failed.append(job.name)
                        job.log.with_suffix(".failed").write_text(str(code))
                    print(f"{job.name}: {'failed' if code else 'complete'}", flush=True)
                    del active[gpu]
            for gpu in gpus:
                if gpu in active or not pending:
                    continue
                job = pending.popleft()
                with job.log.open("w") as log:
                    proc = subprocess.Popen(job.command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                                            stdout=log, stderr=subprocess.STDOUT)
                active[gpu] = (job, proc)
            if active:
                time.sleep(.25)
    finally:
        for _, proc in active.values():
            proc.terminate()
        for _, proc in active.values():
            proc.wait()
    return failed


def lr_jobs(rates, modes, hd_starts=None, hd_beta=None):
    jobs = {
        f"{mode}-{lr:g}": ["--mode", mode, "--lr", str(lr)]
        for lr in rates for mode in modes
        if mode != "multiplicative" or hd_starts is None or lr in hd_starts
    }
    if hd_beta is not None:
        for name, args in jobs.items():
            if name.startswith("multiplicative-"):
                args.extend(["--beta", str(hd_beta)])
    return jobs


def beta_jobs(initial_lr, betas):
    return {f"beta-{beta}": ["--mode", "multiplicative", "--lr", str(initial_lr), "--beta", str(beta)]
            for beta in betas}


def register_jobs(root, suite, jobs, extra, append, references):
    manifest = root / "suite.json"
    if not append:
        root.mkdir(parents=True, exist_ok=False)
        (root / "logs").mkdir()
        manifest.write_text(json.dumps({"suite": suite, "jobs": jobs, "extra": extra, "references": references}, indent=2))
        return

    if not manifest.is_file():
        raise ValueError(f"No existing suite at {root}")
    with (root / ".suite.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        existing = json.loads(manifest.read_text())
        if existing["suite"] != suite:
            raise ValueError(f"{root} is a {existing['suite']} suite")
        if references and (existing.get("references") != references or existing["extra"] != extra):
            raise ValueError("The existing suite uses different references or training settings")
        occupied = [name for name in jobs if name in existing["jobs"] or (root / name).exists()
                    or (root / "logs" / f"{name}.log").exists()]
        if occupied:
            raise ValueError(f"Jobs already exist in this suite: {', '.join(occupied)}")
        existing["jobs"].update(jobs)
        existing.setdefault("job_extra", {}).update({name: extra for name in jobs})
        tmp = manifest.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(existing, indent=2))
        tmp.replace(manifest)


def reference_jobs(root, lr, suite):
    if json.loads((root / "suite.json").read_text())["suite"] != suite:
        raise ValueError(f"Reference runs must come from a {suite} suite")
    references = {"Fixed (beta=0)": root / f"fixed-{lr:g}",
                  "Multiplicative beta=0.02": root / f"multiplicative-{lr:g}"}
    keys = ("steps", "eval_every", "batch_size", "microbatch", "aux_lr", "seed",
            "split_seed", "val_size", "max_length", "model", "model_revision",
            "dataset_revision", "device", "granularity")
    optional = {"task": "gsm8k", "prompt_format": "auto", "train_size": None,
                "no_gradient_checkpointing": False, "save_best": False, "checkpoint_dtype": "float32",
                "validation_microbatch": None}
    optional.update(schedule="constant", end_factor=0.0, warmup_steps=0)
    settings = []
    for (name, path), (mode, beta) in zip(references.items(), (("fixed", 0), ("multiplicative", .02))):
        config = json.loads((path / "config.json").read_text())
        status = json.loads((path / "status.json").read_text())
        if (status["state"] != "complete" or config["mode"] != mode
                or config["lr"] != lr or config["beta"] != beta or config["smoke"]):
            raise ValueError(f"{name} is not a completed matching reference: {path}")
        settings.append({**{key: config[key] for key in keys},
                         **{key: config.get(key, default) for key, default in optional.items()}})
    if settings[0] != settings[1]:
        raise ValueError("The two reference runs have different training settings")
    args = []
    for key, value in settings[0].items():
        flag = "--" + key.replace("_", "-")
        if value is True:
            args.append(flag)
        elif value is not None and value is not False:
            args.extend([flag, str(value)])
    return {name: str(path) for name, path in references.items()}, args


def main():
    p = argparse.ArgumentParser()
    p.add_argument("suite", choices=["mnist", "llama", "gemma"])
    p.add_argument("--output", type=Path)
    p.add_argument("--append", action="store_true", help="Add new jobs to an existing --output suite")
    p.add_argument("--gpus", nargs="+", default=["0"])
    p.add_argument("--rates", nargs="+", type=float, default=RATES)
    p.add_argument("--hd-starts", nargs="+", type=float, help="Starting rates for the Gemma HD comparison")
    p.add_argument("--hd-beta", type=float, help="Gemma's multiplicative HD beta")
    p.add_argument("--betas", nargs="+", type=float, help="Sweep multiplicative HD beta")
    p.add_argument("--fixed-control-lr", type=float, help="Add a fixed-LR control to a beta sweep")
    p.add_argument("--initial-lr", type=float, default=.002, help="Shared starting LR for --betas")
    p.add_argument("--reference-suite", type=Path, help="Reuse finished fixed and beta=0.02 runs")
    p.add_argument("--modes", nargs="+", choices=MODES)
    p.add_argument("--mnist-methods", nargs="+",
                   choices=["adam", "adam-hd", "adamw", "adamw-hd", "adam-hdm", "adamw-hdm"],
                   default=["adam", "adam-hd", "adamw", "adamw-hd"])
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--train-args", nargs=argparse.REMAINDER, default=[])
    a = p.parse_args()
    a.modes = a.modes or (["fixed", "multiplicative"] if a.suite == "gemma" else MODES)
    if a.append and a.output is None:
        p.error("--append requires --output pointing to an existing suite")
    if len(set(a.gpus)) != len(a.gpus):
        p.error("--gpus must list distinct devices")
    if (any(not math.isfinite(lr) or lr <= 0 for lr in a.rates)
            or len({f"{lr:g}" for lr in a.rates}) != len(a.rates) or len(set(a.modes)) != len(a.modes)):
        p.error("Rates must be finite and positive, and rates and modes must be distinct")
    if a.hd_starts is not None and (a.suite != "gemma" or "multiplicative" not in a.modes
            or not set(a.hd_starts) <= set(a.rates) or len(set(a.hd_starts)) != len(a.hd_starts)):
        p.error("--hd-starts requires Gemma multiplicative HD and distinct values from --rates")
    if a.hd_beta is not None and (a.suite != "gemma" or "multiplicative" not in a.modes or not 0 < a.hd_beta < 1):
        p.error("--hd-beta requires Gemma multiplicative HD and a beta between 0 and 1")
    if a.fixed_control_lr is not None:
        if not a.betas or not math.isfinite(a.fixed_control_lr) or a.fixed_control_lr <= 0:
            p.error("--fixed-control-lr requires --betas and a finite positive rate")
        if a.reference_suite and a.fixed_control_lr == a.initial_lr:
            p.error("The reference suite already supplies that fixed control")
    references, reference_args = {}, []
    if a.reference_suite and (not a.betas or a.smoke or a.train_args):
        p.error("--reference-suite requires --betas and uses the reference training settings")
    if a.betas:
        if a.suite == "mnist":
            p.error("--betas requires the llama or gemma suite")
        if (not math.isfinite(a.initial_lr) or a.initial_lr <= 0
                or any(not 0 < beta < 1 for beta in a.betas)
                or len(set(a.betas)) != len(a.betas)):
            p.error("Use a finite positive initial LR and distinct betas between 0 and 1")
        if a.reference_suite:
            if .02 in a.betas:
                p.error("The reference suite already supplies beta=0.02")
            try:
                references, reference_args = reference_jobs(a.reference_suite.resolve(), a.initial_lr, a.suite)
            except (ValueError, KeyError, OSError) as error:
                p.error(str(error))
    if a.suite == "mnist":
        jobs = {m: ["--method", m] for m in a.mnist_methods}
        smoke = ["--epochs", "1"]
    else:
        jobs = lr_jobs(a.rates, a.modes, a.hd_starts, a.hd_beta)
        smoke = ["--steps", "3", "--eval-every", "1", "--batch-size", "4"]

    if a.betas:
        jobs = beta_jobs(a.initial_lr, a.betas)
        if a.fixed_control_lr is not None:
            rate = str(a.fixed_control_lr)
            jobs[f"Fixed (LR={rate})"] = ["--mode", "fixed", "--lr", rate]

    model_args = ["--model", "google/gemma-3-1b-it"] if a.suite == "gemma" else []
    extra = model_args + (["--smoke", "--device", "cpu", *smoke] if a.smoke else []) + reference_args + a.train_args
    prefix = f"{a.suite}-beta" if a.betas else a.suite
    root = (a.output or Path(f"runs/{prefix}-{datetime.now():%Y%m%d-%H%M%S-%f}")).resolve()
    try:
        register_jobs(root, a.suite, jobs, extra, a.append, references)
    except (FileExistsError, ValueError) as error:
        p.error(str(error))
    print(f"Run directory: {root}", flush=True)
    print(f"Monitor: {sys.executable} -m report {root} --watch", flush=True)

    module = "experiments.mnist.train" if a.suite == "mnist" else "experiments.llama.train"
    failed = execute_jobs([
        Job(name, [sys.executable, "-m", module, *extra, *params, "--output", str(root / name)],
            root / "logs" / f"{name}.log")
        for name, params in jobs.items()
    ], a.gpus)
    from report import plot
    plot(root)
    if failed:
        raise SystemExit(f"Failed runs: {', '.join(failed)}. See {root / 'logs'}.")


if __name__ == "__main__":
    main()
