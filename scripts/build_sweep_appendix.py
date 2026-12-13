"""Generate the numerical appendix from complete training records. Run after build_paper_results.py."""

import csv
import json
import os
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

base = Path("results/llama-four-task-search-20261209")
follow = Path("results/llama-submission-20261212")
early = Path("results/llama-20261207/campaigns")
dest = Path("results/paper")
design = json.loads((base / "design.json").read_text())
tasks = design["tasks"]
data = []


def collect(group, folder):
    for f in sorted(folder.rglob("metrics.jsonl")):
        if "attempts" in f.parts or "overhead" in f.parts or "preflight" in f.parts:
            continue
        p = f.parent
        c = json.loads((p / "config.json").read_text())
        mnist = "epochs" in c
        with f.open() as stream:
            a = [
                x
                for line in stream
                if (x := json.loads(line))["step"] and "validation_loss" in x
            ]
        last = a[-1]
        assert (
            last["epoch" if mnist else "step"] == c["epochs" if mnist else "steps"]
        ), p
        b = min(a, key=lambda v: v["validation_loss"])
        source = f.relative_to(folder).parts[0] if group == "early" else group
        mode = c.get("mode", c.get("method"))
        schedule = c.get("schedule", "constant")
        flag = c.get("warmup_steps", 0)
        label = {"fixed": "Fixed", "additive": "Additive", "multiplicative": "HD"}.get(
            mode, mode
        )
        if schedule != "constant":
            label = schedule.title() + (" + warmup" if flag else "")
        data.append(
            {
                "campaign": source,
                "task": "mnist" if mnist else c.get("task", "gsm8k"),
                "seed": c["seed"],
                "method": label,
                "initial_lr": c["lr"],
                "beta": c["beta"],
                "schedule": schedule,
                "warmup": flag,
                "updates": last["step"],
                "eval_interval": c.get("eval_every", 469),
                "split": "test" if mnist else "validation",
                "best_step": b["step"],
                "best_loss": b["validation_loss"],
                "final_loss": last["validation_loss"],
                "final_lr": last["rates"]["global"],
                "path": str(p),
                "name": p.name,
            }
        )


for sub in ["training", "reused"]:
    collect("main", base / sub)
for group in sorted((follow / "training").iterdir()):
    if group.is_dir():
        collect(group.name, group)
for folder in sorted(early.iterdir()):
    collect("early", folder)
for folder in [Path("runs/llama-20261122-202528-711272"), Path("runs/llama-beta-lr0.002")]:
    collect("original", folder)
collect("original-mnist", Path("runs/mnist-20261122-202446-318387"))
print(Counter(x["campaign"] for x in data))
with (dest / "sweep-runs.csv").open("w", newline="") as fp:
    w = csv.DictWriter(fp, lineterminator="\n", fieldnames=data[0].keys())
    w.writeheader()
    w.writerows(data)

covered = set()


def get(group, **kwargs):
    a = [
        x
        for x in data
        if x["campaign"] == group and all(x[k] == v for k, v in kwargs.items())
    ]
    return sorted(a, key=lambda x: x["seed"])


def field(a, k):
    covered.update(x["path"] for x in a)
    return [x[k] for x in a]


def unique(a, k):
    (v,) = set(field(a, k))
    return v


def sci(n):
    mantissa, exponent = f"{n:.4e}".split("e")
    return mantissa.rstrip("0").rstrip(".") + "e" + str(int(exponent))


def beta(v):
    return "---" if not v else sci(v) if v < 0.01 else f"{v:g}"


def val(nums, digits=4):
    if len(nums) == 1:
        return f"{nums[0]:.{digits}f}"
    return rf"${mean(nums):.{digits}f}\pm{stdev(nums):.{digits}f}$"


def ce(a, k="best_loss"):
    assert len(a) == len(set(field(a, "seed")))
    return val(field(a, k))


def groupby(a, key):
    return [[x for x in a if key(x) == v] for v in sorted({key(x) for x in a})]


def mainrow(task, method, r):
    a = get("main", task=task, method=method, initial_lr=r)
    assert field(a, "seed") == [1, 2, 3]
    return a


tex = []


def page(title, desc):
    tex.extend([r"\clearpage", r"\subsection{" + title + "}", desc])


def table(caption, head, rows, gap=4, sz="small"):
    tex.extend(
        [
            r"\begin{table}[!ht]\centering",
            r"\caption{" + caption + "}",
            chr(92) + sz,
            r"\setlength{\tabcolsep}{" + str(gap) + "pt}",
            r"\begin{tabular}{l" + "r" * (len(head) - 1) + r"}\toprule",
            " & ".join(head) + r"\\\midrule",
        ]
    )
    for row in rows:
        if row is None:
            tex.append(r"\midrule")
        else:
            assert len(row) == len(head)
            tex.append(" & ".join(map(str, row)) + r" \\")
    tex.extend([r"\bottomrule\end{tabular}", r"\end{table}"])


tex.extend(
    [
        r"\clearpage\section{Numerical sweep results}\label{sec:numbers}",
        r"""We report cross-entropy on reference answers. Best loss is the minimum over post-update validation checks for a single run. Final loss is measured at the last update. We average these quantities separately across training seeds and report sample standard deviations. A single value indicates one run. We exclude retries, smoke tests and timing probes. Reused training runs can appear in more than one comparison.""",
    ]
)
for key, title in [("best_loss", "Best"), ("final_loss", "Final")]:
    rows = []
    for method, grid in [
        ("Fixed", "fine_fixed_rates"),
        ("HD", "hd_rates"),
        ("Cosine", "cosine_peaks"),
    ]:
        if rows:
            rows.append(None)
        for lr in design[grid]:
            rows.append(
                [method, sci(lr)] + [ce(mainrow(t, method, lr), key) for t in tasks]
            )
    table(
        title
        + r" validation loss for all 20 configurations on each task, seeds 1--3. LR denotes the constant rate, HD start ($\beta=0.75$), or cosine peak.",
        ["Rule", "LR"] + [t.upper() for t in tasks],
        rows,
        3,
        "footnotesize",
    )
assert len(covered) == 240

page(
    "Selection and test scores by seed",
    r"""Each entry lists the validation-selected learning rate and update, validation loss and test accuracy (\%) for the indicated training seed. HD rates are initial values. The three-peak cosine search uses a retrospective subset. Repeated entries share one checkpoint and evaluation.""",
)
with (dest / "search-by-seed.csv").open() as fp:
    selected = list(csv.DictReader(fp))
assert len(selected) == 60
for pair in [tasks[:2], tasks[2:]]:
    rows = []
    for t in pair:
        if rows:
            rows.append(None)
        for method, label in [
            ("fine_fixed", "Fixed (7)"),
            ("coarse_fixed", "Fixed (3)"),
            ("coarse_hd", "HD (3)"),
            ("cosine3", "Cosine (3)"),
            ("cosine", "Cosine (9)"),
        ]:
            group = [x for x in selected if x["task"] == t and x["method"] == method]
            assert [int(x["seed"]) for x in group] == [1, 2, 3]
            for x in group:
                v = mainrow(t, label.split()[0], float(x["rate"]))[int(x["seed"]) - 1]
                assert v["best_step"] == int(x["step"]) and v["best_loss"] == float(
                    x["loss"]
                )
            rows.append(
                [t.upper(), label]
                + [sci(float(x["rate"])) + " / " + x["step"] for x in group]
            )
            rows.append(
                ["", "Loss / acc."]
                + [
                    f"{float(x['loss']):.4f} / {float(x['accuracy']):.2f}"
                    for x in group
                ]
            )
    table(
        "Selected checkpoints and full-test scores on "
        + pair[0].upper()
        + " and "
        + pair[1].upper()
        + ".",
        ["Task", "Search", "Seed 1", "Seed 2", "Seed 3"],
        rows,
        6,
        "footnotesize",
    )

page(
    "Low starts, restarts and sensitivity",
    r"""We measured the terminal rate after the full horizon, including updates after the selected checkpoint. Each restart used the terminal rate from the matching seed with an HD start of 1.25e-4. Each row summarizes three seeds except the RACE confirmation, which uses five new seeds.""",
)
rows = []
for t in tasks:
    if rows:
        rows.append(None)
    for r in design["hd_rates"][:2]:
        a = mainrow(t, "HD", r)
        rows.append(
            [t.upper(), sci(r)] + list(map(sci, field(a, "final_lr"))) + [ce(a)]
        )
table(
    r"Low-start HD ($\beta=0.75$). The three seed columns show final learning rates.",
    ["Task", "Start", "Seed 1", "Seed 2", "Seed 3", "Best loss"],
    rows,
)
rows = []
for t in tasks:
    a = get("restart", task=t)
    assert field(a, "initial_lr") == field(mainrow(t, "HD", 0.000125), "final_lr")
    rows.append(
        [t.upper()]
        + [f"{v:.4f}" for v in field(a, "best_loss")]
        + [ce(a), ce(a, "final_loss")]
    )
table(
    "Constant restarts from the original model weights. Seed columns give best validation losses.",
    ["Task", "Seed 1", "Seed 2", "Seed 3", "Best loss", "Final loss"],
    rows,
)
q = json.loads((follow / "paired-results.json").read_text())["observations"]
rows = []
for b in [0, 0.1, 0.5, 0.75]:
    a = (
        mainrow("mmlu", "Fixed" if b == 0 else "HD", 0.000125)
        if b in (0, 0.75)
        else get("mmlu-beta", beta=b)
    )
    u = [
        q[
            f"mmlu-control/seed-{s}"
            if b == 0
            else f"donor/mmlu/seed-{s}"
            if b == 0.75
            else f"mmlu-beta/seed-{s}/beta-{b}"
        ]
        for s in [1, 2, 3]
    ]
    assert field(a, "best_loss") == [r["validation"] for r in u]
    rows.append(
        [
            a[0]["method"],
            beta(b),
            sci(mean(field(a, "final_lr"))),
            ce(a),
            ce(a, "final_loss"),
            val([v["accuracy"] for v in u], 2),
        ]
    )
table(
    "MMLU sensitivity at 1.25e-4. Final LR is the mean across seeds.",
    ["Rule", r"$\beta$", "Final LR", "Best loss", "Final loss", r"Acc. (\%)"],
    rows,
)
rows = []
for group in groupby(get("race-confirm"), lambda x: (x["initial_lr"], x["method"])):
    assert field(group, "seed") == [4, 5, 6, 7, 8]
    u = [q[f"race-confirm/seed-{v['seed']}/{v['name']}"] for v in group]
    assert field(group, "best_loss") == [r["validation"] for r in u]
    rows.append(
        [
            group[0]["method"],
            sci(group[0]["initial_lr"]),
            ce(group),
            ce(group, "final_loss"),
            val([v["accuracy"] for v in u], 2),
        ]
    )
table(
    r"RACE on seeds 4--8. The HD control uses $\beta=0.75$.",
    ["Rule", "LR", "Best loss", "Final loss", r"Acc. (\%)"],
    rows,
)

page(
    "Earlier GSM8K comparisons across three seeds",
    r"""The following runs used 120 updates, validation every two updates and seeds 1--3. Additive denotes additive HD and HD denotes multiplicative HD. Warmup lasted 12 updates. In the restart rows, the LR column gives the mean of the three seed-specific rates.""",
)
rows = []
order = ["Fixed", "Additive", "HD", "Linear", "Cosine", "Cosine + warmup"]
for g in groupby(
    get("core120") + get("training"),
    lambda x: (order.index(x["method"]), x["initial_lr"], x["beta"]),
):
    if g[0]["name"].startswith("learn"):
        continue
    rows.append(
        [
            g[0]["method"],
            sci(unique(g, "initial_lr")),
            beta(unique(g, "beta")),
            ce(g),
            ce(g, "final_loss"),
        ]
    )
table(
    "Fixed rates, additive steps, multiplicative steps and schedules.",
    ["Rule", "LR", r"$\beta$", "Best loss", "Final loss"],
    rows,
    5,
)
rows = []
for n, method in [
    ("learn20-constant", "20 / fixed"),
    ("learn20-cosine", "20 / cosine"),
    ("learn120-cosine", "120 / cosine"),
]:
    g = get("training", name=n)
    rows.append([method, sci(mean(field(g, "initial_lr"))), ce(g), ce(g, "final_loss")])
prov = json.loads(
    next(early.glob("*followup*/core-endpoint-provenance.json")).read_text()
)
for policy, label in [
    ("beta75", r"Fixed, $\beta=0.75$"),
    ("best_dev", "Fixed, best validation"),
    ("best_final", "Fixed, best final"),
]:
    g = [
        next(
            x
            for x in get("core-endpoints", seed=int(seed))
            if x["path"].endswith(d[policy]["path"])
        )
        for seed, d in prov.items()
    ]
    rows.append([label, sci(mean(field(g, "initial_lr"))), ce(g), ce(g, "final_loss")])
table(
    r"Restarts from HD at 2e-3. The first three rows use the indicated update of the $\beta=0.75$ run. The last three hold the terminal rate constant, choosing the donor by a specified $\beta$, minimum validation loss or final validation loss. Some policies reuse a donor.",
    ["Donor / schedule", "Mean LR", "Best loss", "Final loss"],
    rows,
    5,
)

page(
    "Original GSM8K sweep and replication",
    r"""The original sweep and its replication used training seed 0, 120 updates and validation every 10 updates. They are separate executions of the same settings. Their difference does not estimate variation across seeds.""",
)
rows = []
for x in sorted(
    get("original"),
    key=lambda x: (order.index(x["method"]), x["beta"], x["initial_lr"]),
):
    fam = {k: x[k] for k in ["method", "beta", "initial_lr"]}
    a, b = get("original", **fam), get("paper120", **fam)
    rows.append(
        [
            x["method"],
            sci(x["initial_lr"]),
            beta(x["beta"]),
            ce(a),
            ce(a, "final_loss"),
            ce(b),
            ce(b, "final_loss"),
        ]
    )
table(
    "GSM8K validation loss. The first pair of columns gives the original best and final loss, and the second pair gives the replication.",
    ["Rule", "LR", r"$\beta$", "Best", "Final", "Rep. best", "Rep. final"],
    rows,
)
rows = []
for opt in ["adam", "adamw"]:
    for suffix, rule in [
        ("", "Fixed"),
        ("-hd", "Additive"),
        ("-hdm", "Multiplicative"),
    ]:
        a, b = [
            get(group, method=opt + suffix) for group in ("original-mnist", "mnist")
        ]
        assert unique(a, "beta") == unique(b, "beta")
        rows.append(
            [
                "Adam" if opt == "adam" else "AdamW",
                rule,
                beta(unique(a, "beta")),
                ce(a, "final_loss"),
                ce(b, "final_loss"),
            ]
        )
table(
    r"MNIST test cross-entropy at epoch 100. Both executions used seed 1 and a starting rate of 1e-3. The official test split was monitored for this reproduction.",
    ["Optimizer", "Rule", r"$\beta$", "Original", "Replication"],
    rows,
    6,
)
rows = []
for x in get("fine-discovery", task="gsm8k", updates=120):
    rows.append([sci(x["initial_lr"]), ce([x]), ce([x], "final_loss")])
table(
    "Additional fixed GSM8K controls at 120 updates, seed 0.",
    ["LR", "Best loss", "Final loss"],
    rows,
    8,
)

page(
    "Earlier four-task grid and fixed controls",
    r"""All rows in this section use seed 0, 250 updates, and validation every two updates. These runs predate the lower starting rates in the main experiment. In particular the GSM8K horizon here differs from the main 120-update horizon.""",
)
rows = []
for x in sorted(
    get("full250", task="gsm8k"),
    key=lambda x: (order.index(x["method"]), x["beta"], x["initial_lr"]),
):
    if x["name"] in ("paper-control", "learned-endpoint"):
        continue
    rows.append(
        [x["method"], sci(x["initial_lr"]), beta(x["beta"])]
        + [ce(get("full250", task=t, name=x["name"])) for t in tasks]
    )
table(
    r"Best validation loss for the five starting rates and the additional $\beta$ sweep at 2e-3.",
    ["Rule", "LR", r"$\beta$"] + [t.upper() for t in tasks],
    rows,
    5,
)
rows = []
for t in tasks:
    g = [
        x
        for x in get("fine-discovery", task=t, updates=250) + get("full250", task=t)
        if x["name"] in ["learned-endpoint", "winning-beta-endpoint", "paper-control"]
        or (x["campaign"] == "fine-discovery" and x["method"] == "Fixed")
    ]
    if rows:
        rows.append(None)
    # Put two fixed-rate settings on each line.
    cells = [
        [sci(x["initial_lr"]), ce([x]), ce([x], "final_loss")]
        for x in sorted(g, key=lambda x: x["initial_lr"])
    ]
    if len(cells) % 2:
        cells.append(["---"] * 3)
    for i in range(0, len(cells), 2):
        rows.append([t.upper()] + cells[i] + cells[i + 1])
table(
    "Additional constant rates from the fine grid and learned endpoints. Read each group of three columns as a separate configuration. Rates are rounded to five significant digits.",
    ["Task", "LR", "Best", "Final", "LR", "Best", "Final"],
    rows,
    4,
)

page(
    "Earlier task comparisons and short pilots",
    r"""These experiments used different training horizons. The short pilots informed the starting grids and are excluded from the main search costs. All losses in this section use the validation split.""",
)
rows = []
for t in tasks[1:]:
    if rows:
        rows.append(None)
    for name in ["fixed-selected", "hd-selected", "cosine-0.002", "matched-endpoint"]:
        a = get(
            "cross-endpoints" if name == "matched-endpoint" else "cross250",
            task=t,
            name=name,
        )
        rows.append(
            [
                t.upper(),
                "Restart" if name == "matched-endpoint" else a[0]["method"],
                sci(mean(field(a, "initial_lr"))),
                beta(unique(a, "beta")),
                ce(a),
                ce(a, "final_loss"),
            ]
        )
table(
    "Earlier 250-update comparisons, seeds 1--3. Each restart held its matching HD endpoint constant. LR is the mean rate across seeds for those rows.",
    ["Task", "Rule", "LR", r"$\beta$", "Best loss", "Final loss"],
    rows,
)
rows = []
for campaign in ["paired20", "pilot24", "short40"]:
    if rows:
        rows.append(None)
    for x in sorted(
        get(campaign), key=lambda x: (x["task"], x["method"], x["initial_lr"])
    ):
        rows.append(
            [
                x["task"].upper(),
                x["updates"],
                x["method"],
                sci(x["initial_lr"]),
                beta(x["beta"]),
                ce([x]),
                ce([x], "final_loss"),
            ]
        )
table(
    "Short pilots with seed 0. We measured loss every four updates in the 24-update pilot and every five updates in the other two pilots.",
    ["Task", "Updates", "Rule", "LR", r"$\beta$", "Best", "Final"],
    rows,
    5,
)
missing = {x["path"] for x in data} - covered
assert not missing, missing
print("Training records represented:", len(covered))
appendix = Path(os.environ.get("MUON_FIGURES", "reports/paper-reproduction/figures")).parent / "sweep-appendix.tex"
appendix.parent.mkdir(parents=True, exist_ok=True)
appendix.write_text("\n".join(tex) + "\n")
