"""Rebuild the paper tables, plots, and per-seed audit from the saved experiment records.

Run from the repository root with the archived results available. The v2.1
counts are the subset of rescore_v2.py's files.csv for the two final campaigns.
"""

import csv
import json
import os
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scripts import matched_results

base = Path("results/llama-four-task-search-20261209")
follow = Path("results/llama-submission-20261212")
early = Path("results/llama-20261207/campaigns")
out = Path(os.environ.get("MUON_FIGURES", "reports/paper-reproduction/figures"))
out.mkdir(parents=True, exist_ok=True)
audit = Path("results/paper")


matched_results.check_scores(audit)


def read(p):
    return json.loads(p.read_text())


def metrics(p):
    return [json.loads(r) for r in (p / "metrics.jsonl").read_text().splitlines()]


design = read(base / "design.json")
tasks, seeds = design["tasks"], design["seeds"]
ref = read(base / "results.json")
obs = read(follow / "paired-results.json")["observations"]
rescored = {
    r["file"]: r for r in csv.DictReader((audit / "final-answer-v2.1.csv").open())
}
methods = ["fine_fixed", "coarse_fixed", "coarse_hd", "cosine3", "cosine"]
names = ["Fixed (7)", "Fixed (3)", "HD (3)", "Cosine (3)", "Cosine (9)"]
blue, orange, green, violet, grey = (
    "#205591",
    "#c84a0c",
    "#00786b",
    "#794192",
    "#526276",
)
colors = [blue, orange, green, violet, grey]
families = ["fixed", "fixed", "hd", "cosine", "cosine"]
grids = [
    design[k]
    for k in [
        "fine_fixed_rates",
        "coarse_rates",
        "coarse_rates",
        "coarse_rates",
        "cosine_peaks",
    ]
]


@lru_cache(None)
def run(t, s, f, r):
    (p,) = [
        base / a / t / f"seed-{s}" / f"{f}-{r:g}"
        for a in ["training", "reused"]
        if (base / a / t / f"seed-{s}" / f"{f}-{r:g}").is_dir()
    ]
    a = metrics(p)
    config = read(p / "config.json")
    assert (
        config["lr"] == r
        and config["steps"] == len(a) - 1 == design["training_budget"][t]
    )
    assert (
        config["batch_size"] == 128
        and config["eval_every"] == 2
        and config["seed"] == s
    )
    assert config["schedule"] == ("cosine" if f == "cosine" else "constant")
    if f == "hd":
        assert config["beta"] == 0.75 and config["mode"] == "multiplicative"
    ix = read(p / "split.json")["indices"]
    assert [len(ix[k]) for k in ["train", "validation"]] == sizes[t][:2]
    assert [v["step"] for v in a if "validation_loss" in v] == list(range(0, len(a), 2))
    return a


sizes = {
    "gsm8k": [7217, 256, 1319],
    "math": [7120, 251, 5000],
    "mmlu": [99669, 256, 14042],
    "race": [87698, 256, 4934],
}


def acc(p, t):
    a = read(p / "summary.json")
    x = a["tasks"][t]
    assert x["total"] == sizes[t][2]
    correct = x["correct"]
    if t in ("gsm8k", "math"):
        if p.is_relative_to(early):
            p = Path("results") / p.relative_to(early)
        row = rescored[str(Path("runs") / p.relative_to("results") / f"{t}.jsonl")]
        assert int(row["old"]) == correct and int(row["n"]) == x["total"]
        correct = int(row["v2"])
    return 100 * correct / x["total"], x["seconds"] / 3600, a["best_checkpoint"]


def best(a):
    return min(a[2::2], key=lambda x: x["validation_loss"])


records = {}
for t in tasks:
    for s in seeds:
        key = f"{t}/seed-{s}"
        for m, f, grid in zip(methods, families, grids):
            pool = {rate: run(t, s, f, rate) for rate in grid}
            rate = min(pool, key=lambda r: best(pool[r])["validation_loss"])
            winner = best(pool[rate])
            ce = winner["validation_loss"]
            update, logged = [
                sum(a[-1][field] for a in pool.values()) / 3600
                for field in ("update_seconds", "seconds")
            ]
            p = base / "evaluation" / key / f"{f}-{rate:g}"
            if m == "cosine3" and not (p / "summary.json").exists():
                p = follow / "evaluation/coarse-cosine" / key
                if t == "gsm8k":
                    # The seed-2 winner was evaluated in the earlier schedule study.
                    p = (
                        early
                        / f"llama-review-cosine-transfer-20261207/evaluation/seed-{s}/cosine-grid-selected"
                    )
            score, ev, cp = acc(p, t)
            assert cp["step"] == winner["step"] and cp["validation_loss"] == ce
            if m != "cosine3":
                q = ref[key + "/" + m]
                assert q["selected_lr"] == rate and q["best_validation_loss"] == ce
                assert abs(update - q["search_update_gpu_seconds"] / 3600) < 1e-6
            else:
                assert obs["cosine/" + key]["validation"] == ce
            b = records.get((t, s, "fine_fixed"), {"loss": ce, "accuracy": score})
            records[t, s, m] = {
                "task": t,
                "seed": s,
                "method": m,
                "rate": rate,
                "step": winner["step"],
                "loss": ce,
                "accuracy": score,
                "gap": 100 * (ce / b["loss"] - 1),
                "delta": score - b["accuracy"],
                "update": update,
                "logged": logged,
                "evaluation": ev,
            }
with (audit / "search-by-seed.csv").open("w") as fp:
    writer = csv.DictWriter(fp, lineterminator="\n", fieldnames=next(iter(records.values())).keys())
    writer.writeheader()
    writer.writerows(records.values())


def values(t, m, k):
    return np.array([records[t, s, m][k] for s in seeds])


def table(file, alignment, header, lines):
    (out / (file + ".tex")).write_text(
        r"\begin{tabular}{"
        + alignment
        + "}\\toprule\n"
        + header
        + r"\\"
        + "\n\\midrule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )


def stat(v, n, highlight):
    mu = f"{np.mean(v):.{n}f}"
    if highlight:
        mu = r"\mathbf{" + mu + "}"
    return rf"${mu}\pm{np.std(v, ddof=1):.{n}f}$"


cost, quality = [], []
for name, m in zip(names, methods):
    allv = lambda k, m=m: np.concatenate([values(t, m, k) for t in tasks])
    gap = allv("gap")
    hits = [sum(gap <= 1), sum(gap <= 5), sum((gap <= 1) & (allv("delta") >= -1))]
    costs = [sum(allv(k)) for k in ["update", "logged", "evaluation"]]
    cost.append(
        name
        + " & "
        + " & ".join([f"{v:.2f}" for v in costs] + [f"{n}/12" for n in hits])
        + r" \\"
    )
    print(cost[-1], "winning rates", allv("rate") * 1e6)
for k, n in [("loss", 4), ("accuracy", 2)]:
    quality.append(
        r"\multicolumn{5}{l}{\textit{"
        + (
            "Validation cross-entropy (lower is better)"
            if k == "loss"
            else "Test accuracy in percent (higher is better)"
        )
        + r"}}\\[2pt]"
    )
    for name, m in zip(names, methods):
        quality.append(
            name
            + " & "
            + " & ".join(
                stat(
                    values(t, m, k),
                    n,
                    values(t, m, k).mean()
                    == (min if k == "loss" else max)(
                        values(t, other, k).mean() for other in methods
                    ),
                )
                for t in tasks
            )
            + r" \\"
        )
    if k == "loss":
        quality.append(r"\midrule")
table("search-quality", "lrrrr", "Search & GSM8K & MATH & MMLU & RACE", quality)
table(
    "search-cost", "lrrrrrr", r"Search & Updates & Run & Test & 1\% & 5\% & Joint", cost
)


def sci(value, pos=None):
    """Use the paper's compact e notation for unscaled learning rates."""
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.3e}".split("e")
    return f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"


traj = read(base / "low-start-trajectories.json")
closer = []
restart = []
for t in tasks:
    for r in [0.000125, 0.0000625]:
        for s in seeds:
            z = traj[f"{t}/seed-{s}/hd-{r:g}"]
            assert z["initial"] == r and z["moved_closer"]
            a = run(t, s, "hd", r)
            assert a[-1]["rates"]["global"] == z["final"]
            target = records[t, s, "fine_fixed"]["rate"]
            closer.append(abs(np.log(z["final"] / target)) < abs(np.log(r / target)))
    donor = [obs[f"donor/{t}/seed-{s}"] for s in seeds]
    fit = [obs[f"restart/{t}/seed-{s}"] for s in seeds]
    for s, d, h in zip(seeds, donor, fit):
        assert d["final_lr"] == h["start_lr"]
        for arm, p in [
            (d, base / f"evaluation/{t}/seed-{s}/hd-0.000125"),
            (h, follow / f"evaluation/restart/{t}/seed-{s}"),
        ]:
            arm["accuracy"], _, cp = acc(p, t)
            assert cp["validation_loss"] == arm["validation"]
    avg = lambda v, k: np.mean([a[k] for a in v])
    restart.append(
        f"{t.upper()} & {sci(avg(donor, 'final_lr'))} & "
        + " & ".join(
            f"{avg(v, k):.{n}f}"
            for k, n in [("validation", 4), ("accuracy", 2)]
            for v in (donor, fit)
        )
        + f" & {avg(donor, 'update_hours'):.2f} & {avg(donor, 'update_hours') + avg(fit, 'update_hours'):.2f}"
        + r" \\"
    )
print("closer", np.reshape(closer, (4, 2, 3)).sum(axis=2), sum(closer))
table(
    "restart",
    "lrrrrrrr",
    r" & & \multicolumn{2}{c}{Validation loss} & \multicolumn{2}{c}{Accuracy (\%)} & \multicolumn{2}{c}{GPU-hours} \\ \cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8} Task & Final LR & HD & Restart & HD & Restart & HD & Both",
    restart,
)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#91a1af",
        "axes.labelcolor": "#233548",
        "axes.titlecolor": "#132c46",
        "axes.linewidth": 0.7,
        "xtick.color": "#31495a",
        "ytick.color": "#31495a",
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": "#dfe5e9",
        "grid.linewidth": 0.65,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "lines.linewidth": 1.9,
        "lines.solid_capstyle": "round",
        "legend.fontsize": 9.7,
    }
)


def save(fig, name, legend=(), palette=colors, ncol=5, styles=()):
    if legend:
        handles = [
            Line2D([], [], color=c, lw=2.2, ls=styles[i] if styles else "-")
            for i, c in enumerate(palette[: len(legend)])
        ]
        fig.legend(
            handles,
            legend,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=ncol,
            borderaxespad=0,
            columnspacing=1.6,
        )
    fig.savefig(
        out / (name + ".pdf"),
        bbox_inches="tight",
        pad_inches=0.04,
        metadata={"CreationDate": None},
    )
    plt.close(fig)


def grid(rows=1, cols=4, h=1.9):
    return plt.subplots(
        rows, cols, figsize=(8.3, h), layout="constrained", squeeze=False
    )


def line(ax, series, key, c, lo=1, scale=1, ls="-", band=True):
    arr = np.array(
        [
            [
                (r["step"], r["rates"]["global"] if key == "lr" else r[key])
                for r in a
                if r["step"] >= lo and (key == "lr" or key in r)
            ]
            for a in series
        ]
    )
    x = arr[0, :, 0]
    y = arr[:, :, 1] * scale
    mu = y.mean(0)
    if band and len(arr) > 1:
        sd = y.std(0, ddof=1)
        ax.fill_between(x, mu - sd, mu + sd, color=c, alpha=0.13, lw=0)
    ax.plot(x, mu, color=c, ls=ls, lw=1.65)
    ax.set_xlim(lo, x[-1])


# Angle response at a common illustrative learning rate.
fig, axes = grid(cols=2, h=1.7)
for i, ax in enumerate(axes[0]):
    x = np.arange(181)
    ax.axhline(1, color=grey, lw=0.9)
    for factor, c, ls in [(2, orange, "--"), (1, blue, "-")]:
        ax.plot(
            x,
            1 + 0.75 * np.cos(np.deg2rad(x)) * (factor if i == 0 else 1),
            color=c,
            ls=ls,
            lw=1.9 if factor == 1 else 3,
        )
    ax.set(
        title=["Additive", "Multiplicative"][i],
        xticks=[0, 45, 90, 135, 180],
        xlim=(0, 180),
        ylim=(-0.65, 2.65),
        yticks=[0, 1, 2],
        xlabel="Angle (degrees)",
    )
    if i:
        ax.text(94, 1.85, "Both norms", ha="center", color=blue)
    else:
        ax.set_ylabel("New rate")
save(fig, "angle-response", ["Gradient norm 1", "Gradient norm 2"], styles=["-", "--"])

# Each dot is a paired comparison to the seven-rate reference.
fig, axes = grid(h=2.32)
for j, (t, ax) in enumerate(zip(tasks, axes[0])):
    ax.axhspan(-6, 1, color="#e6f3ef")
    ax.axhline(0, color=grey, lw=0.9)
    ax.axhline(1, color=green, lw=1, ls="--")
    for i, m in enumerate(methods[1:]):
        a = values(t, m, "gap")
        ax.scatter(
            i + np.array([-0.16, 0, 0.16]),
            a,
            c=colors[i],
            s=24,
            zorder=4,
            ec="white",
            lw=0.45,
        )
        ax.hlines(a.mean(), i - 0.27, i + 0.27, color=colors[i], lw=2.2, zorder=3)
    ax.set(
        title=t.upper(),
        ylim=(-4.5, 6.6),
        xlim=(-0.5, 3.5),
        xticks=[],
        yticks=[-4, -2, 0, 1, 3, 5],
    )
    if not j:
        ax.set_ylabel("Loss gap (%)")
    else:
        ax.tick_params(labelleft=False)
save(fig, "paired-search", names[1:])
print(
    "gap extremes",
    min(r["gap"] for r in records.values()),
    max(r["gap"] for r in records.values()),
)

# Training and validation at each search's selected rate, including the post-selection tail.
fig, axes = grid(2, h=3.65)
for j, t in enumerate(tasks):
    for i, m in enumerate(methods[1:4]):
        a = [run(t, s, families[i + 1], records[t, s, m]["rate"]) for s in seeds]
        for row, k in enumerate(["train_loss", "validation_loss"]):
            ax = axes[row, j]
            start = 30 if t == "gsm8k" else 20
            line(ax, a, k, colors[i], lo=start, ls=["-", "--", "-."][i], band=False)
            if not row:
                ax.set_title(t.upper())
            ax.set_xticks([30, 60, 90, 120] if t == "gsm8k" else [20, 100, 180, 250])
            if not j:
                ax.set_ylabel(["Training loss", "Validation loss"][row])
save(fig, "training-validation", names[1:4], styles=["-", "--", "-."])

fig, axes = grid(h=1.95)
for j, t in enumerate(tasks):
    ax = axes[0, j]
    for rate in set(values(t, "fine_fixed", "rate")):
        ax.axhline(rate, ls=":", lw=1.7, color=grey)
    for i, r in enumerate([0.0000625, 0.000125]):
        line(ax, [run(t, s, "hd", r) for s in seeds], "lr", colors[i], 0)
    ax.set(
        title=t.upper(),
        ylim=(0, 6.8e-4),
        yticks=[0, 1.25e-4, 2.5e-4, 5e-4, 6.5e-4],
        xticks=[0, 60, 120] if not j else [0, 125, 250],
    )
    if not j:
        ax.set_ylabel("Learning rate")
        ax.yaxis.set_major_formatter(sci)
    else:
        ax.tick_params(labelleft=False)
save(
    fig,
    "low-start",
    ["HD from 6.25e-5", "HD from 1.25e-4", "Selected fixed rates"],
    [blue, orange, grey],
    styles=["-", "-", ":"],
)

# Full sweep, normalized separately for each seed and task.
fig, axes = grid(h=2.15)
for j, t in enumerate(tasks):
    ax = axes[0, j]
    for i in [0, 2, 4]:
        rates = sorted(grids[i])
        a = np.array(
            [
                [
                    100
                    * (
                        best(run(t, s, families[i], r))["validation_loss"]
                        / records[t, s, "fine_fixed"]["loss"]
                        - 1
                    )
                    for r in rates
                ]
                for s in seeds
            ]
        )
        ax.plot(
            np.log2(np.array(rates) / 0.0000625),
            a.mean(0),
            marker=["o", "s", "^"][i // 2],
            ms=4,
            color=colors[i // 2],
            lw=1.45,
        )
    ax.set(
        title=t.upper(),
        xticks=[0, 2, 4, 6],
        xticklabels=["6.25e-5", "2.5e-4", "1e-3", "4e-3"],
    )
    if not j:
        ax.set_ylabel("Loss gap (%)")
    ax.tick_params(axis="x", labelsize=8.4, rotation=25)
save(fig, "sweep", ["Fixed (7)", "HD (3)", "Cosine (9)"])

fig, axes = grid(cols=2, h=2.15)
race = ["fixed-0.000125", "hd-0.000125", "fixed-0.00025", "cosine-0.0005"]
for j, k in enumerate(["validation", "accuracy"]):
    ax = axes[0, j]
    a = np.array(
        [[obs[f"race-confirm/seed-{s}/{f}"][k] for f in race] for s in range(4, 9)]
    )
    dif = a[:, 1, None] - a[:, [0, 2, 3]]
    for i, c in enumerate([blue, violet, green]):
        ax.scatter(
            dif[:, i], 2 - i + np.linspace(-0.15, 0.15, 5), s=24, color=c, alpha=0.7
        )
        ax.scatter(
            dif[:, i].mean(),
            2 - i,
            marker="D",
            s=55,
            color="#10293b",
            ec="white",
            zorder=3,
        )
    ax.axvline(0, color=grey, lw=1, ls="--")
    ax.set(
        yticks=[2, 1, 0],
        yticklabels=["Fixed 1.25e-4", "Fixed 2.5e-4", "Cosine 5e-4"],
        ylim=(-0.5, 2.5),
        title=["Validation loss difference", "Accuracy difference (pp)"][j],
    )
    ax.grid(False)
    ax.grid(axis="x")
    print(k, dif.mean(0), dif.std(0, ddof=1))
save(fig, "race-pairs")

# Historical controls are kept separate from the four-task search.
fig, axes = grid(cols=3, h=1.95)
for i, method in enumerate(
    ["adam", "adam-hd", "adam-hdm", "adamw", "adamw-hd", "adamw-hdm"]
):
    a = metrics(next(Path("runs").glob("mnist-202611*/" + method)))
    c = colors[i % 3]
    ls = "--" if i >= 3 else "-"
    z = [row for row in a if "epoch_train_loss" in row]
    assert len(z) == 100
    for ax, k, title in zip(
        axes[0],
        ["lr", "epoch_train_loss", "validation_loss"],
        ["Learning rate", "Training loss", "Test loss"],
    ):
        ax.plot(
            range(1, 101),
            [r["rates"]["global"] if k == "lr" else r[k] for r in z],
            color=c,
            ls=ls,
            lw=1.5,
        )
        ax.set(title=title, xlim=(1, 100), xticks=[1, 50, 100])
        if k == "lr":
            ax.set_yscale("symlog", linthresh=1e-6)
            ax.yaxis.set_major_formatter(sci)
        else:
            ax.set_yscale("log")
    print(method, z[-1]["validation_loss"])
save(
    fig,
    "mnist",
    ["Fixed", "Additive", "Multiplicative", "Adam", "AdamW"],
    [blue, orange, green, grey, grey],
    styles=["-", "-", "-", "-", "--"],
)

fig, axes = grid(cols=2, h=2.05)
for i, m in enumerate(["fixed", "additive", "multiplicative"]):
    orig = next(Path("runs").glob("llama-202611*"))
    starts = [0.002, 0.006, 0.02, 0.06, 0.2]
    a = [metrics(orig / f"{m}-{r:g}") for r in starts]
    for j, ax in enumerate(axes[0]):
        y = [
            (
                min(r["validation_loss"] for r in b[1:] if "validation_loss" in r)
                if not j
                else b[-1]["validation_loss"]
            )
            for b in a
        ]
        ax.plot(starts, y, marker=["o", "s", "^"][i], color=colors[i])
        ax.set(
            xscale="log",
            yscale="log",
            title=["Best validation loss", "Final validation loss"][j],
            xticks=starts,
            xticklabels=[sci(v) for v in starts],
        )
        ax.minorticks_off()
save(
    fig,
    "initial-grid",
    ["Fixed", r"Additive ($\beta=0.001$)", r"Multiplicative ($\beta=0.02$)"],
)

fig, axes = grid(cols=3, h=1.85)
for i, m in enumerate(["fixed-0.002", "add-1e-06", "add-1e-05"]):
    a = [
        metrics(early / f"llama-review-followup-20261207/core120/seed-{s}" / m)
        for s in seeds
    ]
    for ax, k, title in zip(
        axes[0],
        ["lr", "train_loss", "validation_loss"],
        ["Learning rate", "Training loss", "Validation loss"],
    ):
        line(
            ax,
            a,
            k,
            colors[i],
            lo=10,
            ls=["-", "--", "-."][i],
        )
        ax.set(title=title, xticks=[10, 60, 120])
        if k == "lr":
            ax.yaxis.set_major_formatter(sci)
    print(
        m,
        np.mean(
            [
                min(r["validation_loss"] for r in b[1:] if "validation_loss" in r)
                for b in a
            ]
        ),
        np.mean([b[-1]["validation_loss"] for b in a]),
    )
save(
    fig,
    "additive",
    ["Fixed 2e-3", r"Additive ($\beta=10^{-6}$)", r"Additive ($\beta=10^{-5}$)"],
    styles=["-", "--", "-."],
)

fig, axes = grid(2, h=3.5)
for j, t in enumerate(tasks):
    for i, beta in enumerate([0.1, 0.2, 0.5, 0.75, 0.95]):
        a = metrics(
            early
            / f"llama-reproduction-20261206-experiments/full250/{t}/beta/beta-{beta:g}"
        )
        assert len(a) == 251
        for row, k in enumerate(["validation_loss", "lr"]):
            ax = axes[row, j]
            line(ax, [a], k, colors[i], lo=10)
            ax.set_xticks([10, 125, 250])
            if row:
                ax.yaxis.set_major_formatter(sci)
            if not row:
                ax.set_title(t.upper())
            if not j:
                ax.set_ylabel(["Validation loss", "Learning rate"][row])
save(fig, "beta-pilot", [r"$\beta=$" + str(b) for b in [0.1, 0.2, 0.5, 0.75, 0.95]])

matched_results.compare(out, base, design, run, best)
