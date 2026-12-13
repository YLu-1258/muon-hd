"""Paired starts, update-20 diagnostics and Figures 2–3 for the final manuscript."""

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator


def check_scores(audit):
    for filename in ("final-answer-v2.1.csv", "additive-v2.1.csv"):
        with (audit / filename).open() as f:
            for row in csv.DictReader(f):
                p = Path(row["file"])
                if p.parts[0] == "runs":
                    root = Path("results")
                    if p.parts[1].startswith("llama-review-"):
                        root = root / "llama-20261207/campaigns"
                    p = root / p.relative_to("runs")
                if hashlib.sha256(p.read_bytes()).hexdigest() != row["sha256"]:
                    raise ValueError(f"Saved predictions changed: {p}")


def local_grid(grid, lr):
    """Retrospective search. Round on the log scale and keep three distinct rates."""
    center = min(range(len(grid)), key=lambda i: abs(math.log2(grid[i] / lr)))
    center = min(max(1, center), len(grid) - 2)
    return grid[center - 1 : center + 2]


def hit(run, ref):
    return next(
        (x["update_seconds"] for x in run[2::2] if x["validation_loss"] <= 1.05 * ref),
        None,
    )


def compare(out, base, design, run, best):
    starts, grid = design["hd_rates"], design["fine_fixed_rates"]
    rows, curves = [], {}
    for t in design["tasks"]:
        for s in design["seeds"]:
            fixed = {r: best(run(t, s, "fixed", r))["validation_loss"] for r in grid}
            winner = min(grid, key=fixed.get)
            ref = fixed[winner]
            fingerprints = set()
            for method, rates in [
                ("fixed", grid),
                ("hd", starts),
                ("cosine", design["cosine_peaks"]),
            ]:
                for rate in rates:
                    (p,) = [
                        p
                        for part in ("training", "reused")
                        if (
                            p := base
                            / part
                            / t
                            / f"seed-{s}"
                            / f"{method}-{rate:g}"
                            / "sampling.json"
                        ).is_file()
                    ]
                    fingerprints.add(json.loads(p.read_text())["position_sha256"])
            if len(fingerprints) != 1 or not all(fingerprints):
                raise ValueError(f"Unmatched minibatch sequence for {t}, seed {s}")
            for r in starts:
                h, f, c = [run(t, s, m, r) for m in ("hd", "fixed", "cosine")]
                curves[t, s, r] = h[2::2]
                lr20 = h[20]["rates"]["global"]
                candidates = local_grid(grid, lr20)
                neighbor = r * 2 if lr20 > r else r / 2
                rows.append(
                    dict(
                        task=t,
                        seed=s,
                        start=r,
                        reference=ref,
                        winner=winner,
                        lr20=lr20,
                        end=h[-1]["rates"]["global"],
                        best_hd=best(h)["validation_loss"],
                        best_fixed=fixed[r],
                        best_cosine=best(c)["validation_loss"],
                        final_hd=h[-1]["validation_loss"],
                        final_fixed=f[-1]["validation_loss"],
                        hd_hours=h[-1]["update_seconds"] / 3600,
                        fixed_hours=f[-1]["update_seconds"] / 3600,
                        prefix_seconds=h[20]["update_seconds"],
                        first_hd=hit(h, ref),
                        first_fixed=hit(f, ref),
                        next_fixed=fixed[neighbor],
                        toward_center=fixed[r * 2 if r < 0.00025 else r / 2],
                        grid_low=candidates[0],
                        grid_mid=candidates[1],
                        grid_high=candidates[2],
                        local_loss=min(fixed[a] for a in candidates),
                        distance=max(r / winner, winner / r),
                    )
                )
    with (out.parent / "matched-pairs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    groups = {
        "all": rows,
        "low": [x for x in rows if x["start"] in starts[:2]],
        "extremes": [x for x in rows if x["start"] in (starts[0], starts[-1])],
        "interior": [x for x in rows if x["start"] in starts[1:3]],
        "at_winner": [x for x in rows if x["distance"] == 1],
        "within_factor_two": [x for x in rows if x["distance"] <= 2],
        "factor_four_or_more": [x for x in rows if x["distance"] >= 4],
    }
    for k, vals in [("task", design["tasks"]), ("start", starts)]:
        for value in vals:
            groups[str(value)] = [x for x in rows if x[k] == value]
    summary = {}
    table = []
    for name, g in groups.items():
        d = [x for x in g if x["start"] != x["winner"]]

        def agreement(k):
            return sum((x[k] - x["start"]) * (x["winner"] - x["start"]) > 0 for x in d)

        def hours(k):
            return sum(x[k + "_hours"] for x in g)

        v = dict(
            n=len(g),
            non_ties=len(d),
            agree_20=agreement("lr20"),
            agree_last=agreement("end"),
            best_wins=sum(x["best_hd"] < x["best_fixed"] for x in g),
            hd_wins_vs_cosine=sum(x["best_hd"] < x["best_cosine"] for x in g),
            last_wins=sum(x["final_hd"] < x["final_fixed"] for x in g),
            hd_5=sum(x["first_hd"] is not None for x in g),
            fixed_5=sum(x["first_fixed"] is not None for x in g),
            neighbor_wins=sum(x["next_fixed"] < x["best_fixed"] for x in g),
            center_wins=sum(x["toward_center"] < x["best_fixed"] for x in g),
            local_matches=sum(x["local_loss"] == x["reference"] for x in g),
            local_beats_hd=sum(x["local_loss"] < x["best_hd"] for x in g),
            sweep_wins=sum(x["reference"] < x["best_hd"] for x in g),
            gap_pct={
                m: mean(100 * (x["best_" + m] / x["reference"] - 1) for x in g)
                for m in ("fixed", "hd", "cosine")
            },
            hd_hours=hours("hd"),
            fixed_hours=hours("fixed"),
            overhead_pct=100 * (hours("hd") / hours("fixed") - 1),
            prefix_minutes=mean(x["prefix_seconds"] for x in g) / 60,
        )
        summary[name] = v
        if name in [str(r) for r in starts] + ["all"]:
            table.append(
                [name]
                + [f"{v[k]}/{len(d)}" for k in ("agree_20", "agree_last")]
                + [
                    f"{v[k]}/{len(g)}"
                    for k in ("best_wins", "last_wins", "hd_5", "fixed_5")
                ]
            )
    low = [x for x in groups["low"] if x["first_hd"] and x["first_fixed"]]
    summary["low"].update(
        both=len(low),
        earlier=sum(x["first_hd"] < x["first_fixed"] for x in low),
        median_saved_pct=median(
            100 * (1 - x["first_hd"] / x["first_fixed"]) for x in low
        ),
    )
    (out.parent / "matched-summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    with (out.parent / "matched-table.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "start",
                "direction_20",
                "direction_end",
                "best_wins",
                "final_wins",
                "HD_5pct",
                "fixed_5pct",
            ]
        )
        w.writerows(table[1:] + table[:1])
    figures(out, design, curves, rows)


def figures(dst, design, curves, data):
    starts = design["hd_rates"]
    tasks = design["tasks"]
    colors = ["#226699", "#008568", "#a76205", "#b63748"]
    names = ["6.25e-5", "1.25e-4", "5e-4", "2e-3"]
    with plt.rc_context():
        plt.rcdefaults()
        plt.rcParams.update(
            {
                "font.family": "DejaVu Sans",
                "font.size": 9,
                "pdf.fonttype": 42,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.edgecolor": "#a3adb5",
                "xtick.color": "#293540",
                "ytick.color": "#293540",
                "axes.labelcolor": "#293540",
                "xtick.major.size": 2,
                "ytick.major.size": 2,
            }
        )
        fig, axs = plt.subplots(1, 4, figsize=(7.25, 2.25), sharey=True)
        fig.subplots_adjust(
            left=0.111, right=0.975, bottom=0.245, top=0.735, wspace=0.17
        )
        for ax, t in zip(axs, tasks):
            ax.set_title(t.upper(), fontsize=10, weight="bold", pad=5)
            ax.set_yscale("log", base=2)
            ax.set_ylim(0.000048, 0.00265)
            ax.set_yticks(starts, names)
            ax.yaxis.set_minor_locator(NullLocator())
            n = design["training_budget"][t]
            ax.set_xlim(0, n)
            ax.set_xticks([0, n // 2, n])
            ax.axvline(20, ls=":", lw=1, color="#787f85")
            for w in sorted(set(a["winner"] for a in data if a["task"] == t)):
                ax.axhline(w, color="#464d53", ls=(0, (3, 2)), lw=1, zorder=1)
            for r, c, name in zip(starts, colors, names):
                seq = [curves[t, i, r] for i in design["seeds"]]
                steps = [0] + [v["step"] for v in seq[0]]
                lr = [[v["rates"]["global"] for v in triple] for triple in zip(*seq)]
                ax.fill_between(
                    steps,
                    [r] + list(map(min, lr)),
                    [r] + list(map(max, lr)),
                    color=c,
                    alpha=0.18,
                    lw=0,
                )
                ax.plot(steps, [r] + list(map(mean, lr)), lw=1.55, color=c, label=name)
        axs[0].set_ylabel("Learning rate")
        fig.text(0.54, 0.02, "Optimizer update", ha="center")
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(
            h + [Line2D([], [], color="#464d53", ls="--", lw=1)],
            l + ["Best fixed rates"],
            loc="upper center",
            frameon=False,
            ncol=5,
            columnspacing=1.25,
            bbox_to_anchor=(0.53, 1.025),
        )
        fig.savefig(dst / "hd-trajectories.pdf")
        plt.close(fig)

        fig, axs = plt.subplots(1, 2, figsize=(7.25, 2.48), sharey=True, sharex=True)
        fig.subplots_adjust(left=0.115, right=0.98, bottom=0.27, top=0.74, wspace=0.1)
        for ax, metric, title in zip(
            axs, ["best", "final"], ["Best validation loss", "Final validation loss"]
        ):
            ax.set_title(title, fontsize=10, weight="bold", pad=5)
            ax.set_xlim(-21, 21)
            ax.set_xticks([-20, -10, 0, 10, 20])
            ax.set_ylim(3.55, -0.55)
            ax.set_yticks(range(4), names)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#e2e5e7", lw=0.65)
            ax.axvline(0, color="#4a535b", lw=1)
            for i, t in enumerate(tasks):
                for j, r in enumerate(starts):
                    g = [a for a in data if a["task"] == t and a["start"] == r]
                    gaps = [
                        100 * (a[metric + "_hd"] / a[metric + "_fixed"] - 1) for a in g
                    ]
                    ax.scatter(
                        gaps,
                        [j + (i - 1.5) * 0.177] * 3,
                        s=15,
                        alpha=0.84,
                        edgecolors="white",
                        lw=0.35,
                        marker=["o", "s", "^", "D"][i],
                        color=colors[i],
                        label=t.upper() if j == 0 else None,
                    )
        axs[0].set_ylabel("Starting rate")
        fig.legend(
            *axs[0].get_legend_handles_labels(),
            loc="upper center",
            frameon=False,
            ncol=4,
            handletextpad=0.1,
            columnspacing=1.6,
            bbox_to_anchor=(0.54, 1.01),
        )
        fig.text(0.54, 0.054, "Change from fixed rate (%)", ha="center")
        fig.text(0.11, 0.054, "← Lower with HD", ha="left", color="#354b60", fontsize=8)
        fig.text(
            0.98,
            0.054,
            "Lower with fixed rate →",
            ha="right",
            color="#354b60",
            fontsize=8,
        )
        fig.savefig(dst / "hd-matched.pdf")
        plt.close(fig)
