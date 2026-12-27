# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Audit and fit three complete runs for each Figure 13 resource configuration."""

import csv
import json
import sys
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
from figure13_late_summary import read_events, summarize
from figure13_summary import read_worker

NS = (0, 1, 2, 4, 8)
TARGET = {"resume4.6": 4.7, "resume6.0": 4.7, "resume7.1": 4.7, "restart": 12.0}
BASE = 1168.0


def series(root, mode, rep):
    if mode.startswith("resume"):
        prefix = "" if mode == "resume4.6" else f"s{mode[6:]}_"
        folder = root / f"{prefix}run{rep}"
        assert json.loads((folder / "check.json").read_text())["max_abs"] == 0
        events = read_events(folder)
        for n in NS:
            case = f"r3_m{n}" if n else "r3_n0"
            row = summarize(folder, case, events[case])
            yield row["wall_s"], row["real"], row["mock"]
    else:
        folder = root / f"restart{rep}"
        workers = [read_worker(folder / str(i)) for i in range(4)]
        for n in NS:
            records = [w[f"n{n}"] for w in workers]
            assert sorted(idx for _, _, ids in records for idx in ids) == list(range(512))
            yield max(wall for wall, _, _ in records), 512, 0


def fit(delta):
    return sum(n * y for n, y in zip(NS, delta)) / sum(n * n for n in NS)


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(root):
    samples, stats, curves = [], [], []
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for ax, (mode, target) in zip(axes.flat, TARGET.items()):
        color = "#2ca02c" if mode == "restart" else "#1f77b4"
        title = "Restart · no reserved" if mode == "restart" else f"Resume · 3 simulated reserved at {mode[6:]} s"
        runs = []
        for rep in range(1, 4):
            data = list(series(root, mode, rep))
            delta = [wall - data[0][0] for wall, _, _ in data]
            runs.append(delta)
            ax.plot(NS, delta, "o-", color=color, alpha=0.24, lw=1, ms=4)
            for n, (wall, real, mock), d in zip(NS, data, delta):
                samples.append(
                    dict(
                        mode=mode,
                        repeat=rep,
                        n=n,
                        wall_s=wall,
                        real=real,
                        mock=mock,
                        delta_s=d,
                        normalized_s=BASE + d,
                        run_slope=fit(delta),
                    )
                )
        slopes = list(map(fit, runs))
        avg = [mean(col) for col in zip(*runs)]
        slope = fit(avg)
        residuals = [d - n * slope for n, d in zip(NS, avg)]
        stats.append(
            dict(
                mode=mode,
                slope=slope,
                slope_sd=stdev(slopes),
                paper_slope=target,
                difference=slope - target,
                mean_curve_rmse=sqrt(sum(x * x for x in residuals) / 4),
            )
        )
        for n, d, err, col in zip(NS, avg, residuals, zip(*runs)):
            curves.append(
                dict(
                    mode=mode,
                    n=n,
                    mean_delta_s=d,
                    sd_s=stdev(col),
                    normalized_s=BASE + d,
                    fitted_s=BASE + n * slope,
                    paper_s=BASE + n * target,
                    residual_s=err,
                )
            )
        ax.plot(NS, [n * target for n in NS], "--", color="#343945", label=f"Paper: {target:.1f} s/event")
        ax.plot(NS, [n * slope for n in NS], color=color, label=f"Fit: {slope:.1f} s/event")
        ax.scatter(NS, avg, color=color, label="Mean of 3 runs", zorder=4)
        ax.set(title=title, xticks=NS, xlabel="Preemptions", ylabel="Rollout change from own baseline (s)")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.17)
        print(mode, slopes, stats[-1])
    fig.suptitle("Figure 13  /  Repeated rollouts vs. paper · different capacity per panel")
    fig.savefig(root / "fits.png", dpi=170)
    write(root / "runs.csv", samples)
    write(root / "fit.csv", stats)
    write(root / "curves.csv", curves)
    # Separate counterfactual, never part of measured times or fits. Coefficients
    # are target-derived, rounded to 0.1 s on the original service-time setting.
    simulated = []
    for mode, extra in (("resume4.6", 0.8), ("restart", 2.0)):
        rows = [r for r in curves if r["mode"] == mode]
        delta = [r["mean_delta_s"] + extra * r["n"] for r in rows]
        for row, d in zip(rows, delta):
            simulated.append(
                dict(
                    mode=mode,
                    n=row["n"],
                    measured_delta_s=row["mean_delta_s"],
                    assumed_s_per_event=extra,
                    simulated_s=BASE + d,
                    simulated_slope=fit(delta),
                )
            )
    write(root / "simulation_only.csv", simulated)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained", sharey=True)
    for ax, rows, title, field in (
        (
            axes[0],
            [r for r in curves if r["mode"] in ("resume6.0", "restart")],
            "Rollout means · 6.0 s mock vs. no mock",
            "normalized_s",
        ),
        (axes[1], simulated, "Simulation only · 4.6 s mock vs. no mock", "simulated_s"),
    ):
        for resume, offset, color, label in (
            (True, -0.18, "#1f77b4", "w/ migration"),
            (False, 0.18, "#2ca02c", "w/o migration"),
        ):
            group = [r for r in rows if r["n"] and r["mode"].startswith("resume") == resume]
            bars = ax.bar([i + offset for i in range(4)], [r[field] for r in group], 0.36, color=color, label=label)
            ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=3)
        ax.set(xticks=range(4), xticklabels=NS[1:], xlabel="Preemptions", ylim=(1150, 1280), title=title)
        ax.legend(frameon=False, loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Normalized seconds (truncated axis)")
    fig.suptitle("1168 s + rollout change · not measured training time")
    fig.savefig(root / "figure13.png", dpi=170)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
