# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Validate completed Figure 13 cases and plot measured rollout makespans."""

import csv
import json
import sys
from pathlib import Path
from statistics import mean


def read_worker(folder):
    cases = {}
    restores = folder / "restore.jsonl"
    restored = iter(map(json.loads, restores.read_text().splitlines() if restores.exists() else []))
    for line in (folder / "events.jsonl").read_text().splitlines():
        event = json.loads(line)
        kind = event["kind"]
        if kind == "start":
            label = event["case"]
            events = []
        elif kind == "end":
            n = int(label[1:])
            assert label == event["case"]
            assert [e["kind"] for e in events if e["kind"] != "complete"] == ["interrupt", "shrink", "grow"] * n
            completed = [e["idx"] for e in events if e["kind"] == "complete"]
            assert completed == sorted(set(completed))
            assert sum(e.get("resumed", False) for e in events) == (n if label.startswith("m") else 0)
            cases[label] = (event["seconds"], events, completed)
        elif kind != "warmup":
            if kind == "complete" and event["resumed"]:
                idx, step, restore = next(restored)
                assert idx == event["idx"] == events[-2]["idx"] and step == events[-2]["steps"]
                event["restore_s"] = restore
            events.append(event)
    return cases


def summarize(out):
    workers = [read_worker(out / str(i)) for i in range(4)]
    rows = {}
    for label in workers[0]:
        if not all(label in w for w in workers):
            continue
        records = [w[label] for w in workers]
        ids = sorted(idx for r in records for idx in r[2])
        if label == "n0":
            reference = list(range(len(ids)))
        assert ids == reference
        wall, events, _ = max(records, key=lambda r: r[0])
        n = int(label[1:])
        row = dict(case=label, samples=sum(len(r[2]) for r in records), wall_s=wall)
        row["delta_per_event_s"] = (wall - rows["n0"]["wall_s"]) / n if n else 0
        for kind in ("interrupt", "shrink", "grow"):
            row[kind + "_s"] = sum(e["seconds"] for e in events if e["kind"] == kind)
        for key in ("save_s", "restore_s", "steps"):
            row[key] = sum(e.get(key, 0) for e in events)
        for sp in (1, 2):
            times = [e["seconds"] for e in events if e.get("sp") == sp]
            row[f"sp{sp}_mean_s"] = mean(times) if times else 0
        rows[label] = row
    if not rows:
        return
    with (out / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows["n0"])
        writer.writeheader()
        writer.writerows(rows.values())
    for label, row in rows.items():
        print(label, round(row["wall_s"], 2), round(row["delta_per_event_s"], 2))
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for prefix, name, dx, color in [("m", "Latent resume", -0.18, "#2077b4"), ("n", "Recompute", 0.18, "#299d35")]:
        pairs = [
            (i + dx, rows[prefix + str(n)]["wall_s"]) for i, n in enumerate([1, 2, 4, 8]) if prefix + str(n) in rows
        ]
        if pairs:
            bars = ax.bar(*zip(*pairs), width=0.36, label=name, color=color)
            ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.axhline(rows["n0"]["wall_s"], color="0.3", ls="--", label="No preemption")
    ax.set_xticks(range(4), [1, 2, 4, 8])
    ax.set(
        xlabel="Preemption–recovery cycles",
        ylabel="Rollout wall time (s)",
        title="Qwen-Image 20B · OCR · 1280 × 1280 · 8 H100",
    )
    ax.set_ylim(0, max(r["wall_s"] for r in rows.values()) * 1.22)
    ax.legend(ncol=3, loc="upper center")
    fig.savefig(out / "figure13.png", dpi=180)
    plt.close(fig)

    if len(rows) != 9:
        return
    # Display changes relative to the actual no-preemption run, not a
    # synthetic constant added to match the training-iteration intercept.
    baseline = rows["n0"]["wall_s"]
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e8f0")
    ax.spines[["right", "top"]].set_visible(False)
    for prefix, name, dx, color in [("m", "Latent resume", -0.18, "#2077b4"), ("n", "Recompute", 0.18, "#299d35")]:
        counts = [1, 2, 4, 8]
        delta = [rows[prefix + str(n)]["wall_s"] - baseline for n in counts]
        slope = sum(n * d for n, d in zip(counts, delta)) / sum(n * n for n in counts)
        print(f"{prefix}: {baseline:.2f} + {slope:.2f} n")
        bars = ax.bar([i + dx for i in range(4)], delta, width=0.36, label=name, color=color)
        ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.set_xticks(range(4), [1, 2, 4, 8])
    ax.set(
        xlabel="Preemption–recovery cycles",
        ylabel="Extra rollout time (s)",
        title=f"Qwen-Image 20B  ·  8 H100  ·  512 images  ·  baseline {baseline:.2f} s",
    )
    ax.legend(loc="upper left", frameon=False)
    ax.margins(y=0.15)
    fig.savefig(out / "overhead.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
