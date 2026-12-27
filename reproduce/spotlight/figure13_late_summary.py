# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Validate leases, handoffs and restore logs before plotting Figure 13."""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def read_events(root):
    cases = defaultdict(list)
    for path in sorted(root.glob("*/events.jsonl")):
        slot = int(path.parent.name)
        restored = Counter()
        for line in path.read_text().splitlines():
            event = json.loads(line)
            if event["kind"] == "start":
                case = event["case"]
            if event["kind"] == "pull" and slot < 4 and event["begin"]:
                restored[event["idx"], event["begin"]] += 1
            cases[case].append(dict(slot=slot, **event))
        if slot == 1:
            restored[0, 1] += 1  # preflight
        if restored:
            records = [json.loads(line) for line in path.with_name("restore.jsonl").read_text().splitlines()]
            actual = Counter((idx, begin) for idx, begin, _ in records)
            # Each active rank loads the same checkpoint.
            assert actual.keys() == restored.keys()
            assert all(count <= actual[key] <= 2 * count for key, count in restored.items())
    return cases


def summarize(root, case, events):
    capacity, mode = case.split("_")
    reserved = int(capacity[1:])
    n = int(mode[1:])
    migration = mode.startswith("m")
    wall = float((root / (case + ".time")).read_text())
    by_kind = defaultdict(list)
    for e in events:
        by_kind[e["kind"]].append(e)
    starts = {e["start"] for e in by_kind["start"]}
    assert len(starts) == 1
    start = starts.pop()
    for kind in ("interrupt", "shrink", "grow"):
        assert Counter(e["slot"] for e in by_kind[kind]) == Counter({s: n for s in range(4)})
    completed = by_kind["complete"]
    assert Counter(e["idx"] for e in completed) == Counter(range(512))
    assert abs(max(e["clock"] for e in completed) - start - wall) < 0.5
    interrupted = {(e["idx"], e["attempt"]): e for e in by_kind["interrupt"]}
    assert len(interrupted) == 4 * n
    pulls = {(e["idx"], e["attempt"]): e for e in by_kind["pull"]}
    assert len(pulls) == len(by_kind["pull"]) == 512 + 4 * n
    routes = Counter()
    steps = 0
    for e in completed + by_kind["interrupt"]:
        idx, attempt = e["idx"], e["attempt"]
        pull = pulls.pop((idx, attempt))
        assert all(pull[k] == e[k] for k in ("slot", "begin", "source"))
        assert e["slot"] < 4 + reserved
        if not attempt:
            assert e["source"] is None and not e["begin"]
            continue
        prev = interrupted[idx, attempt - 1]
        assert e["source"] == prev["slot"]
        assert e["begin"] == (prev["steps"] if migration else 0)
        steps += prev["steps"] - prev["begin"]
        routes["mock" if e["slot"] >= 4 else "same" if e["slot"] == e["source"] else "peer"] += 1
    assert not pulls and sum(routes.values()) == 4 * n
    real = sum(e["slot"] < 4 for e in completed)
    baseline = float((root / (capacity + "_n0.time")).read_text())
    return dict(
        reserved=reserved,
        mode=mode[0],
        n=n,
        wall_s=wall,
        delta_s=wall - baseline,
        normalized_s=1168 + wall - baseline,
        real=real,
        mock=512 - real,
        lost_steps=0 if migration else steps,
        reused_steps=steps if migration else 0,
        same=routes["same"],
        peer=routes["peer"],
        to_mock=routes["mock"],
    )


def report(root):
    import matplotlib.pyplot as plt

    assert json.loads((root / "check.json").read_text())["max_abs"] == 0
    rows = [summarize(root, case, events) for case, events in sorted(read_events(root).items())]
    with (root / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    capacities = sorted({r["reserved"] for r in rows})
    for field, title, name in (
        ("wall_s", "Measured rollout", "rollout"),
        ("normalized_s", "1168 s + measured rollout change (not measured training)", "normalized"),
    ):
        fig, axes = plt.subplots(1, len(capacities), figsize=(5 * len(capacities), 4), squeeze=False)
        for ax, cap in zip(axes[0], capacities):
            group = [r for r in rows if r["reserved"] == cap]
            low = min(r[field] for r in group)
            for mode, color, offset, label in [("n", "#d36936", -0.19, "Restart"), ("m", "#157a88", 0.19, "Resume")]:
                data = sorted([r for r in group if r["mode"] == mode or not r["n"]], key=lambda r: r["n"])
                assert [r["n"] for r in data] == [0, 1, 2, 4, 8]
                slope = sum(r["n"] * r["delta_s"] for r in data) / 85
                bars = ax.bar(
                    [i + offset for i in range(5)],
                    [r[field] for r in data],
                    0.38,
                    color=color,
                    label=f"{label}: {slope:.2f} s/event",
                )
                ax.bar_label(bars, fmt="%.1f", fontsize=8, rotation=90, padding=3)
                if field == "wall_s":
                    print(cap, label, round(slope, 3))
            ax.set_xticks(range(5), [0, 1, 2, 4, 8])
            ax.set_xlabel("Global preemptions")
            ax.set_title(f"4 real + {cap} simulated")
            high = max(r[field] for r in group)
            span = max(high - low, 10)
            ax.set_ylim(low - span * 0.25, high + span * 0.65)
            ax.set_ylabel("Seconds (truncated axis)")
            ax.legend(loc="upper left", fontsize=8, ncol=2)
            ax.spines[["right", "top"]].set_visible(False)
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(root / (name + ".png"), dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
