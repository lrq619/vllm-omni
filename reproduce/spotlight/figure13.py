# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-node Figure 13 rollout. Run from a disposable repository copy with figure13.patch applied."""

import argparse
import concurrent.futures
import fcntl
import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace


def schedule_grow(engine, recovery):
    future = concurrent.futures.Future()

    def launch():
        try:
            future.set_result(engine.elastic_reconfigure_async(2).result())
        except Exception as exc:
            future.set_exception(exc)

    timer = threading.Timer(max(0, recovery - time.monotonic()), launch)
    timer.daemon = True
    timer.start()
    return future


def run(args):
    import elastic_sp_bench as bench

    out = args.out.resolve()
    slot = args.slot
    control = out / str(slot)
    control.mkdir()
    os.environ["FIG13_CONTROL"] = str(control)
    os.environ["CUDA_VISIBLE_DEVICES"] = "5,4" if slot == 2 else f"{2 * slot},{2 * slot + 1}"
    engine = bench.make_engine(str(args.model.resolve()), 2, True, "nccl")
    prompts = random.Random(0).sample(args.prompts.read_text().splitlines(), args.count)
    params = SimpleNamespace(size=1280, steps=20)
    log = (control / "events.jsonl").open("w", buffering=1)

    def emit(kind, **data):
        log.write(json.dumps(dict(kind=kind, clock=time.monotonic(), **data), default=str) + "\n")

    def barrier(name):
        (control / name).touch()
        deadline = time.monotonic() + 900
        while not all((out / str(j) / name).exists() for j in range(4)):
            if time.monotonic() > deadline:
                raise TimeoutError(name)
            time.sleep(0.05)

    def request(idx):
        bench.PROMPT = prompts[idx // 16]
        return bench.generate(engine, params, 1000 + idx)[0]

    def claim(label):
        with (out / (label + ".queue")).open("a+") as queue:
            fcntl.flock(queue, fcntl.LOCK_EX)
            queue.seek(0)
            idx = len(queue.read())
            queue.write(".")
            queue.flush()
            return idx

    try:
        if args.preload:
            engine.executor.preload_elastic_worker()
        warm_until = time.monotonic() + args.warmup_seconds
        warmups = 0
        while warmups < 3 or time.monotonic() < warm_until:
            emit("warmup", seconds=request(slot))
            warmups += 1
        for label in args.cases.split(","):
            n = int(label[1:])
            migrate = label.startswith("m")
            barrier(label + ".ready")
            start_file = out / (label + ".start")
            if slot == 0:
                tmp = start_file.with_suffix(".tmp")
                tmp.write_text(str(time.monotonic() + 1))
                tmp.rename(start_file)
            while not start_file.exists():
                time.sleep(0.01)
            start = float(start_file.read_text())
            baseline = float((out / "base").read_text()) if n else 0
            schedule = [start + baseline * i / (n + 1) for i in range(1, n + 1)]
            time.sleep(max(0, start - time.monotonic()))
            emit("start", case=label, start=start, schedule=schedule)
            sp = 2
            recovery = None
            pending = None
            idx = claim(label)
            resume = False
            while idx < args.count * 16:
                now = time.monotonic()
                if pending is not None and pending.done():
                    t = pending.result()
                    emit("grow", detail=t, seconds=t["total_s"])
                    pending = None
                    sp = 2
                    if args.preload:
                        engine.executor.preload_elastic_worker()
                if sp == 1 and not args.async_sp and not resume and now >= recovery:
                    t = engine.executor.elastic_reconfigure(2)
                    emit("grow", detail=t, seconds=time.monotonic() - now)
                    sp = 2
                    continue
                due = schedule[0] if schedule and sp == 2 else None
                (control / "command").write_text(json.dumps([due, migrate, resume, idx]))
                seconds = request(idx)
                hit = control / "hit"
                if hit.exists():
                    info = json.loads(hit.read_text())
                    hit.unlink()
                    recovery = schedule.pop(0) + 5
                    emit("interrupt", idx=idx, seconds=seconds, **info)
                    before = time.monotonic()
                    if args.async_sp:
                        t = engine.elastic_reconfigure_async(1).result()
                        pending = schedule_grow(engine, recovery)
                    else:
                        t = engine.executor.elastic_reconfigure(1)
                    emit("shrink", detail=t, seconds=time.monotonic() - before)
                    sp = 1
                    resume = migrate
                else:
                    emit("complete", idx=idx, sp=sp, resumed=resume, seconds=seconds)
                    idx = claim(label)
                    resume = False
            assert not schedule and sp == 2
            elapsed = time.monotonic() - start
            emit("end", case=label, seconds=elapsed)
            (control / (label + ".time")).write_text(str(elapsed))
            barrier(label + ".time")
            if slot == 0:
                wall = max(float((out / str(j) / (label + ".time")).read_text()) for j in range(4))
                if not n:
                    (out / "base").write_text(str(wall))
                print(label, wall, flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--async-sp", action="store_true")
    p.add_argument("--preload", action="store_true")
    p.add_argument("--slot", type=int)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--warmup-seconds", type=float, default=0)
    p.add_argument("--model", type=Path, default=Path("Qwen-Image"))
    p.add_argument("--prompts", type=Path, default=Path("train.txt"))
    p.add_argument("--cases", default="n0,n1,n2,n4,n8,m1,m2,m4,m8")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.slot is not None:
        run(args)
    else:
        args.out.mkdir()
        workers = [
            subprocess.Popen(
                [sys.executable, *sys.argv, "--slot", str(j)],
                stdout=(args.out / f"{j}.log").open("w"),
                stderr=subprocess.STDOUT,
            )
            for j in range(4)
        ]
        while any(w.poll() is None for w in workers):
            if any(w.returncode for w in workers):
                for w in workers:
                    if w.poll() is None:
                        w.terminate()
                sys.exit(1)
            time.sleep(2)
        sys.exit(int(any(w.returncode for w in workers)))
