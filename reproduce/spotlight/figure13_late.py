# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Figure 13: four real SP groups and optional simulated reserved consumers."""

import argparse
import json
import multiprocessing as mp
import os
import random
import tempfile
import threading
import time
from collections import deque
from multiprocessing.managers import BaseManager
from pathlib import Path
from types import SimpleNamespace

from figure13 import schedule_grow


class Queue:
    """One lease per worker; only its owner can publish a retry or completion."""

    def __init__(self):
        self.lock = threading.Lock()

    def reset(self, count):
        with self.lock:
            self.pending = deque((i, 0, None, 0) for i in range(count))
            self.active = {}
            self.done = set()
            self.count = count
            self.last = None

    def pull(self, slot):
        with self.lock:
            assert slot not in self.active
            if self.pending:
                task = self.pending.popleft()
                self.active[slot] = task
                return task
            return None if self.active else False

    def finish(self, slot, task, retry_steps=None):
        with self.lock:
            assert self.active[slot] == task
            idx, begin, _, attempt = task
            assert idx not in self.done
            if retry_steps is None:
                self.done.add(idx)
                self.last = time.monotonic()
            else:
                assert retry_steps == 0 or begin < retry_steps < 20
                self.pending.appendleft((idx, retry_steps, slot, attempt + 1))
            del self.active[slot]

    def elapsed(self, start):
        with self.lock:
            assert not self.active and not self.pending and self.done == set(range(self.count))
            return self.last - start


class Manager(BaseManager):
    pass


Manager.register("Queue", Queue)


class TmpfsStore:
    def __init__(self, root, control):
        self.root = root
        self.local = control / "latent.pt"

    def publish(self, idx, attempt):
        self.local.replace(self.root / f"{idx}-{attempt}.pt")

    def consume(self, idx, attempt, mock):
        path = self.root / f"{idx}-{attempt}.pt"
        if mock:
            if not path.read_bytes():
                raise ValueError("Empty checkpoint")
            path.unlink()
        else:
            path.replace(self.local)


def worker(slot, args, root, queue, barrier, clock):
    folder = args.out / str(slot)
    folder.mkdir()
    with (folder / "worker.log").open("w") as log:
        for fd in (1, 2):
            os.dup2(log.fileno(), fd)
    control = root / str(slot)
    control.mkdir()
    store = TmpfsStore(root, control)
    mock = slot >= 4
    events = (folder / "events.jsonl").open("w", buffering=1)

    def emit(kind, **data):
        print(json.dumps(dict(kind=kind, clock=time.monotonic(), **data), default=str), file=events)

    def generate(idx, due=None, migrate=False, begin=0):
        bench.PROMPT = prompts[idx // 16]
        (control / "command").write_text(json.dumps([due, migrate, bool(begin), idx]))
        return bench.generate(engine, params, 1000 + idx)[1]

    engine = None
    try:
        if not mock:
            os.environ["FIG13_CONTROL"] = str(control)
            os.environ["CUDA_VISIBLE_DEVICES"] = ("0,1", "2,3", "5,4", "6,7")[slot]
            import elastic_sp_bench as bench

            params = SimpleNamespace(size=1280, steps=20)
            prompts = random.Random(0).sample(args.prompts.read_text().splitlines(), 32)
            engine = bench.make_engine(str(args.model.resolve()), 2, True, "nccl")
            engine.executor.preload_elastic_worker()
            until = time.monotonic() + args.warmup_seconds
            for _ in range(3):
                generate(slot)
            while time.monotonic() < until:
                generate(slot)
            if slot == 0:
                generate(0, time.monotonic(), True)
                assert json.loads((control / "hit").read_text())["steps"] == 1
                (control / "hit").unlink()
                store.publish(0, 1)
        barrier.wait()
        if slot == 1:
            ref = bench.to_numpy(generate(0))
            store.consume(0, 1, False)
            diff = abs(bench.to_numpy(generate(0, begin=1)) - ref)
            check = dict(source=0, target=1, steps=1, max_abs=float(diff.max()), mean_abs=float(diff.mean()))
            (args.out / "check.json").write_text(json.dumps(check))
            assert diff.max() == 0, check
        barrier.wait()

        for reserved in args.reserved:
            for label in args.cases:
                barrier.wait()
                start, base = clock[:]
                n = int(label[1:])
                schedule = deque(start + base * i / (n + 1) for i in range(1, n + 1))
                migrate = label.startswith("m")
                case = f"r{reserved}_{label}"
                pending = None
                emit("start", case=case, start=start, schedule=list(schedule))
                time.sleep(max(0, start - time.monotonic()))
                while slot < 4 + reserved:
                    if pending is not None and pending.done():
                        emit("grow", detail=pending.result())
                        pending = None
                        engine.executor.preload_elastic_worker()
                    task = queue.pull(slot)
                    if task is False:
                        break
                    if task is None:
                        time.sleep(0.02)
                        continue
                    idx, begin, source, attempt = task
                    meta = dict(idx=idx, begin=begin, source=source, attempt=attempt)
                    emit("pull", **meta)
                    if begin:
                        store.consume(idx, attempt, mock)
                    if mock:
                        time.sleep(args.service * (20 - begin) / 20)
                    else:
                        due = schedule[0] if schedule and pending is None else None
                        generate(idx, due, migrate, begin)
                    hit = control / "hit"
                    if hit.exists():
                        info = json.loads(hit.read_text())
                        hit.unlink()
                        recovery = schedule.popleft() + 5
                        if migrate:
                            store.publish(idx, attempt + 1)
                        queue.finish(slot, task, info["steps"] if migrate else 0)
                        emit("interrupt", **meta, **info)
                        detail = engine.elastic_reconfigure_async(1).result()
                        pending = schedule_grow(engine, recovery)
                        emit("shrink", detail=detail)
                    else:
                        queue.finish(slot, task)
                        emit("complete", **meta)
                if pending is not None:
                    emit("grow", detail=pending.result())
                    engine.executor.preload_elastic_worker()
                assert mock or not schedule
                emit("end", case=case)
                barrier.wait()
    except BaseException:
        barrier.abort()
        raise
    finally:
        restore = control / "restore.jsonl"
        if restore.exists():
            (folder / restore.name).write_bytes(restore.read_bytes())
        if engine is not None:
            engine.close()
        events.close()


def run(args):
    args.out.mkdir()
    ctx = mp.get_context("spawn")
    slots = 4 + max(args.reserved)
    barrier = ctx.Barrier(slots + 1, timeout=1800)
    clock = ctx.Array("d", 2)
    with Manager(ctx=ctx) as manager, tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        queue = manager.Queue()
        workers = [ctx.Process(target=worker, args=(s, args, Path(tmp), queue, barrier, clock)) for s in range(slots)]
        for proc in workers:
            proc.start()
        try:
            barrier.wait()
            barrier.wait()
            print("Cross-worker check:", (args.out / "check.json").read_text(), flush=True)
            for reserved in args.reserved:
                base = 0
                for label in args.cases:
                    queue.reset(512)
                    clock[:] = [time.monotonic() + 0.5, base]
                    barrier.wait()
                    barrier.wait()
                    elapsed = queue.elapsed(clock[0])
                    if label == "n0":
                        base = elapsed
                    case = f"r{reserved}_{label}"
                    (args.out / (case + ".time")).write_text(str(elapsed))
                    print(case, elapsed, flush=True)
        finally:
            for proc in workers:
                proc.join(30)
                if proc.is_alive():
                    proc.terminate()
                    proc.join()
        assert all(p.exitcode == 0 for p in workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("Qwen-Image"))
    parser.add_argument("--prompts", type=Path, default=Path("train.txt"))
    parser.add_argument("--warmup-seconds", type=float, default=180)
    parser.add_argument("--reserved", nargs="+", type=int, default=[4, 2, 0])
    parser.add_argument("--service", type=float, default=4.6)
    parser.add_argument("--cases", nargs="+", default="n0 n1 n2 n4 n8 m1 m2 m4 m8".split())
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    if options.cases[0] != "n0" or min(options.reserved) < 0 or options.service <= 0:
        parser.error("Require n0 first, nonnegative reserved count and positive service time")
    run(options)
