"""Rollout (Qwen-Image T2I) + OCR reward (Qwen3-VL) pipeline probe.

Rollout requests are issued to the vllm-omni T2I server at a fixed
concurrency. Each finished image is sent to the Qwen3-VL OpenAI server for
OCR scoring asynchronously, so reward scoring overlaps with later rollouts,
the same way the SPOTLIGHT paper runs reward as an async service.

The reward follows verl-omni's compute_score_ocr (vlm_as_a_judge.py): the image
goes first in the message, then the OCR instruction. The score is
1 - min(lev, len(gt)) / len(gt), computed after whitespace is stripped and
the text is lower-cased, where gt is the text between the first pair of
double quotes in the prompt.

Example:
    python reproduce/spotlight/rollout_with_reward.py \
        --prompts /mnt/network_drive/lrq/data/flow_grpo_ocr/train.txt \
        --num-prompts 16 --steps 20 --mode pipelined
"""

import argparse
import asyncio
import json
import random
import re
import statistics
import time
from pathlib import Path

import aiohttp

OCR_PROMPT = "Please output only the text content from the image without any additional descriptions or formatting."


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def ocr_score(text: str | None, ground_truth: str) -> float:
    if text is None:
        return 0.0
    gt = re.sub(r"\s+", "", ground_truth).lower()
    text = re.sub(r"\s+", "", text).lower()
    if not gt:
        return 1.0 if not text else 0.0
    dist = 0 if gt in text else levenshtein(text, gt)
    return 1 - min(dist, len(gt)) / len(gt)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def stats(xs):
    if not xs:
        return {}
    return {
        "n": len(xs),
        "mean": round(statistics.mean(xs), 3),
        "p50": round(pct(xs, 0.5), 3),
        "p90": round(pct(xs, 0.9), 3),
        "min": round(min(xs), 3),
        "max": round(max(xs), 3),
    }


async def rollout_one(session, args, prompt, seed):
    body = {
        "model": args.t2i_model,
        "prompt": prompt,
        "size": args.size,
        "num_inference_steps": args.steps,
        "seed": seed,
        "n": 1,
        "response_format": "b64_json",
    }
    if args.cfg is not None:
        body["true_cfg_scale"] = args.cfg
        body["negative_prompt"] = " "
    t0 = time.perf_counter()
    async with session.post(args.t2i_url, json=body) as r:
        r.raise_for_status()
        data = await r.json()
    return data["data"][0]["b64_json"], t0, time.perf_counter()


async def reward_one(session, args, b64_png):
    body = {
        "model": args.rm_model,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
                    {"type": "text", "text": OCR_PROMPT},
                ],
            },
        ],
        "temperature": 0.7,
        "top_p": 0.8,
        "max_tokens": 256,
    }
    t0 = time.perf_counter()
    async with session.post(args.rm_url, json=body) as r:
        r.raise_for_status()
        data = await r.json()
    return data["choices"][0]["message"]["content"], t0, time.perf_counter()


async def run(args):
    lines = [ln.strip() for ln in Path(args.prompts).read_text().splitlines() if ln.count('"') >= 2]
    rng = random.Random(args.sample_seed)
    prompts = rng.sample(lines, args.num_prompts)
    jobs = [
        (p, args.base_seed + i * args.samples_per_prompt + k)
        for i, p in enumerate(prompts)
        for k in range(args.samples_per_prompt)
    ]

    timeout = aiohttp.ClientTimeout(total=3600)
    records = []
    async with aiohttp.ClientSession(timeout=timeout) as session:
        # Warm up both servers (compile, CUDA graphs) outside the measurement.
        for _ in range(args.warmup):
            b64, _, _ = await rollout_one(session, args, prompts[0], 0)
            if args.mode != "rollout_only":
                await reward_one(session, args, b64)

        sem = asyncio.Semaphore(args.concurrency)
        reward_tasks = []
        t_start = time.perf_counter()

        async def score(rec, b64):
            text, r0, r1 = await reward_one(session, args, b64)
            gt = rec["prompt"].split('"')[1]
            rec.update(
                reward_start=r0 - t_start,
                reward_end=r1 - t_start,
                reward_latency=r1 - r0,
                ocr_text=text,
                ground_truth=gt,
                score=ocr_score(text, gt),
            )

        async def one(idx, prompt, seed):
            async with sem:
                b64, g0, g1 = await rollout_one(session, args, prompt, seed)
            rec = {
                "idx": idx,
                "prompt": prompt,
                "seed": seed,
                "gen_start": g0 - t_start,
                "gen_end": g1 - t_start,
                "gen_latency": g1 - g0,
            }
            records.append(rec)
            if args.mode == "pipelined":
                reward_tasks.append(asyncio.create_task(score(rec, b64)))
            elif args.mode == "sequential":
                await score(rec, b64)
            if args.save_dir:
                import base64

                Path(args.save_dir).mkdir(parents=True, exist_ok=True)
                (Path(args.save_dir) / f"{idx:03d}.png").write_bytes(base64.b64decode(b64))

        if args.mode == "sequential":
            for i, (p, s) in enumerate(jobs):
                await one(i, p, s)
        else:
            await asyncio.gather(*(one(i, p, s) for i, (p, s) in enumerate(jobs)))
        t_rollout_done = time.perf_counter() - t_start
        await asyncio.gather(*reward_tasks)
        t_all_done = time.perf_counter() - t_start

    records.sort(key=lambda r: r["idx"])
    # A rollout counts as overlapped if any reward call ran during it.
    for r in records:
        r["overlapped"] = any(
            o.get("reward_start") is not None and o["reward_start"] < r["gen_end"] and o["reward_end"] > r["gen_start"]
            for o in records
        )
    gen = [r["gen_latency"] for r in records]
    summary = {
        "mode": args.mode,
        "size": args.size,
        "steps": args.steps,
        "cfg": args.cfg,
        "concurrency": args.concurrency,
        "num_requests": len(records),
        "rollout_phase_s": round(t_rollout_done, 2),
        "total_with_reward_tail_s": round(t_all_done, 2),
        "gen_latency": stats(gen),
        "gen_latency_overlapped": stats([r["gen_latency"] for r in records if r["overlapped"]]),
        "gen_latency_not_overlapped": stats([r["gen_latency"] for r in records if not r["overlapped"]]),
        "reward_latency": stats([r["reward_latency"] for r in records if "reward_latency" in r]),
        "score": stats([r["score"] for r in records if "score" in r]),
    }
    print(json.dumps(summary, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"summary": summary, "records": records}, indent=1, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompts", required=True)
    p.add_argument("--num-prompts", type=int, default=16)
    p.add_argument("--samples-per-prompt", type=int, default=1)
    p.add_argument("--sample-seed", type=int, default=0)
    p.add_argument("--base-seed", type=int, default=1000)
    p.add_argument("--t2i-url", default="http://localhost:8091/v1/images/generations")
    p.add_argument("--t2i-model", default="Qwen/Qwen-Image")
    p.add_argument("--rm-url", default="http://localhost:8092/v1/chat/completions")
    p.add_argument("--rm-model", default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--size", default="1280x1280")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--cfg", type=float, default=None)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--mode", choices=["rollout_only", "pipelined", "sequential"], default="pipelined")
    p.add_argument("--save-dir", default=None)
    p.add_argument("--out", default=None)
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
