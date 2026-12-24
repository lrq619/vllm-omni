"""Sequential latency probe for a running vllm-omni text-to-image server.

Example:
    python reproduce/spotlight/bench_t2i_latency.py --steps 20 --runs 5 --warmup 1
"""

import argparse
import base64
import json
import statistics
import time
from pathlib import Path

import requests

PROMPTS = [
    "A ceramic teapot on a wooden table, soft morning light",
    "A street sign that reads 'SPOTLIGHT' in bold red letters",
    "A red bicycle leaning against a blue wall",
    "Three green apples next to a yellow banana on a white plate",
    "A neon storefront at night with the text 'OPEN 24 HOURS'",
    "A cat sitting on top of a stack of old books",
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8091/v1/images/generations")
    p.add_argument("--model", default="Qwen/Qwen-Image")
    p.add_argument("--size", default="1280x1280")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--cfg", type=float, default=None, help="true_cfg_scale; needs negative prompt")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--tag", default="")
    args = p.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    lat = []
    for i in range(args.warmup + args.runs):
        body = {
            "model": args.model,
            "prompt": PROMPTS[i % len(PROMPTS)],
            "size": args.size,
            "num_inference_steps": args.steps,
            "seed": 1000 + i,
            "n": 1,
        }
        if args.cfg is not None:
            body["true_cfg_scale"] = args.cfg
            body["negative_prompt"] = " "
        t0 = time.perf_counter()
        r = requests.post(args.url, json=body, timeout=1800)
        dt = time.perf_counter() - t0
        r.raise_for_status()
        warm = i < args.warmup
        print(f"{'warmup' if warm else 'run':6s} {i:2d}  {dt:7.2f}s", flush=True)
        if not warm:
            lat.append(dt)
        if out_dir:
            data = r.json()["data"][0]
            if data.get("b64_json"):
                (out_dir / f"{args.tag}img_{i}.png").write_bytes(base64.b64decode(data["b64_json"]))

    summary = {
        "size": args.size,
        "steps": args.steps,
        "cfg": args.cfg,
        "runs": len(lat),
        "mean_s": statistics.mean(lat),
        "median_s": statistics.median(lat),
        "min_s": min(lat),
        "max_s": max(lat),
        "per_step_s": statistics.mean(lat) / args.steps,
    }
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
