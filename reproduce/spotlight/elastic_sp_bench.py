"""Measure elastic SP reconfiguration overhead on Qwen-Image (SPOTLIGHT section 4.4).

The engine starts at SP=2 on two GPUs. GPU 1 is then revoked (SP 2->1) and
added back (SP 1->2) while the engine and its scheduler stay up. For each
transition the script records the reconfigure breakdown, the first request
after it (which includes the torch.compile recompile) and steady-state
latency. Afterwards it times a full engine restart at the same degrees as the
naive baseline (RLBoost-style).

Example:
    CUDA_VISIBLE_DEVICES=0,1 python reproduce/spotlight/elastic_sp_bench.py \
        --model /mnt/vdb/hf_model/Qwen-Image --out /mnt/vdb/lrq/logs/spotlight/elastic
"""

import argparse
import json
import time
import uuid
from pathlib import Path

import numpy as np

PROMPT = 'A close-up of a medicine bottle with a clear, red warning label that reads "Take With Food"'


def make_engine(model: str, sp: int, enforce_eager: bool, a2a_backend: str = "auto"):
    from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
    from vllm_omni.diffusion.diffusion_engine import DiffusionEngine

    od = OmniDiffusionConfig.from_kwargs(
        model=model,
        parallel_config=DiffusionParallelConfig(ulysses_degree=sp, ulysses_a2a_backend=a2a_backend),
        distributed_executor_backend="mp",
        enforce_eager=enforce_eager,
    )
    od.enrich_config()
    return DiffusionEngine.make_engine(od)


def generate(engine, args, seed: int):
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    req = OmniDiffusionRequest(
        prompt={"prompt": PROMPT},
        sampling_params=OmniDiffusionSamplingParams(
            height=args.size, width=args.size, num_inference_steps=args.steps, seed=seed
        ),
        request_id=f"bench-{uuid.uuid4().hex[:8]}",
    )
    t0 = time.perf_counter()
    out = engine.add_req_and_wait_for_response(req)
    dt = time.perf_counter() - t0
    if out.error:
        raise RuntimeError(out.error)
    return dt, out


def to_numpy(out) -> np.ndarray:
    import torch

    img = out.output
    if isinstance(img, list):
        img = img[0]
    if isinstance(img, torch.Tensor):
        return img.float().cpu().numpy()
    return np.asarray(img, dtype=np.float32)


def phase(engine, args, label: str, log: list, ref=None):
    """First request after a change, then steady-state requests."""
    first, out = generate(engine, args, seed=42)
    lat = [generate(engine, args, seed=100 + i)[0] for i in range(args.runs)]
    rec = {
        "phase": label,
        "first_request_s": round(first, 3),
        "steady_mean_s": round(float(np.mean(lat)), 3),
        "steady": [round(x, 3) for x in lat],
    }
    img = to_numpy(out)
    if ref is not None:
        rec["max_abs_diff_vs_ref"] = float(np.abs(img - ref).max())
        rec["mean_abs_diff_vs_ref"] = float(np.abs(img - ref).mean())
    print(json.dumps(rec), flush=True)
    log.append(rec)
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--size", type=int, default=1280)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--cycles", type=int, default=2)
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--a2a-backend", default="nccl", help="Ulysses all-to-all: nccl, copy_engine or auto")
    p.add_argument("--skip-restart-baseline", action="store_true")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log: list = []

    t0 = time.perf_counter()
    engine = make_engine(args.model, 2, args.enforce_eager, args.a2a_backend)
    log.append({"phase": "cold_start_sp2", "engine_start_s": round(time.perf_counter() - t0, 2)})
    print(json.dumps(log[-1]), flush=True)
    ref2 = phase(engine, args, "sp2_initial", log)

    for cycle in range(args.cycles):
        for new_sp in (1, 2):
            t = time.perf_counter()
            timings = engine.executor.elastic_reconfigure(new_sp)
            wall = time.perf_counter() - t
            rec = {"phase": f"reconfigure_c{cycle}_to_sp{new_sp}", "wall_s": round(wall, 3), "timings": timings}
            print(json.dumps(rec, default=float), flush=True)
            log.append(rec)
            img = phase(engine, args, f"sp{new_sp}_after_c{cycle}", log, ref=ref2)
            if cycle == 0 and new_sp == 1:
                np.save(out_dir / "img_sp1.npy", img)

    engine.close()
    if not args.skip_restart_baseline:
        for sp in (1, 2):
            t = time.perf_counter()
            engine = make_engine(args.model, sp, args.enforce_eager, args.a2a_backend)
            rec = {"phase": f"naive_restart_sp{sp}", "engine_start_s": round(time.perf_counter() - t, 2)}
            print(json.dumps(rec), flush=True)
            log.append(rec)
            phase(engine, args, f"sp{sp}_after_restart", log, ref=ref2)
            engine.close()

    (out_dir / "results.json").write_text(json.dumps(log, indent=1, default=float))


if __name__ == "__main__":
    main()
