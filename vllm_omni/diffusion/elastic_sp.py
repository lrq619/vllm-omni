"""Elastic Ulysses sequence parallelism for a live diffusion worker group.

The SPOTLIGHT paper (arXiv:2606.19004, section 4.4) changes the SP degree of a
rollout engine without restarting it:

* the scheduler stays resident; only the affected GPU workers are killed or
  launched, and the communication groups are rebuilt around the new rank set;
* a newly launched worker copies weights from a co-located peer over NVLink
  instead of loading them from storage.

This module holds the worker-side pieces. A surviving worker keeps its
pipeline in GPU memory and re-targets it at the new degree:
``reshape_worker`` removes the SP hooks, rebuilds the process groups, rebuilds
each attention layer's parallel strategy and re-applies the hooks. A joining
worker builds the pipeline without reading the checkpoint
(``ELASTIC_PEER_WEIGHT_LOAD_ATTR``) and receives every parameter and buffer
from rank 0 through ``broadcast_pipeline_weights``.

Only pure Ulysses SP (no ring, CFG, TP, PP, DP or HSDP) is supported.
"""

from __future__ import annotations

import hashlib
import os
import time
import uuid
from multiprocessing.util import get_temp_dir
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from vllm.config import set_current_vllm_config
from vllm.logger import init_logger

from vllm_omni.diffusion.forward_context import set_forward_context

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig

logger = init_logger(__name__)

# Set on the od_config of a joining worker: build the pipeline but skip reading
# weights from storage, because rank 0 broadcasts them right after startup.
ELASTIC_PEER_WEIGHT_LOAD_ATTR = "_elastic_peer_weight_load"
ELASTIC_RECONFIGURE_MSG = "elastic_reconfigure"
ELASTIC_ACK_MSG = "elastic_ack"
_BROADCAST_BUCKET_BYTES = 256 * 1024 * 1024


def new_rendezvous() -> str:
    """Local MP workers share the parent's private, auto-cleaned temp dir.

    Never reserve a TCP port by probing then closing it: a concurrent engine
    can acquire it before the survivor has torn down its previous world.
    """
    return f"file://{get_temp_dir()}/elastic-{uuid.uuid4().hex}"


def check_elastic_supported(od_config: OmniDiffusionConfig) -> None:
    pc = od_config.parallel_config
    others = {
        "ring_degree": pc.ring_degree,
        "allgather_degree": pc.allgather_degree,
        "cfg_parallel_size": pc.cfg_parallel_size,
        "tensor_parallel_size": pc.tensor_parallel_size,
        "pipeline_parallel_size": pc.pipeline_parallel_size,
        "data_parallel_size": pc.data_parallel_size or 1,
    }
    bad = {k: v for k, v in others.items() if v != 1}
    if bad or pc.use_hsdp:
        raise ValueError(f"Elastic SP supports pure Ulysses SP only; got {bad}, use_hsdp={pc.use_hsdp}")
    # The copy-engine transport's torch symmetric-memory rendezvous hangs on a
    # survivor whose process groups were rebuilt in place; NCCL does not.
    if pc.ulysses_a2a_backend != "nccl":
        raise ValueError(f"Elastic SP requires ulysses_a2a_backend='nccl', got {pc.ulysses_a2a_backend!r}")


def set_ulysses_degree(od_config: OmniDiffusionConfig, degree: int) -> None:
    """Point an od_config (and every object sharing it) at a new Ulysses degree."""
    pc = od_config.parallel_config
    pc.ulysses_degree = degree
    pc.sequence_parallel_size = degree
    pc.world_size = degree
    pc.data_parallel_size = 1
    od_config.num_gpus = degree


def _dit_modules(pipeline: torch.nn.Module) -> list[torch.nn.Module]:
    attrs = getattr(pipeline, "_dit_modules", None) or ("transformer", "transformer_2", "dit", "unet")
    return [m for m in (getattr(pipeline, a, None) for a in attrs) if m is not None]


def remove_sp_hooks(pipeline: torch.nn.Module) -> int:
    from vllm_omni.diffusion.distributed.sp_plan import get_sp_plan_from_model
    from vllm_omni.diffusion.hooks.sequence_parallel import remove_sequence_parallel

    removed = 0
    for transformer in _dit_modules(pipeline):
        plan = get_sp_plan_from_model(transformer)
        if plan is not None:
            remove_sequence_parallel(transformer, plan)
            removed += 1
    return removed


def rebuild_attention_strategies(pipeline: torch.nn.Module) -> int:
    """Rebuild each attention layer's parallel strategy against the current groups.

    Layers capture the SP group when constructed, so after the groups are
    rebuilt their strategies must be rebuilt as well. The caller must hold a
    forward context carrying the updated od_config.
    """
    from vllm_omni.diffusion.attention.layer import Attention
    from vllm_omni.diffusion.attention.parallel.factory import build_parallel_attention_strategy

    count = 0
    for module in pipeline.modules():
        if not isinstance(module, Attention):
            continue
        explicit_cross = getattr(module, "_explicit_cross_contract", False)
        module.parallel_strategy = build_parallel_attention_strategy(
            scatter_idx=module.scatter_idx,
            gather_idx=module.gather_idx,
            use_sync=module.use_sync,
            causal=module.causal,
            cross_parallel_layout=module.cross_parallel_layout if explicit_cross else None,
        )
        count += 1
    return count


def _reset_cached_topology(model_runner: Any) -> None:
    """Drop parallel-topology snapshots that hold the destroyed group coordinators.

    OmniKVTransferManager builds ``_topo_config`` (world/SP/CFG coordinators)
    once on first use; it is rebuilt lazily from the new groups.
    """
    for value in vars(model_runner).values():
        if hasattr(value, "_topo_config"):
            value._topo_config = None


def _reinit_distributed(worker: Any, world_size: int, rank: int, rendezvous: str, pg_name_offset: int) -> None:
    from vllm_omni.diffusion.distributed.parallel_state import (
        ELASTIC_PG_NAME_OFFSET_ENV,
        destroy_distributed_env,
        init_distributed_environment,
        initialize_model_parallel,
    )

    destroy_distributed_env()
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ[ELASTIC_PG_NAME_OFFSET_ENV] = str(pg_name_offset)
    worker.rank = rank
    init_distributed_environment(
        world_size=world_size, rank=rank, distributed_init_method=rendezvous, local_rank=worker.local_rank
    )
    pc = worker.od_config.parallel_config
    initialize_model_parallel(
        data_parallel_size=1,
        cfg_parallel_size=1,
        sequence_parallel_size=pc.sequence_parallel_size,
        ulysses_degree=pc.ulysses_degree,
        ring_degree=1,
        allgather_degree=1,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
    )


def _reuse_ulysses_communicator() -> None:
    from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

    # In pure Ulysses the attention exchange and the output gather have
    # identical rank order. Avoid lazy NCCL startup on the first live gather.
    sp = get_sp_group()
    if sp.ulysses_group is not sp.device_group:
        if dist.get_process_group_ranks(sp.ulysses_group) != dist.get_process_group_ranks(sp.device_group):
            raise RuntimeError("Elastic SP group rank order mismatch")
        dist.destroy_process_group(sp.ulysses_group)
        sp.ulysses_group = sp.device_group


def reshape_worker(
    worker: Any, world_size: int, rank: int, rendezvous: str, pg_name_offset: int, *, prepared_grow: bool = False
) -> dict[str, float]:
    """Re-target a live worker's pipeline at a new Ulysses degree, in place."""
    from vllm_omni.diffusion.registry import _apply_sequence_parallel_if_enabled

    od_config = worker.od_config
    pipeline = worker.model_runner.pipeline
    timings: dict[str, float] = {}
    t = time.perf_counter()
    torch.accelerator.synchronize()
    with (
        set_forward_context(vllm_config=worker.vllm_config, omni_diffusion_config=od_config),
        set_current_vllm_config(worker.vllm_config),
    ):
        remove_sp_hooks(pipeline)
        set_ulysses_degree(od_config, world_size)
        t1 = time.perf_counter()
        timings["unhook_s"] = t1 - t
        _reinit_distributed(worker, world_size, rank, rendezvous, pg_name_offset)
        # Only the prepared path runs reshape on both sides. A synchronous
        # joiner builds its attention strategies directly in the final group.
        if prepared_grow:
            _reuse_ulysses_communicator()
        t2 = time.perf_counter()
        timings["rebuild_groups_s"] = t2 - t1
        rebuild_attention_strategies(pipeline)
        _apply_sequence_parallel_if_enabled(pipeline, od_config)
        _reset_cached_topology(worker.model_runner)
        # Compiled regions captured the old groups and strategies.
        torch._dynamo.reset()
        timings["rehook_s"] = time.perf_counter() - t2
    return timings


def _named_tensors(pipeline: torch.nn.Module) -> list[tuple[str, torch.Tensor]]:
    tensors: dict[str, torch.Tensor] = {}
    seen: set[int] = set()
    for name, tensor in [*pipeline.named_parameters(), *pipeline.named_buffers()]:
        if id(tensor) in seen:
            continue
        seen.add(id(tensor))
        # torch.compile wrappers add an _orig_mod level on one rank only.
        tensors[name.replace("._orig_mod", "")] = tensor.data
    return sorted(tensors.items())


def broadcast_pipeline_weights(pipeline: torch.nn.Module, src: int = 0) -> dict[str, float]:
    """Broadcast parameters over the same NCCL communicator used for attention."""
    from vllm_omni.diffusion.distributed.parallel_state import get_sp_group, get_world_group

    world = get_world_group()
    named = _named_tensors(pipeline)
    meta = [n for n, t in named if t.is_meta]
    if meta:
        raise RuntimeError(f"Pipeline still has meta tensors, cannot receive weights: {meta[:5]}")
    gpu = [(n, t) for n, t in named if t.device.type != "cpu"]
    cpu = [(n, t) for n, t in named if t.device.type == "cpu"]

    # Both ranks must agree on the exact tensor list before the bulk copy.
    sig = hashlib.sha256("|".join(f"{n}:{tuple(t.shape)}:{t.dtype}" for n, t in named).encode()).hexdigest()
    sigs = [None] * world.world_size
    dist.all_gather_object(sigs, sig, group=world.cpu_group)
    if len(set(sigs)) != 1:
        raise RuntimeError(f"Pipeline tensor layout differs across ranks: {sigs}")

    torch.accelerator.synchronize()
    t0 = time.perf_counter()
    # Pure Ulysses spans the world. Reusing its group avoids starting and
    # tearing down a second NCCL communicator solely for this transfer.
    sp = get_sp_group()
    if sp.ulysses_world_size != world.world_size:
        raise RuntimeError("Elastic weight broadcast requires a world-wide Ulysses group")
    dist._broadcast_coalesced(sp.ulysses_group, [t for _, t in gpu], _BROADCAST_BUCKET_BYTES, src)
    for _, t in cpu:
        dist.broadcast(t, src=src, group=world.cpu_group)
    torch.accelerator.synchronize()
    seconds = time.perf_counter() - t0
    nbytes = sum(t.numel() * t.element_size() for _, t in named)
    logger.info(
        "Elastic SP: broadcast %d tensors (%.2f GiB) from rank %d in %.3f s (%.1f GB/s)",
        len(named),
        nbytes / 2**30,
        src,
        seconds,
        nbytes / seconds / 1e9,
    )
    return {"weight_broadcast_s": seconds, "weight_bytes": float(nbytes)}
