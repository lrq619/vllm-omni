# vllm-omni 动态 SP（SPOTLIGHT elastic SP）实现与实测

参考论文：SPOTLIGHT: Synergizing Seed Exploration and Spot GPUs for DiT RL Post-Training (arXiv 2606.19004)。

目标：在服务不重启的前提下，在线调整一个 diffusion 实例的 Ulysses SP 度数。缩容对应 spot GPU 被提前通知回收，扩容对应新拿到 GPU。本文记录实现方式、2×H100 上的实测开销和已知限制。

## 1. 用法

```python
engine = DiffusionEngine.make_engine(od_config)   # 以 SP=2、mp 执行器启动
engine.executor.elastic_reconfigure(1)            # 缩容 2→1，返回各阶段耗时 dict
engine.executor.elastic_reconfigure(2)            # 扩容 1→2
```

前置条件：

- 只支持纯 Ulysses SP。ring、cfg、tp、pp、dp 都要是 1，且不开 HSDP。
- 必须设置 `ulysses_a2a_backend="nccl"`，原因见第 5 节。
- 检查在 `check_elastic_supported` 中完成，不满足条件时直接抛 `ValueError`。

切换是同步调用，需要在请求之间进行。目前没有 HTTP 接口，只能离线调用，见下文的 bench 脚本。

## 2. 设计

编号规则：rank `[0, min(old, new))` 是存活 rank，原地重配；多出来的 rank 退役，新增的 rank 由新进程加入。

**缩容（N→M）**

1. executor 通过旧的任务队列（broadcast MessageQueue）下发 `elastic_reconfigure` 消息。消息包含新的 world_size、新 master_port、通信组名偏移和新任务队列的 handle。
2. 退役 rank：同步一次，然后 `destroy_distributed_env()`，回 ack，退出主循环。它的进程在后台线程中回收，不阻塞切换。
3. 存活 rank 执行 `reshape_worker`：
   1. 卸载 SP 钩子。
   2. 修改 od_config 里的并行度。
   3. 销毁并重建 torch.distributed 和 vllm-omni 的各个通信组。
   4. 重建每个 `Attention` 层的 `parallel_strategy`，这些层在构造时捕获了旧的 SP 组。
   5. 重新挂上 SP 钩子。
   6. 清掉缓存的拓扑（`_topo_config`）。
   7. `torch._dynamo.reset()`。
4. 存活 rank 连接新任务队列并回 ack。executor 替换进程表、结果队列、结果线程和 worker 监控线程。

**扩容（M→N）**

1. 存活 rank 同缩容一样执行 reshape，并在新通信组上等待新 rank 加入。
2. executor 为每个新 rank spawn `WorkerProc.worker_main`。传入的 od_config 设置了 `_elastic_peer_weight_load`，loader 据此跳过读 checkpoint，只构建模型结构。
3. 所有 rank 建好通信组后，rank 0 用 `dist._broadcast_coalesced`（256MB 分桶）经 NVLink 把全部参数和 buffer 广播给新 rank。广播前用 `all_gather_object` 校验各 rank 的张量布局签名（sha256）是否一致。
4. 新 rank 发 "ready"，存活 rank 回 ack，executor 更新状态。

**关键细节**

- **通信组名冲突**：`destroy_process_group` 会把 `_world.group_count` 清零，导致新旧组同名。每次切换给 group_count 加 `1000 × generation` 的偏移，通过环境变量 `VLLM_OMNI_ELASTIC_PG_NAME_OFFSET` 传入 `init_distributed_environment`。
- **KV 传输的缓存拓扑**：`OmniKVTransferManager` 缓存了 `_topo_config`，其中持有旧的 world group。不清掉的话，扩容后第一条请求会在 `_broadcast_kv_payload` 中永久卡死。
- **worker 监控线程**：旧的监控线程会把退役进程退出误判为崩溃。现在用 `_monitor_gen` 代数让旧线程自行退出。

## 3. 改动文件

| 文件 | 改动 |
|---|---|
| `vllm_omni/diffusion/elastic_sp.py`（新增） | worker 侧全部逻辑：支持性检查、重配（`reshape_worker`）、attention strategy 重建、权重广播（`broadcast_pipeline_weights`） |
| `vllm_omni/diffusion/executor/multiproc_executor.py` | `elastic_reconfigure()`：编排切换，spawn/回收进程，替换队列和线程；监控线程加代数 |
| `vllm_omni/diffusion/worker/diffusion_worker.py` | 主循环处理重配消息（`_handle_elastic_reconfigure`）；新 rank 启动后先接收权重广播，再报 ready |
| `vllm_omni/diffusion/model_loader/diffusers_loader.py` | 带 peer-load 标记时跳过读 checkpoint |
| `vllm_omni/diffusion/distributed/parallel_state.py` | 通信组名偏移 |
| `reproduce/spotlight/elastic_sp_bench.py`（新增） | 切换开销 benchmark 和正确性对比 |

## 4. 实测结果

**环境**：2× H100 NVL 95GB；torch 2.14.0+cu132；vllm 0.35.0。

**负载**：Qwen-Image (20B)，1280×1280，20 步，不开 CFG，2 轮 shrink/grow。权重已在页缓存中。

**复现命令**：

```bash
python reproduce/spotlight/elastic_sp_bench.py --model /path/to/Qwen-Image \
    --size 1280 --steps 20 --cycles 2 --runs 3 --a2a-backend nccl --out <dir>
```

| 场景 | 切换耗时 | 切换后第一条请求 | 之后稳态单条 |
|---|---|---|---|
| 缩容 SP2→SP1 | **1.65s / 2.06s** | 8.3s（重新编译） | 6.12s |
| 扩容 SP1→SP2 | **26.3s / 26.7s** | 14.0s / 21.6s（重新编译），第二条 5.8s | 3.92s |
| 整个服务重启到 SP1（对照） | 43.96s | 10.1s | 6.04s |
| 整个服务重启到 SP2（对照） | 46.84s | 15.7s | 3.91s |

### 缩容拆解

- worker reshape 0.2–1.1s，几乎全是重建通信组。卸载 SP 钩子约 0.4ms，重新挂上约 9ms。
- 剩下约 1s 是等结果线程退出，线程的出队超时是 1s。

### 扩容拆解（约 26s）

| 阶段 | 耗时 |
|---|---|
| 新进程 spawn 并 import vllm_omni | 约 14s |
| 构建模型结构（跳过读盘，仍分配显存并跑默认初始化） | 约 10.5s |
| NVLink 权重广播 | **52.48 GiB / 1988 个张量，0.40s，约 139 GB/s** |

这段时间里存活 rank 在等新 rank 建通信组，不能接请求，所以扩容期间服务停顿约 26s。

### 正确性

- 扩容回 SP2 后的输出与初始 SP2 逐像素一致（max abs diff 0.0）。
- 缩容后 SP1 的输出与全新启动的 SP1 完全一致。两者相对 SP2 都有正常的 bf16 数值差：max 0.668，mean 0.018。

### 与论文对比

- 缩容：两者都接近瞬时。
- 扩容：这里约 26s，论文约 45s。
- 整个重启：这里 44–47s，论文约 120s。差距主要来自权重加载：这里权重在本地页缓存里，论文是通过 50Gbps 网络远程加载。

## 5. 已知限制

- **不支持 copy-engine all-to-all**：扩容后，两个 rank 都会卡在 `torch.distributed._symmetric_memory.rendezvous` 里（`a2a_permute._get_symm_buffer`）。推测与重建进程组后 torch 内部残留的对称内存状态有关，根因未查明。NCCL 后端在本负载下不慢：SP2 稳态 3.90s，copy-engine 为 4.0s。
- **重新编译**：每次切换都要 `torch._dynamo.reset()`，切换后第一条请求多出约 2s（SP1）或 10–18s（SP2）。
- 只处理有提前通知的优雅抢占，GPU 被直接回收的情况没有处理。
- 没有 HTTP/API 接口，只能通过 `engine.executor.elastic_reconfigure` 离线调用。
- 没有新增单元测试。现有 worker/executor 单测（103 个）通过。

## 6. 后续优化方向

- **预热备用进程 / 两阶段加入**：新进程的启动、import 和构建模型（约 24s）放到后台完成，存活 rank 只在最后建通信组和广播权重时停顿。预计扩容停顿可以降到 1–2s，这个数是估算，未实测。
- **构建模型时跳过参数初始化**：用 meta device 加 `to_empty`，可以省掉大部分 10.5s 的构建时间，反正权重之后会被广播覆盖。
- **缩短缩容时间**：缩短结果线程的出队超时，或改为主动唤醒线程，可以省掉缩容中约 1s 的等待。
- **减少重新编译**：探索在切换后复用编译缓存，或者提前编译好各个 SP 度数的版本。
