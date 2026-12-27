# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import queue
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
from vllm_omni.diffusion.executor.multiproc_executor import MultiprocDiffusionExecutor

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


def make_engine(degree):
    engine = object.__new__(DiffusionEngine)
    engine.executor = Mock(spec=MultiprocDiffusionExecutor)
    engine.executor.elastic_reconfigure.return_value = {"total_s": 0.1}
    engine.od_config = SimpleNamespace(num_gpus=degree)
    engine.step_execution = False
    engine._cv = threading.Condition()
    engine._elastic_lock = threading.Lock()
    engine._rpc_queue = queue.Queue()
    engine._loop_started = False
    engine._closed = False
    engine.stop_event = threading.Event()
    return engine


def test_preparation_does_not_hold_serving_lock():
    engine = make_engine(1)
    started, ready = threading.Event(), threading.Event()

    def prepare(timeout):
        started.set()
        assert ready.wait(5)
        return standby

    standby = Mock()
    engine.executor.prepare_elastic_grow.side_effect = prepare
    future = engine.elastic_reconfigure_async(2)
    assert started.wait(5)
    assert engine._cv.acquire(timeout=1)
    try:
        ready.set()
        with pytest.raises(RuntimeError, match="already in progress"):
            engine.elastic_reconfigure_async(1)
        engine.executor.elastic_reconfigure.assert_not_called()
    finally:
        engine._cv.release()
    assert future.result(5)["total_s"] == 0.1
    engine.executor.elastic_reconfigure.assert_called_once_with(2, 900.0, standby=standby)
    engine.executor.release_standby.assert_called_once_with(standby)


def test_shrink_only_commits_on_scheduler_thread():
    engine = make_engine(2)
    engine._loop_started = True
    future = engine.elastic_reconfigure_async(1)
    task = engine._rpc_queue.get(timeout=5)
    engine.executor.elastic_reconfigure.assert_not_called()
    engine._run_rpc_task(task)
    assert future.result(5)["elapsed_s"] >= 0
    engine.executor.prepare_elastic_grow.assert_not_called()
    engine.executor.elastic_reconfigure.assert_called_once_with(1, 900.0, standby=None)


def test_failed_prepare_leaves_serving_group_usable():
    engine = make_engine(1)
    engine.executor.prepare_elastic_grow.side_effect = TimeoutError("prepare")
    with pytest.raises(TimeoutError, match="prepare"):
        engine.elastic_reconfigure_async(2).result(5)
    engine.executor.elastic_reconfigure.assert_not_called()
    assert not engine._elastic_lock.locked()
    assert not engine._closed


def test_closed_engine_releases_prepared_rank():
    engine = make_engine(1)
    engine.stop_event.set()
    with pytest.raises(RuntimeError, match="closed"):
        engine.elastic_reconfigure_async(2).result(5)
    engine.executor.release_standby.assert_called_once()
    engine.executor.elastic_reconfigure.assert_not_called()


def test_pump_drains_until_its_own_ack():
    executor = object.__new__(MultiprocDiffusionExecutor)
    executor._pump_stop = threading.Event()
    executor._elastic_acks = queue.Queue()
    executor._sync_result_buffer = queue.Queue()
    messages = queue.Queue()
    messages.put("prior response")
    messages.put({"type": "elastic_ack", "rank": 1})
    mq = Mock()
    mq.dequeue.side_effect = messages.get
    thread = threading.Thread(target=executor._result_pump, args=(mq,), daemon=True)
    thread.start()
    thread.join(2)
    assert not thread.is_alive()
    assert executor._sync_result_buffer.get_nowait() == "prior response"
    assert executor._elastic_acks.get_nowait()["rank"] == 1


def test_preload_is_single_use_and_waits_for_gpu_grant():
    executor = object.__new__(MultiprocDiffusionExecutor)
    executor._standby_lock = threading.Lock()
    executor._preloaded = None
    executor._processes = [Mock()]
    executor._closed = False
    executor._broadcast_mq = executor._result_mq = Mock()
    standby = Mock()
    standby.pipe.recv.return_value = {"status": "prepared"}
    executor._spawn_standby = Mock(return_value=standby)
    executor.preload_elastic_worker()
    executor.preload_elastic_worker()
    executor._spawn_standby.assert_called_once()
    standby.pipe.send.assert_not_called()
    assert executor.prepare_elastic_grow(1) is standby
    standby.pipe.send.assert_called_once()
    assert executor._preloaded is None


def test_preparation_timeout_reaps_only_uncommitted_process():
    executor = object.__new__(MultiprocDiffusionExecutor)
    executor._standby_lock = threading.Lock()
    standby = Mock()
    standby.pipe.poll.return_value = False
    executor._preloaded = standby
    survivor = Mock()
    executor._processes = [survivor]
    executor._closed = False
    executor._broadcast_mq = executor._result_mq = Mock()
    with pytest.raises(TimeoutError, match="preparation"):
        executor.prepare_elastic_grow(0)
    standby.pipe.close.assert_called_once()
    standby.process.kill.assert_called_once()
    standby.process.join.assert_called_once()
    survivor.kill.assert_not_called()
    executor._broadcast_mq.enqueue.assert_not_called()


def test_transition_uses_unique_local_rendezvous():
    from vllm_omni.diffusion.elastic_sp import new_rendezvous

    first, second = new_rendezvous(), new_rendezvous()
    assert first.startswith("file:///")
    assert first != second


def test_survivor_failure_does_not_wait_for_full_ack_timeout(monkeypatch):
    from vllm_omni.diffusion import elastic_sp

    executor = object.__new__(MultiprocDiffusionExecutor)
    executor._closed = False
    executor._broadcast_mq = executor._result_mq = Mock()
    executor._processes = [Mock(), Mock()]
    executor._processes[0].is_alive.return_value = False
    executor._processes[0].exitcode = 1
    executor._pump_running = False
    executor._result_mqs = [Mock(), Mock()]
    executor._result_mqs[0].dequeue.side_effect = TimeoutError()
    executor._init_broadcast_queue = Mock()
    executor.od_config = Mock()
    monkeypatch.setattr(elastic_sp, "check_elastic_supported", lambda config: None)
    with pytest.raises(RuntimeError, match="rank 0 exited before ACK"):
        executor.elastic_reconfigure(1)
    executor._result_mqs[0].dequeue.assert_called_once_with(timeout=0.25)
