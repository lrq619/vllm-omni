# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU checks for the Figure 13 experiment, independent of vLLM and CUDA."""

import pytest
from figure13_late import Queue, TmpfsStore


@pytest.mark.parametrize("steps", [0, 9])
def test_retry_priority_and_ownership(steps):
    queue = Queue()
    queue.reset(2)
    task = queue.pull(0)
    with pytest.raises(AssertionError):
        queue.pull(0)
    queue.finish(0, task, steps)
    retry = queue.pull(1)
    assert retry == (0, steps, 0, 1)
    with pytest.raises(AssertionError):
        queue.finish(1, task)
    second = queue.pull(4)
    queue.finish(4, second)
    assert queue.pull(4) is None
    queue.finish(1, retry, 11)
    final = queue.pull(4)
    assert final == (0, 11, 1, 2)
    queue.finish(4, final)
    assert queue.pull(0) is False
    assert queue.elapsed(0) > 0


@pytest.mark.parametrize("mock", [True, False])
def test_consume_once(tmp_path, mock):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    src, dst = TmpfsStore(tmp_path, a), TmpfsStore(tmp_path, b)
    src.local.write_bytes(b"checkpoint")
    src.publish(3, 2)
    assert not src.local.exists()
    dst.consume(3, 2, mock)
    assert not dst.local.exists() if mock else dst.local.read_bytes() == b"checkpoint"
    with pytest.raises(FileNotFoundError):
        dst.consume(3, 2, mock)
