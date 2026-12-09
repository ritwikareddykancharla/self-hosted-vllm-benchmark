from __future__ import annotations

import asyncio

import pytest

from vllm_bench.admission import (
    AdmissionController,
    AdmissionRejectedError,
    QueueTimeoutError,
)


async def test_admission_bounds_inflight_and_sheds_overflow() -> None:
    ctrl = AdmissionController(max_inflight=2, max_queue=2, queue_timeout_s=2.0)
    gate = asyncio.Event()
    peak_active = 0
    active = 0
    admitted = 0
    shed = 0

    async def worker() -> None:
        nonlocal peak_active, active, admitted, shed
        try:
            async with ctrl.acquire():
                admitted += 1
                active += 1
                peak_active = max(peak_active, active)
                await gate.wait()
                active -= 1
        except AdmissionRejectedError:
            shed += 1

    tasks = [asyncio.create_task(worker()) for _ in range(10)]
    await asyncio.sleep(0.05)
    snap_during = ctrl.snapshot()
    assert snap_during.inflight == 2
    assert snap_during.queued == 2
    assert snap_during.shed_total == 6

    gate.set()
    await asyncio.gather(*tasks)

    assert peak_active == 2
    assert admitted == 4
    assert shed == 6
    snap_after = ctrl.snapshot()
    assert snap_after.inflight == 0
    assert snap_after.queued == 0
    assert snap_after.completed_total == 4


async def test_admission_queue_timeout() -> None:
    ctrl = AdmissionController(max_inflight=1, max_queue=1, queue_timeout_s=0.05)
    hold = asyncio.Event()

    async def holder() -> None:
        async with ctrl.acquire():
            await hold.wait()

    t1 = asyncio.create_task(holder())
    await asyncio.sleep(0.01)

    with pytest.raises(QueueTimeoutError):
        async with ctrl.acquire():
            pass

    hold.set()
    await t1
    snap = ctrl.snapshot()
    assert snap.queue_timeout_total == 1
    assert snap.inflight == 0
    assert snap.queued == 0


def test_admission_invalid_config() -> None:
    with pytest.raises(ValueError):
        AdmissionController(max_inflight=0)
    with pytest.raises(ValueError):
        AdmissionController(max_inflight=1, max_queue=-1)
    with pytest.raises(ValueError):
        AdmissionController(max_inflight=1, max_queue=1, queue_timeout_s=0.0)
