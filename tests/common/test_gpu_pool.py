"""Only initialized devices participate in dispatch."""

import asyncio
import time

import pytest

from common.gpu_pool_manager import GPUPoolManager


async def _ready_pool(devices):
    pool = GPUPoolManager(devices)
    await pool.initialize_pipelines(lambda device: object())
    return pool


async def test_failed_device_never_dispatched_or_counted_as_free():
    def load(device):
        if device == "cuda:0":
            raise RuntimeError("model unavailable")
        return device

    pool = GPUPoolManager(["cuda:0", "cuda:1"])
    assert await pool.initialize_pipelines(load) == 1
    status = pool.get_status()
    assert status["total_devices"] == 2
    assert status["available_devices"] == status["pipelines_initialized"] == 1
    assert not status["devices"]["cuda:0"]["available"]
    for i in range(4):
        async with pool.pipeline_context(str(i)) as (device, pipeline):
            assert device == pipeline == "cuda:1"
            assert pool.get_status()["available_devices"] == 0


async def test_no_model_means_no_available_slot():
    pool = GPUPoolManager(["cpu"])
    assert await pool.initialize_pipelines(lambda device: None) == 0
    assert pool.get_status()["available_devices"] == 0
    with pytest.raises(RuntimeError, match="not ready"):
        await pool.acquire("unavailable", wait_timeout=0.1)


async def test_duplicate_device_has_one_pipeline_and_one_slot():
    pool = await _ready_pool(["cpu", "cpu"])
    assert pool.get_status()["total_devices"] == 1
    async with pool.pipeline_context("first"):
        with pytest.raises(RuntimeError, match="timeout"):
            await pool.acquire("second", wait_timeout=0.02)


class TestRoundRobinDispatch:
    @pytest.mark.asyncio
    async def test_acquire_returns_round_robin(self):
        pool = await _ready_pool(["cuda:0", "cuda:1", "cuda:2"])
        seen = []
        for i in range(3):
            d = await pool.acquire(task_id=f"t{i}")
            seen.append(d)
        assert sorted(seen) == ["cuda:0", "cuda:1", "cuda:2"]
        # release all
        for d in seen:
            await pool.release(d)

    @pytest.mark.asyncio
    async def test_release_is_idempotent(self):
        pool = await _ready_pool(["mps"])
        d = await pool.acquire("t")
        await pool.release(d)
        await pool.release(d)  # second release must not put the device in the queue twice
        # we can still acquire exactly once before blocking
        d2 = await pool.acquire("t2")
        assert d2 == "mps"
        # next acquire should block — wait briefly and confirm timeout
        with pytest.raises(RuntimeError, match="timeout"):
            await pool.acquire("t3", wait_timeout=0.2)


class TestNoPolling:
    @pytest.mark.asyncio
    async def test_acquire_wakes_immediately_on_release(self):
        """Release() should wake a waiting acquire() without polling delay."""
        pool = await _ready_pool(["cpu"])
        d = await pool.acquire("first")

        async def releaser():
            await asyncio.sleep(0.05)  # hold briefly
            await pool.release(d)

        async def waiter():
            return await pool.acquire("second")

        start = time.perf_counter()
        results = await asyncio.gather(releaser(), waiter())
        elapsed = time.perf_counter() - start

        assert results[1] == "cpu"
        # Old polling impl would round up to >= 500ms; queue should take ~50ms.
        assert elapsed < 0.3, f"acquire took {elapsed:.3f}s — likely still polling"


class TestStatusReporting:
    async def test_status_reports_devices(self):
        pool = await _ready_pool(["cuda:0", "mps"])
        status = pool.get_status()
        assert status["total_devices"] == 2
        assert status["available_devices"] == 2
        assert set(status["devices"].keys()) == {"cuda:0", "mps"}

    @pytest.mark.asyncio
    async def test_status_reflects_busy_slot(self):
        pool = await _ready_pool(["cuda:0", "cuda:1"])
        d = await pool.acquire("busy")
        status = pool.get_status()
        assert status["available_devices"] == 1
        assert status["devices"][d]["available"] is False
        assert status["devices"][d]["task_id"] == "busy"
        await pool.release(d)
