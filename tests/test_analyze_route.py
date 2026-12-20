"""Background job of POST /analyze-furniture: pool dispatch and error callbacks."""

import asyncio
import threading
from unittest.mock import AsyncMock, patch

import pytest
from PIL import Image

from ai.gpu import gpu_pool_manager
from ai.gpu.gpu_pool_manager import GPUPoolManager
from ai.pipeline import ImageFetcher, PipelineResult
from ai.pipeline.fake_pipeline import FakePipeline
from api.routes import furniture
from api.services.analysis import analyze_images


async def _run(items, pool=None):
    sent = AsyncMock(return_value=True)
    with patch.object(gpu_pool_manager, "_pool", pool), patch.object(furniture, "send_callback", sent):
        await furniture._analyze_and_callback(9, items)
    sent.assert_awaited_once()
    return sent


async def _fake_pool():
    pool = GPUPoolManager(["cpu"])
    await pool.initialize_pipelines(FakePipeline)
    return pool


async def test_without_ready_pipeline_reports_error_instead_of_loading_models():
    sent = await _run([(1, "/nonexistent.jpg")])
    sent.assert_awaited_once_with(9, error="AI pipeline is not ready")


async def test_partial_device_failure_keeps_all_four_images(tmp_path):
    def load(device):
        if device == "cuda:1":
            raise RuntimeError("model unavailable")
        return FakePipeline(device)

    pool = GPUPoolManager(["cuda:0", "cuda:1"])
    await pool.initialize_pipelines(load)
    img = tmp_path / "room.png"
    Image.new("RGB", (100, 50)).save(img)
    sent = await _run([(i, str(img)) for i in range(1, 5)], pool)
    results = sent.await_args.kwargs["result_data"]["results"]
    assert [len(r["objects"]) for r in results] == [2, 2, 2, 2]


async def test_all_downloads_failed_is_not_a_success(tmp_path):
    items = [(i, str(tmp_path / f"missing-{i}.jpg")) for i in (1, 2)]
    sent = await _run(items, await _fake_pool())
    sent.assert_awaited_once_with(9, error="All images failed to process")


async def test_success_without_detections_is_not_an_error(tmp_path):
    img = tmp_path / "empty.png"
    Image.new("RGB", (10, 10)).save(img)
    with patch.object(FakePipeline, "process_pil", return_value=PipelineResult(1, str(img))):
        sent = await _run([(1, str(img))], await _fake_pool())
    sent.assert_awaited_once_with(9, result_data={"results": [{"image_id": 1, "objects": []}]})


async def test_each_image_result_is_sent_in_one_callback(tmp_path):
    img = tmp_path / "room.png"
    Image.new("RGB", (100, 50)).save(img)

    sent = await _run([(1, str(img)), (2, str(tmp_path / "missing.png"))], await _fake_pool())

    payload = sent.await_args.kwargs["result_data"]["results"]
    assert [r["image_id"] for r in payload] == [1, 2]
    assert len(payload[0]["objects"]) > 0
    assert payload[1]["objects"] == []  # failed download → empty, not a crash


async def test_slow_download_does_not_block_inference_and_order_is_preserved():
    pool = await _fake_pool()
    first_started = asyncio.Event()
    second_processed = asyncio.Event()
    loop = asyncio.get_running_loop()
    observed = []

    async def fetch(self, url):
        if url == "slow":
            observed.append(pool.get_status()["available_devices"])
            first_started.set()
            await second_processed.wait()
        else:
            await first_started.wait()
        return Image.new("RGB", (10, 10))

    def process(self, image, image_id, image_url):
        observed.append(image_url)
        if image_url == "fast":
            loop.call_soon_threadsafe(second_processed.set)
        return PipelineResult(image_id, image_url)

    with patch.object(ImageFetcher, "fetch_async", fetch), patch.object(FakePipeline, "process_pil", process):
        sent = await asyncio.wait_for(_run([(1, "slow"), (2, "fast")], pool), timeout=2)
    assert observed == [1, "fast", "slow"]
    assert [r["image_id"] for r in sent.await_args.kwargs["result_data"]["results"]] == [1, 2]


async def test_failed_fetch_does_not_acquire_a_device(tmp_path):
    pool = await _fake_pool()
    with patch.object(pool, "acquire", wraps=pool.acquire) as acquire:
        await _run([(1, str(tmp_path / "missing.png"))], pool)
    acquire.assert_not_awaited()


async def test_inference_error_returns_device_and_reports_failure(tmp_path):
    pool = await _fake_pool()
    img = tmp_path / "room.png"
    Image.new("RGB", (10, 10)).save(img)
    with patch.object(FakePipeline, "process_pil", side_effect=RuntimeError("test error")):
        sent = await _run([(1, str(img))], pool)
    sent.assert_awaited_once_with(9, error="All images failed to process")
    assert pool.get_status()["available_devices"] == 1


async def test_prefetch_is_bounded_across_simultaneous_estimates():
    pool = await _fake_pool()
    started = []
    both_started = asyncio.Event()
    resume = asyncio.Event()

    async def fetch(self, url):
        started.append(url)
        if len(started) == 2:
            both_started.set()
        await resume.wait()
        return None

    with patch.object(ImageFetcher, "fetch_async", fetch):
        jobs = asyncio.gather(*(
            analyze_images(pool, i, [(i, f"photo-{i}")]) for i in range(6)
        ))
        try:
            await asyncio.wait_for(both_started.wait(), timeout=2)
            assert len(started) == 2
        finally:
            resume.set()
            await jobs
    assert len(started) == 6


async def test_cancel_does_not_reuse_a_device_while_thread_is_running(tmp_path):
    pool = await _fake_pool()
    img = tmp_path / "room.png"
    Image.new("RGB", (10, 10)).save(img)
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    resume = threading.Event()

    def process(self, image, image_id, image_url):
        loop.call_soon_threadsafe(started.set)
        resume.wait(timeout=5)
        return PipelineResult(image_id, image_url)

    with patch.object(FakePipeline, "process_pil", process):
        job = asyncio.create_task(analyze_images(pool, 9, [(1, str(img))]))
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            job.cancel()
            with pytest.raises(RuntimeError, match="timeout"):
                await pool.acquire("next", wait_timeout=0.03)
        finally:
            resume.set()
        with pytest.raises(asyncio.CancelledError):
            await job
    assert pool.get_status()["available_devices"] == 1
