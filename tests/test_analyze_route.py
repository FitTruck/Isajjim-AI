"""Background job of POST /analyze-furniture: pool dispatch and error callbacks."""

import asyncio
from unittest.mock import AsyncMock, patch

from ai.gpu import gpu_pool_manager
from ai.gpu.gpu_pool_manager import GPUPoolManager
from ai.pipeline.fake_pipeline import FakePipeline
from api.routes import furniture


def _run(items):
    sent = AsyncMock(return_value=True)
    with patch.object(furniture, "send_callback", sent):
        asyncio.run(furniture._analyze_and_callback(9, items))
    return sent


def test_without_ready_pipeline_reports_error_instead_of_loading_models():
    with patch.object(gpu_pool_manager, "_pool", None):
        sent = _run([(1, "/nonexistent.jpg")])
    sent.assert_awaited_once_with(9, error="AI pipeline is not ready")


def test_each_image_result_is_sent_in_one_callback(tmp_path):
    from PIL import Image

    img = tmp_path / "room.png"
    Image.new("RGB", (100, 50)).save(img)

    pool = GPUPoolManager(["cpu"])
    pool._slots["cpu"].pipeline = FakePipeline()
    with patch.object(gpu_pool_manager, "_pool", pool):
        sent = _run([(1, str(img)), (2, str(tmp_path / "missing.png"))])

    payload = sent.await_args.kwargs["result_data"]["results"]
    assert [r["image_id"] for r in payload] == [1, 2]
    assert len(payload[0]["objects"]) > 0
    assert payload[1]["objects"] == []  # failed download → empty, not a crash
