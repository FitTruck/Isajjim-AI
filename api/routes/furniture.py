"""POST /analyze-furniture: accept the job, analyze in the background, call back.

Each image borrows a device-bound pipeline from the GPU pool, so images of one
request run in parallel across devices.
"""

import asyncio
import logging
from typing import List, Tuple

from fastapi import APIRouter, BackgroundTasks

from ai.pipeline import FurniturePipeline, PipelineResult
from api.models import AnalyzeFurnitureRequest
from api.services import send_callback

logger = logging.getLogger(__name__)
router = APIRouter()


def _ready_pool():
    """The GPU pool, if it exists and has at least one pre-initialized pipeline."""
    try:
        from ai.gpu import get_gpu_pool

        pool = get_gpu_pool()
    except Exception:
        return None
    if any(pool.has_pipeline(d) for d in pool.devices):
        return pool
    return None


async def _analyze_and_callback(estimate_id: int, image_items: List[Tuple[int, str]]):
    """Run the pipeline per image across the pool, then POST the result."""
    pool = _ready_pool()
    if pool is None:
        logger.error("[analyze-furniture] no pipeline ready, estimate_id=%s", estimate_id)
        await send_callback(estimate_id, error="AI pipeline is not ready")
        return

    async def _one(image_id: int, url: str) -> PipelineResult:
        tid = f"est{estimate_id}_img{image_id}"
        try:
            async with pool.pipeline_context(task_id=tid) as (_device, pipeline):
                return await pipeline.process_single_image(url, image_id=image_id)
        except Exception as e:
            logger.exception("[analyze-furniture] %s failed", tid)
            return PipelineResult(
                image_id=image_id, image_url=url, error=f"{type(e).__name__}: {e}"
            )

    try:
        results = await asyncio.gather(*(_one(iid, url) for iid, url in image_items))
        await send_callback(
            estimate_id, result_data=FurniturePipeline.to_json_response(results)
        )
    except Exception as e:
        logger.exception("[analyze-furniture] failed estimate_id=%s", estimate_id)
        await send_callback(estimate_id, error=f"Furniture analysis failed: {e}")


@router.post("/analyze-furniture")
async def analyze_furniture(
    request: AnalyzeFurnitureRequest,
    background_tasks: BackgroundTasks,
):
    image_items = [(item.id, item.url) for item in request.image_urls]
    background_tasks.add_task(
        _analyze_and_callback,
        estimate_id=request.estimate_id,
        image_items=image_items,
    )
    return {"success": True, "estimate_id": request.estimate_id, "status": "processing"}
