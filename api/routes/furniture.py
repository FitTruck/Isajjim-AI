"""POST /analyze-furniture: accept the job, analyze in the background, call back.

Each image borrows a device-bound pipeline from the GPU pool, so images of one
request run in parallel across devices.
"""

import logging
from typing import List, Tuple

from fastapi import APIRouter, BackgroundTasks

from ai.gpu import get_gpu_pool
from ai.pipeline import ImagePipeline
from api.models import AnalyzeFurnitureRequest
from api.services import send_callback
from api.services.analysis import analyze_images

logger = logging.getLogger(__name__)
router = APIRouter()


async def _analyze_and_callback(estimate_id: int, image_items: List[Tuple[int, str]]):
    """Run the pipeline per image across the pool, then POST the result."""
    try:
        pool = get_gpu_pool()
    except RuntimeError:
        pool = None
    if pool is None or not pool.ready_devices:
        logger.error("[analyze-furniture] no pipeline ready, estimate_id=%s", estimate_id)
        await send_callback(estimate_id, error="AI pipeline is not ready")
        return

    try:
        results = await analyze_images(pool, estimate_id, image_items)
        succeeded = any(r.error is None for r in results)
        payload = ImagePipeline.to_json_response(results) if succeeded else None
    except Exception:
        logger.exception("[analyze-furniture] failed estimate_id=%s", estimate_id)
        await send_callback(estimate_id, error="Furniture analysis failed")
        return

    if payload is None:
        await send_callback(estimate_id, error="All images failed to process")
    else:
        await send_callback(estimate_id, result_data=payload)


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
