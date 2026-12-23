"""POST /analyze-furniture: accept the job, analyze in the background, call back.

Each image borrows a device-bound pipeline from the GPU pool, so images of one
request run in parallel across devices.
"""

import hmac
import logging
from typing import List, Tuple

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request

from api import config
from api.models import AnalyzeFurnitureRequest
from api.services import send_callback
from api.services.analysis import analyze_images
from common.base import ImagePipeline
from common.config import Config
from common.gpu_pool_manager import get_gpu_pool
from common.image_fetch import allowed_gemini_source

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
        failures = sum(r.error is not None for r in results)
        payload = ImagePipeline.to_json_response(results) if failures == 0 else None
    except Exception:
        logger.exception("[analyze-furniture] failed estimate_id=%s", estimate_id)
        await send_callback(estimate_id, error="Furniture analysis failed")
        return

    if payload is None:
        scope = "All" if failures == len(results) else "Some"
        await send_callback(estimate_id, error=f"{scope} images failed to process")
    else:
        await send_callback(estimate_id, result_data=payload)


@router.post("/analyze-furniture")
async def analyze_furniture(
    request: AnalyzeFurnitureRequest,
    background_tasks: BackgroundTasks,
    http_request: Request,
):
    if Config.PIPELINE_MODE == "gemini":
        # Match the Backend's CallbackAuthorization. Never use the Google key here.
        token = config.X_INTERNAL_TOKEN
        if not token or not Config.GEMINI_IMAGE_HOSTS:
            raise HTTPException(503, "Gemini image access is not configured")
        supplied = http_request.headers.getlist("X-Internal-Token")
        if len(supplied) != 1 or not hmac.compare_digest(supplied[0].encode(), token.encode()):
            raise HTTPException(401, "Invalid internal token")
        if not all(allowed_gemini_source(item.url) for item in request.image_urls):
            raise HTTPException(422, "Untrusted Gemini image origin")
    image_items = [(item.id, item.url) for item in request.image_urls]
    background_tasks.add_task(
        _analyze_and_callback,
        estimate_id=request.estimate_id,
        image_items=image_items,
    )
    return {"success": True, "estimate_id": request.estimate_id, "status": "processing"}
