"""Fetch and decode ahead of device dispatch for real and fake pipelines."""

import asyncio
import logging
from typing import List, Tuple

import aiohttp

from ai.gpu import GPUPoolManager
from ai.pipeline import ImageFetcher, PipelineResult

logger = logging.getLogger(__name__)


async def analyze_images(
    pool: GPUPoolManager, estimate_id: int, items: List[Tuple[int, str]]
) -> List[PipelineResult]:
    async def analyze_one(image_id: int, url: str) -> PipelineResult:
        task_id = f"est{estimate_id}_img{image_id}"
        try:
            async with pool.image_slots:
                image = await fetcher.fetch_async(url)
                if image is None:
                    return PipelineResult(image_id, url, error="Failed to fetch image")
                with image:
                    async with pool.pipeline_context(task_id) as (_, pipeline):
                        return await pipeline.process_pil_async(image, image_id, url)
        except Exception as exc:
            logger.exception("[analyze-furniture] %s failed", task_id)
            return PipelineResult(image_id, url, error=type(exc).__name__)

    async with aiohttp.ClientSession(cookie_jar=aiohttp.DummyCookieJar()) as session:
        fetcher = ImageFetcher(session=session)
        return await asyncio.gather(*(analyze_one(i, url) for i, url in items))
