"""Bound downloads, reuse full-frame copies and link overlapping views within an estimate."""

import asyncio
import logging
from dataclasses import replace
from typing import List, Tuple

import aiohttp

from common.base import PipelineResult
from common.frame_copies import Frame, scale_pixels
from common.gpu_pool_manager import GPUPoolManager
from common.image_fetch import ImageFetcher
from common.observations import extract_features, link_views

logger = logging.getLogger(__name__)


async def _with_image(fn, image):
    worker = asyncio.create_task(asyncio.to_thread(fn, image))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        # Keep the underlying PIL buffer alive until the CPU worker exits.
        await asyncio.gather(worker, return_exceptions=True)
        raise


async def analyze_images(
    pool: GPUPoolManager, estimate_id: int, items: List[Tuple[int, str]]
) -> List[PipelineResult]:
    sources = []
    rescale = {}
    features = {}

    async def analyze_one(image_id: int, url: str) -> PipelineResult:
        task_id = f"est{estimate_id}_img{image_id}"
        producer = None
        try:
            async with pool.image_slots:
                image = await fetcher.fetch_async(url)
                if image is None:
                    return PipelineResult(image_id, url, error="Failed to fetch image")
                with image:
                    if len(items) > 1:
                        frame = await _with_image(Frame.from_image, image)
                        # Compare only against original frames. A succession of
                        # small edits must not be merged by transitive similarity.
                        for original, future in sources:
                            if not original.same_frame(frame):
                                continue
                            source = await asyncio.shield(future)
                            if original.size != frame.size:
                                rescale[image_id] = (
                                    frame.size[0] / original.size[0],
                                    frame.size[1] / original.size[1],
                                )
                            return PipelineResult(
                                image_id,
                                url,
                                [replace(obj, image_id=image_id) for obj in source.objects],
                                error=source.error,
                                duplicate_of=source.image_id,
                            )
                        producer = asyncio.get_running_loop().create_future()
                        sources.append((frame, producer))
                    async with pool.pipeline_context(task_id) as (_, pipeline):
                        result = await pipeline.process_pil_async(image, image_id, url)
                    if producer is not None and result.objects:
                        features[image_id] = await _with_image(extract_features, image)
        except asyncio.CancelledError:
            if producer is not None:
                producer.cancel()
            raise
        except Exception as exc:
            logger.exception("[analyze-furniture] %s failed", task_id)
            result = PipelineResult(image_id, url, error=type(exc).__name__)
        if producer is not None:
            producer.set_result(result)
        return result

    async with aiohttp.ClientSession(cookie_jar=aiohttp.DummyCookieJar()) as session:
        fetcher = ImageFetcher(session=session)
        results = await asyncio.gather(*(analyze_one(i, url) for i, url in items))
    await asyncio.to_thread(link_views, results, features)
    # Registration uses the producer's coordinates even when its copy was
    # submitted first. Convert back only after assigning all physical IDs.
    for result in results:
        if result.image_id in rescale:
            scale_pixels(result.objects, *rescale[result.image_id])
    return results
