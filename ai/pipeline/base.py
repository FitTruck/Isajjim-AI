"""Shared image inputs, execution and callback contract for both pipelines."""

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from .image_fetch import ImageFetcher


@dataclass
class DetectedObject:
    image_id: Optional[int]
    label: str  # OWLv2 LVIS class name (lowercase, spaces)
    confidence: float
    bbox_xyxy: List[float]  # raw pixel coords
    center_xy: Tuple[float, float]  # image-pixel center
    width_mm: float = 0.0
    depth_mm: float = 0.0
    height_mm: float = 0.0
    volume_m3: float = 0.0


@dataclass
class PipelineResult:
    image_id: Optional[int]
    image_url: Optional[str]
    objects: List[DetectedObject] = field(default_factory=list)
    error: Optional[str] = None


class ImagePipeline(ABC):
    def __init__(self, device: Optional[str] = None) -> None:
        self.device = device
        self.fetcher = ImageFetcher()

    @abstractmethod
    def process_pil(
        self,
        image: Image.Image,
        image_id: Optional[int] = None,
        image_url: Optional[str] = None,
    ) -> PipelineResult:
        """Analyze an already decoded image."""

    async def process_single_image(
        self, image_url: str, image_id: Optional[int] = None
    ) -> PipelineResult:
        """Standalone URL entry point. The server fetches before device dispatch."""
        image = await self.fetcher.fetch_async(image_url)
        if image is None:
            return PipelineResult(image_id, image_url, error="Failed to fetch image")
        with image:
            return await self.process_pil_async(image, image_id, image_url)

    async def process_pil_async(
        self, image: Image.Image, image_id: Optional[int], image_url: str
    ) -> PipelineResult:
        worker = asyncio.create_task(
            asyncio.to_thread(self.process_pil, image, image_id=image_id, image_url=image_url)
        )
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            # A running thread cannot be cancelled. Retain the image and the
            # device until this inference has actually finished.
            await asyncio.gather(worker, return_exceptions=True)
            raise

    @staticmethod
    def to_json_response(results: List[PipelineResult]) -> Dict[str, Any]:
        payload = []
        for r in results:
            payload.append(
                {
                    "image_id": r.image_id,
                    "objects": [
                        {
                            "label": o.label,
                            "width": o.width_mm,
                            "depth": o.depth_mm,
                            "height": o.height_mm,
                            "center_x": round(o.center_xy[0], 1),
                            "center_y": round(o.center_xy[1], 1),
                        }
                        for o in r.objects
                    ],
                }
            )
        return {"results": payload}
