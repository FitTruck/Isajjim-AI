"""Shared image inputs, execution and callback contract for both pipelines."""

import asyncio
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from common.image_fetch import ImageFetcher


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
    object_id: Optional[str] = None
    match_method: str = "ORIGINAL"
    clothing: Optional[dict] = None
    # Internal evidence for a bedding conflict. Never replace the scene score.
    clothing_crop_score: float = 0.0

    @property
    def measured(self) -> bool:
        return all(
            math.isfinite(n) and n > 0 for n in (self.width_mm, self.depth_mm, self.height_mm)
        )

    def observation(self, image_id, index):
        item = {
            "label": self.label,
            "object_id": self.object_id or f"{image_id}:{index}",
            "match_method": self.match_method,
            "confidence": round(float(self.confidence), 6),
            "bbox_xyxy": [round(float(v), 2) for v in self.bbox_xyxy],
            "center_x": round(float(self.center_xy[0]), 1),
            "center_y": round(float(self.center_xy[1]), 1),
            "measurement_status": "UNMEASURED",
        }
        if self.clothing is not None:
            item.update(measurement_status="ESTIMATED", clothing=self.clothing)
        elif self.measured:
            item.update(
                measurement_status="MEASURED",
                width=self.width_mm,
                depth=self.depth_mm,
                height=self.height_mm,
            )
        return item


@dataclass
class PipelineResult:
    image_id: Optional[int]
    image_url: Optional[str]
    objects: List[DetectedObject] = field(default_factory=list)
    error: Optional[str] = None
    duplicate_of: Optional[int] = None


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
                    "objects": [o.observation(r.image_id, i) for i, o in enumerate(r.objects)],
                }
            )
        return {"results": payload}
