"""Deterministic stand-in for FurniturePipeline, for cross-service E2E tests.

Enabled only with PIPELINE_MODE=fake. Images are still downloaded through the
real ImageFetcher, so storage URL and access problems surface as they would in
production. Only model inference is replaced by fixed objects, which lets the
whole system run on a CPU-only CI machine in seconds.
"""

from typing import List, Optional, Tuple

from PIL import Image

from ai.pipeline.furniture_pipeline import DetectedObject, PipelineResult

# label (OWLv2 vocabulary), width/depth/height in mm, box as a fraction of the image.
FAKE_OBJECTS: Tuple[Tuple[str, float, float, float, Tuple[float, float, float, float]], ...] = (
    ("sofa", 2000.0, 900.0, 850.0, (0.05, 0.40, 0.55, 0.90)),
    ("dining table", 1600.0, 900.0, 750.0, (0.55, 0.35, 0.95, 0.85)),
)


class FakePipeline:
    """Same interface as FurniturePipeline; returns FAKE_OBJECTS for every image."""

    def __init__(self, device: Optional[str] = None, enable_3d: bool = True) -> None:
        from ai.pipeline import ImageFetcher

        self.device = device or "cpu"
        self.enable_3d = enable_3d
        self.fetcher = ImageFetcher()

    async def process_single_image(
        self, image_url: str, image_id: Optional[int] = None
    ) -> PipelineResult:
        image = await self.fetcher.fetch_async(image_url)
        if image is None:
            return PipelineResult(
                image_id=image_id, image_url=image_url, error="Failed to fetch image"
            )
        return self.process_pil(image, image_id=image_id, image_url=image_url)

    def process_pil(
        self,
        image: Image.Image,
        image_id: Optional[int] = None,
        image_url: Optional[str] = None,
        enable_3d: Optional[bool] = None,
    ) -> PipelineResult:
        use_3d = self.enable_3d if enable_3d is None else enable_3d
        width, height = image.size
        objects = []
        for label, w_mm, d_mm, h_mm, (x0, y0, x1, y1) in FAKE_OBJECTS:
            box = [x0 * width, y0 * height, x1 * width, y1 * height]
            dims = (w_mm, d_mm, h_mm) if use_3d else (0.0, 0.0, 0.0)
            objects.append(
                DetectedObject(
                    image_id=image_id,
                    label=label,
                    confidence=1.0,
                    bbox_xyxy=box,
                    center_xy=((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0),
                    width_mm=dims[0],
                    depth_mm=dims[1],
                    height_mm=dims[2],
                    volume_m3=round(dims[0] * dims[1] * dims[2] / 1e9, 6),
                )
            )
        return PipelineResult(image_id=image_id, image_url=image_url, objects=objects)

    async def process_multiple_images(
        self, image_items: List[Tuple[int, str]]
    ) -> List[PipelineResult]:
        return [await self.process_single_image(url, image_id=iid) for iid, url in image_items]
