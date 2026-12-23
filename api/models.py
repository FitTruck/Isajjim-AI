"""Pydantic request/response models. No ply_url / GCS fields."""

from typing import List

from pydantic import BaseModel, Field, field_validator


class ImageUrlItem(BaseModel):
    id: int = Field(gt=0)
    url: str


class AnalyzeFurnitureRequest(BaseModel):
    """Multi-image analysis (async callback). Mirrors Isajjim-AI TDD §4.1.

    동시성 제어는 GPU 풀이 담당하므로 별도 `max_concurrent` 필드가 없다.
    """

    estimate_id: int
    image_urls: List[ImageUrlItem] = Field(..., min_length=1, max_length=20)

    @field_validator("image_urls")
    @classmethod
    def distinct_ids(cls, images: List[ImageUrlItem]) -> List[ImageUrlItem]:
        if len({image.id for image in images}) != len(images):
            raise ValueError("Each photo needs a unique image id")
        return images

