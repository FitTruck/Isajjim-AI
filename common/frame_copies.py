"""Recognize full-frame copies before inference, scoped to one estimate."""

import hashlib
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from common.base import DetectedObject


@dataclass(frozen=True, eq=False)
class Frame:
    size: tuple[int, int]
    digest: bytes
    pixels: np.ndarray | None

    @classmethod
    def from_image(cls, image: Image.Image):
        digest = hashlib.blake2b(image.tobytes(), digest_size=16).digest()
        # Avoid treating two featureless walls as copies. Keep at most 768 KiB
        # per distinct frame. Camera buffers can be released after inference.
        pixels = None
        if min(image.size) >= 256:
            size = tuple(max(1, round(d * 512 / max(image.size))) for d in image.size)
            with image.resize(size, Image.Resampling.BILINEAR) as preview:
                rgb = np.asarray(preview)
                if cv2.meanStdDev(rgb)[1].max() >= 12:
                    pixels = rgb
        return cls(image.size, digest, pixels)

    def same_frame(self, other: "Frame") -> bool:
        if self.size == other.size and self.digest == other.digest:
            return True
        a, b = self.pixels, other.pixels
        if a is None or b is None or a.shape != b.shape:
            return False
        if self.size[0] * other.size[1] != self.size[1] * other.size[0]:
            return False
        # Strict RGB checks for compression/resize noise. A small new object
        # can disappear in the global average, so also reject local changes.
        if cv2.norm(a, b, cv2.NORM_L1) > 1.35 * a.size:
            return False
        peak = cv2.absdiff(a, b).max(axis=2)
        return bool(peak.max() <= 18 and cv2.blur(peak, (8, 8)).max() <= 6)


def scale_pixels(objects: list[DetectedObject], sx: float, sy: float) -> None:
    """Restore the coordinates on a resized copy, preserving all physical dimensions."""
    for obj in objects:
        x, y, right, bottom = obj.bbox_xyxy
        obj.bbox_xyxy = [x * sx, y * sy, right * sx, bottom * sy]
        obj.center_xy = (obj.center_xy[0] * sx, obj.center_xy[1] * sy)
