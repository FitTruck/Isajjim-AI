"""Boxer-based furniture analysis pipeline orchestrator.

Flow (per image):
    URL → PIL → OWLv2 (LVIS+ subset) → Depth Pro → BoxerNet (3D OBB) → JSON

Boxer outputs absolute metric dimensions, so no relative→absolute conversion is done.
"""

import logging
import math
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from boxer.clothing_amount import PROMPTS, ClothingEstimator, ClothingHead
from boxer.config import BoxerConfig
from boxer.depth_estimation import DepthEstimator
from boxer.lifter import BoxerLifter
from boxer.owlv2_detection import Owlv2Detector
from common.base import DetectedObject, ImagePipeline, PipelineResult
from common.dimension_bounds import sanitize_dims
from common.distinct_cargo import distinct_cargo

logger = logging.getLogger(__name__)


def _dims_mm(label: str, obb: Any) -> Tuple[float, float, float, float, List[str]]:
    """Convert a BoxerObb to (width_mm, depth_mm, height_mm, volume_m3, corrections).

    Applies per-class sanity clamping when `SANITIZE_DIMENSIONS` is on (read at
    call time so the env toggle works without a re-import). `obb=None` (no 3D
    lift) yields zeros.
    """
    if obb is None:
        return 0.0, 0.0, 0.0, 0.0, []
    w_mm, d_mm, h_mm = obb.width_m * 1000.0, obb.depth_m * 1000.0, obb.height_m * 1000.0
    if not all(math.isfinite(d) and d > 0 for d in (w_mm, d_mm, h_mm)):
        return 0.0, 0.0, 0.0, 0.0, []
    corrections: List[str] = []
    if BoxerConfig.SANITIZE_DIMENSIONS:
        w_mm, d_mm, h_mm, corrections = sanitize_dims(
            label,
            w_mm,
            d_mm,
            h_mm,
            prob=getattr(obb, "confidence", None),
            mode=BoxerConfig.SANITIZE_MODE,
        )
    volume_m3 = (w_mm / 1000.0) * (d_mm / 1000.0) * (h_mm / 1000.0)
    return w_mm, d_mm, h_mm, volume_m3, corrections


def _flush_logs() -> None:
    """Force log handlers + stderr to flush.

    GPU inference can abort the whole process at the C level (e.g.
    'Cannot load symbol cublasLtCreate' / core dump), which bypasses Python
    exception handling. Flushing after each stage guarantees the last printed
    line pinpoints exactly which stage the process died in.
    """
    for handler in logging.getLogger().handlers:
        try:
            handler.flush()
        except Exception:
            pass
    sys.stderr.flush()


class FurniturePipeline(ImagePipeline):
    """End-to-end furniture detection + 3D lifting via Boxer."""

    def __init__(self, device: Optional[str] = None) -> None:
        super().__init__(device)
        self.detector = Owlv2Detector(device=device)
        self.clothing = (
            ClothingEstimator(self.detector, ClothingHead(BoxerConfig.CLOTHING_MODEL_PATH))
            if BoxerConfig.CLOTHING_MODEL_PATH else None
        )
        self.depth_model = DepthEstimator(device=device)
        self.boxer = BoxerLifter(device=device)

    def _measure(self, image, detections, labels, tag) -> Dict[int, Any]:
        logger.info("[pipeline] %s stage=Depth.estimate ...", tag)
        _flush_logs()
        t0 = time.perf_counter()
        depth_result = self.depth_model.estimate(image)
        logger.info(
            "[pipeline] %s stage=Depth.estimate done: focal_px=%s (%.2fs)",
            tag,
            getattr(depth_result, "focal_length_px", None),
            time.perf_counter() - t0,
        )
        _flush_logs()

        logger.info("[pipeline] %s stage=Boxer.lift (%d boxes) ...", tag, len(detections))
        _flush_logs()
        t0 = time.perf_counter()
        obbs = self.boxer.lift(
            image=image,
            bboxes_xyxy=detections,
            labels=labels,
            depth=depth_result.depth,
            focal_length_px=depth_result.focal_length_px,
        )
        logger.info(
            "[pipeline] %s stage=Boxer.lift done: %d obbs (%.2fs)",
            tag,
            len(obbs),
            time.perf_counter() - t0,
        )
        _flush_logs()
        return {obb.input_index: obb for obb in obbs}

    def process_pil(
        self,
        image: Image.Image,
        image_id: Optional[int] = None,
        image_url: Optional[str] = None,
    ) -> PipelineResult:
        tag = f"img_id={image_id} dev={self.device}"
        logger.info("[pipeline] %s start: size=%s", tag, image.size)

        logger.info("[pipeline] %s stage=OWLv2.detect ...", tag)
        _flush_logs()
        t0 = time.perf_counter()
        det = self.detector.detect(image, clothing_prompts=PROMPTS if self.clothing else None)
        logger.info(
            "[pipeline] %s stage=OWLv2.detect done: %d boxes (%.2fs)",
            tag,
            len(det["boxes"]),
            time.perf_counter() - t0,
        )
        _flush_logs()
        clothes = (
            list(self.clothing.objects(image, image_id, det["clothing"], scene=det))
            if self.clothing else []
        )
        if len(det["boxes"]) == 0:
            return PipelineResult(image_id=image_id, image_url=image_url, objects=clothes)

        labels: List[str] = list(det["labels"])

        try:
            obb_by_idx = self._measure(image, det["boxes"], labels, tag)
        except (RuntimeError, ValueError, ArithmeticError):
            # A failed 3D stage does not invalidate the independently detected
            # regions. Leave dimensions unset so the app flags the missing load.
            logger.exception("[pipeline] %s measurement failed, preserving detections", tag)
            obb_by_idx = {}

        objects: List[DetectedObject] = []
        for i, box in enumerate(det["boxes"]):
            cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
            w_mm, d_mm, h_mm, volume_m3, corrections = _dims_mm(labels[i], obb_by_idx.get(i))
            for c in corrections:
                logger.info("[sanitize] %s %s", tag, c)
            objects.append(
                DetectedObject(
                    image_id=image_id,
                    label=labels[i],
                    confidence=float(det["scores"][i]),
                    bbox_xyxy=[float(v) for v in box],
                    center_xy=(float(cx), float(cy)),
                    width_mm=round(w_mm, 1),
                    depth_mm=round(d_mm, 1),
                    height_mm=round(h_mm, 1),
                    volume_m3=round(volume_m3, 6),
                )
            )
        objects = distinct_cargo(objects + clothes)
        logger.info("[pipeline] %s complete: %d objects", tag, len(objects))
        _flush_logs()
        return PipelineResult(image_id=image_id, image_url=image_url, objects=objects)
