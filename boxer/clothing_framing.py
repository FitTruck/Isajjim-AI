"""Experimental single-subject framing gate for post-NMS OWLv2 clothing detections."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from boxer.clothing_groups import ClothingGroup, select_clothing_group

# Fitted on the v1 development split. Score is a ranking signal, not a probability of success.
_WEIGHTS = (
    -4.801763950652255,
    0.6931368494980995,
    2.066329785997803,
    0.6979483278684916,
    -1.35928492559739,
    -2.230246894615477,
    0.7640426577730132,
    0.46245438694495505,
    1.2221013638388445,
    1.1439812224976074,
    0.6752674443633662,
    0.07819827550143964,
    -0.934989837132401,
)
_THRESHOLD = 0.35


@dataclass(frozen=True)
class FramingDecision:
    accepted: bool
    score: float
    group: ClothingGroup | None


def _features(boxes, scores, kinds, image_size, group):
    frame = np.tile(image_size, 2)
    boxes = np.asarray(boxes, dtype=float) / frame
    rect = np.asarray(group.xyxy) / frame
    w, h = rect[2:] - rect[:2]
    area = w * h
    center = np.abs(rect[:2] + rect[2:] - 1)
    dims = boxes[:, 2:] - boxes[:, :2]
    areas = dims.prod(axis=1)
    weights = np.asarray(scores, dtype=float) * (areas > 0)
    margins = np.r_[rect[:2], 1 - rect[2:]]
    overlap = (
        (np.minimum(boxes[:, 2:], rect[2:]) - np.maximum(boxes[:, :2], rect[:2]))
        .clip(min=0)
        .prod(axis=1)
    )
    covered = np.divide(overlap, areas, out=np.zeros_like(areas), where=areas > 0)
    largest = areas.argmax()
    return np.array(
        [
            1.0,
            area,
            min(area / 0.25, 1.0),
            min(w, h),
            center.max(),
            (margins < 0.015).sum() / 4,
            weights.max(),
            areas[largest],
            np.dot(weights, covered) / max(weights.sum(), 1e-9),
            weights[largest],
            np.log1p((areas > 0).sum()) / 3,
            float(kinds[group.anchor] == "pile"),
            float(areas[largest] > 0.97),
        ]
    )


def assess_clothing_framing(
    boxes: Sequence[Sequence[float]],
    scores: Sequence[float],
    kinds: Sequence[str],
    *,
    image_size: tuple[float, float],
) -> FramingDecision:
    """Evaluate one main pile or rail using only detections. Keep the group for preview.

    Use the same coordinate units for XYXY boxes and (width, height).
    A missing candidate always fails. No additional image model is called.
    """
    group = select_clothing_group(
        boxes, scores, kinds, strategy="ranked", image_size=image_size
    )
    if group is None:
        return FramingDecision(False, 0.0, None)
    x = _features(boxes, scores, kinds, image_size, group)
    score = float(1 / (1 + np.exp(-np.clip(x @ _WEIGHTS, -40, 40))))
    return FramingDecision(score >= _THRESHOLD, score, group)
