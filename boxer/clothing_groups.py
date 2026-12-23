"""Choose a single representative clothing region from post-NMS garment boxes."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

# Relative tolerance for threshold comparisons in pixel or normalized coordinates.
_EPS = 1e-7


@dataclass(frozen=True)
class ClothingGroup:
    """Coordinates use the input units. Member indices refer to the input detections."""

    xyxy: tuple[float, float, float, float]
    members: tuple[int, ...]
    anchor: int


def _envelope(boxes, members):
    left, top = boxes[members, :2].min(axis=0)
    right, bottom = boxes[members, 2:].max(axis=0)
    return float(left), float(top), float(right), float(bottom)


def select_clothing_group(
    boxes: Sequence[Sequence[float]],
    scores: Sequence[float],
    kinds: Sequence[str],
    *,
    strategy: str = "neighbors",
    alignment: float = 0.5,
    gap: float = 0.30,
    area_power: float = 0.50,
    image_size: tuple[float, float] | None = None,
) -> ClothingGroup | None:
    """Pick one crop per photo. Pass clipped XYXY boxes and 'pile' or 'hanging'
    from each winning prompt. Empty or zero-area detections produce no crop.

    Each box proposes a group with its direct neighbors. Require overlap along
    the rail's height, permitting a small horizontal gap in units of the
    narrower box. Horizontal fragments may disagree about the garment type.
    Only pile pairs may join vertically or by overlap alone. Limit each group
    to neighbors no larger than its anchor to avoid chaining through a small
    box. Rank by anchor score times crop area ** area_power.

    Experimental "single_pile" assumes at most one pile in the frame.
    When the largest detection is a pile, enclose all pile detections.
    Otherwise return the largest hanging region unchanged. This strategy
    ignores the three neighbor parameters and may join distant piles.

    "ranked" uses a fitted candidate ranker. Supply image_size=(width,
    height) in box units, or (1, 1) for normalized boxes. This option
    assumes one dominant group and uses its own fixed merge parameters.
    """
    b = np.asarray(boxes, dtype=float)
    s = np.asarray(scores, dtype=float)
    tags = np.asarray(kinds)
    if b.shape == (0,):
        b = b.reshape(0, 4)
    if b.ndim != 2 or b.shape[1] != 4 or s.shape != (len(b),) or tags.shape != s.shape:
        raise ValueError("Expected N x 4 boxes and a score and kind per detection")
    if strategy not in ("neighbors", "single_pile", "ranked"):
        raise ValueError("Unknown grouping strategy")
    if not (0 < alignment <= 1 and 0 <= gap <= 1 and 0 <= area_power <= 1):
        raise ValueError("Invalid alignment, gap or area power")
    if not np.isfinite(b).all() or (b < 0).any() or (b[:, 2:] < b[:, :2]).any():
        raise ValueError("Expected finite, clipped XYXY coordinates")
    if not np.isfinite(s).all() or (s < 0).any() or (s > 1).any():
        raise ValueError("Expected scores in [0, 1]")
    if not np.isin(tags, ["pile", "hanging"]).all():
        raise ValueError("Only garment detections are supported")

    size = b[:, 2:] - b[:, :2]
    area = size.prod(axis=1)
    pile = tags == "pile"
    valid = np.flatnonzero(area > 0)
    if not len(valid):
        return None
    if strategy == "ranked":
        from boxer.clothing_ranker import choose_members

        frame = np.asarray(image_size, dtype=float)
        if frame.shape != (2,) or not np.isfinite(frame).all() or (frame <= 0).any():
            raise ValueError(
                "Ranked selection requires positive image width and height"
            )
        if (b[:, 2:] > frame).any():
            raise ValueError("Clip detections to image_size before ranking")
        members, anchor = choose_members(b / np.tile(frame, 2), s, pile)
        return ClothingGroup(_envelope(b, list(members)), members, int(anchor))

    if strategy == "single_pile":
        largest = valid[area[valid] >= area.max() * (1 - _EPS)]
        i = max(largest, key=lambda j: (s[j], tuple(b[j]), pile[j]))
        members = valid[pile[valid]] if pile[i] else np.array([i])
        return ClothingGroup(_envelope(b, members), tuple(members.tolist()), int(i))

    best = None
    best_key = None
    for i in valid:
        # A negative overlap measures the gap along that axis.
        overlap = np.minimum(b[:, 2:], b[i, 2:]) - np.maximum(b[:, :2], b[i, :2])
        aligned = overlap >= (alignment - _EPS) * np.maximum(size, size[i])
        close = overlap >= -(gap + _EPS) * np.minimum(size, size[i])
        horizontal = aligned[:, 1] & close[:, 0]
        # Disordered piles can overlap only at a corner of the anchor.
        shared = np.maximum(overlap, 0).prod(axis=1)
        pile_match = (
            pile[i]
            & pile
            & ((aligned[:, 0] & close[:, 1]) | (shared >= (0.2 - _EPS) * area))
        )
        eligible = (area > 0) & (area <= area[i] * (1 + _EPS))
        neighbors = eligible & (horizontal | pile_match)
        members = np.flatnonzero(neighbors)
        crop = _envelope(b, members)
        left, top, right, bottom = crop
        crop_area = (right - left) * (bottom - top)
        strength = s[i] * crop_area**area_power
        key = (strength, area[i], s[i], crop)
        if best_key is None or key > best_key:
            best = ClothingGroup(crop, tuple(members.tolist()), int(i))
            best_key = key
    return best
