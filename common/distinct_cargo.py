"""Conservative exclusions for overlapping detections in a single photograph."""

from itertools import combinations

from common.base import DetectedObject

_BEDDING = {"blanket", "quilt", "bedspread"}
MIN_PILE_CONFIRMATION = 0.35


def _overlap(a, b):
    return (
        max(0, min(a[2], b[2]) - max(a[0], b[0])),
        max(0, min(a[3], b[3]) - max(a[1], b[1])),
    )


def _area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def iou(a, b):
    dx, dy = _overlap(a, b)
    shared = dx * dy
    return shared / (_area(a) + _area(b) - shared) if shared > 0 else 0.0


def competing_bedding(box, confidence, scene):
    """Only recheck a crop that would be displaced in the final inventory."""
    return any(
        label in _BEDDING and confidence < 0.8 * float(score) and iou(box, other) >= 0.55
        for label, other, score in zip(
            scene["labels"], scene["boxes"], scene["scores"], strict=True
        )
    )


def possible_fragments(objects: list[DetectedObject]):
    """Propose a combined 2D footprint. A separate, wider view must confirm it."""
    groups = {}
    for i, obj in enumerate(objects):
        if obj.label in {
            "table",
            "dining table",
            "kitchen table",
            "coffee table",
            "sofa",
            "armchair",
        }:
            kind = "sofa" if obj.label == "armchair" else obj.label
            groups.setdefault(kind, []).append(i)
    for label, indices in groups.items():
        if len(indices) != 2:
            continue
        i, j = indices
        if objects[i].label == "armchair":
            i, j = j, i
        left, right = objects[i], objects[j]
        a, b = left.bbox_xyxy, right.bbox_xyxy
        dx, dy = _overlap(a, b)
        width = min(a[2] - a[0], b[2] - b[0])
        if not 0.4 * width <= dx <= 0.8 * width or dy < 0.85 * max(a[3] - a[1], b[3] - b[1]):
            continue
        # A second seat may be a separate chair. Only propose a weaker
        # hit cutting across the end of a measured sofa at the same height.
        if label == "sofa" and (
            left.label != "sofa"
            or right.label != "armchair"
            or not left.measured
            or right.confidence >= left.confidence
            or b[2] - b[0] > 0.6 * (a[2] - a[0])
            or dy < 0.97 * max(a[3] - a[1], b[3] - b[1])
        ):
            continue
        x, y = min(a[0], b[0]), min(a[1], b[1])
        u, v = max(a[2], b[2]), max(a[3], b[3])
        # Only test the joint footprint. Never add the two 3D measurements.
        yield (
            i,
            j,
            DetectedObject(
                left.image_id,
                label,
                min(left.confidence, right.confidence),
                [x, y, u, v],
                ((x + u) / 2, (y + v) / 2),
            ),
        )


def _drawer_faces(parent, drawers):
    """Only discard parts if there is evidence of several rows on one dresser."""
    w, h = parent[2] - parent[0], parent[3] - parent[1]
    inside = {}
    for i, box in drawers.items():
        dx, dy = _overlap(parent, box)
        if dx * dy > 0 and dx * dy >= 0.95 * _area(box) and dy <= 0.6 * h:
            inside[i] = box
    # Stacked, nearly full-width fronts establish that the smaller detections
    # are parts of this piece. An isolated unit on the floor must stay separate.
    for a, b in combinations(inside.values(), 2):
        dx, dy = _overlap(a, b)
        if dx >= 0.6 * w and dy <= 0.1 * min(a[3] - a[1], b[3] - b[1]):
            return set(inside)
    return set()


def distinct_cargo(objects: list[DetectedObject]) -> list[DetectedObject]:
    """Resolve known part/whole and competing fabric labels, preserving order."""
    drawers = {i: o.bbox_xyxy for i, o in enumerate(objects) if o.label == "drawer"}
    clothes = [(i, o) for i, o in enumerate(objects) if o.label == "clothing"]
    excluded = set()
    for i, obj in enumerate(objects):
        if obj.label == "dresser":
            excluded.update(_drawer_faces(obj.bbox_xyxy, drawers))
        if obj.label not in _BEDDING:
            continue
        # Leave a small pile on top of a larger bedspread intact. A local
        # detection can break a tie only with a usable amount for the pile.
        for j, item in clothes:
            if iou(obj.bbox_xyxy, item.bbox_xyxy) >= 0.55:
                confirmed = item.clothing is not None and item.clothing_crop_score >= max(
                    MIN_PILE_CONFIRMATION, 0.5 * obj.confidence
                )
                excluded.add(i if confirmed or item.confidence >= 0.8 * obj.confidence else j)
    return [o for i, o in enumerate(objects) if i not in excluded]
