"""Geometric evidence for separating rails or checking an otherwise empty frame."""

from itertools import combinations

import numpy as np

from common.distinct_cargo import iou


def split_rail(parent, members, image_size):
    """Replace a weak common wrapper with two disjoint, better supported tiers."""
    if len(members) < 3:
        return None
    wrapper = max((score for box, score in members if iou(parent, box) >= 0.75), default=0)
    if not wrapper:
        return None

    # Ignore small pieces such as individual hooks, and require two rows
    # that each have stronger evidence than the enclosing box.
    w, h = image_size
    area = np.prod(parent[2:] - parent[:2])
    parts = []
    for box, score in members:
        width, height = box[2:] - box[:2]
        fraction = width * height / area
        if (
            score > wrapper
            and score >= 0.35
            and width >= 0.10 * w
            and height >= 0.20 * h
            and fraction >= 0.12
        ):
            parts.append((box, score, fraction))

    # A horizontal gap can be empty space on a continuous rail. Only
    # separate a top row from a bottom row with substantial width in common.
    best, result = 0.0, None
    for (a, s, fa), (b, t, fb) in combinations(parts[:16], 2):
        support = fa * s + fb * t
        if fa + fb < 0.45 or support <= best:
            continue
        dx, dy = np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
        if dy > 0 or dx < 0.5 * min(a[2] - a[0], b[2] - b[0]):
            continue
        (first, top_score), (last, bottom_score) = sorted(
            [(a, s), (b, t)], key=lambda row: row[0][1]
        )
        top, bottom = parent.copy(), parent.copy()
        top[3], bottom[1] = first[3], last[1]
        best, result = support, [(top, top_score), (bottom, bottom_score)]
    return result


def pile_probe(scene, image_size, pile_labels):
    """Pick at most one provisional crop. Never turn background into inventory here."""
    weak = scene.get("clothing_probe")
    if not weak:
        return None
    w, h = image_size
    for raw, score, label in zip(weak["boxes"], weak["scores"], weak["labels"], strict=True):
        if label not in pile_labels or not 0.12 < score <= 0.25 or not np.isfinite(raw).all():
            continue
        box = np.clip(raw, 0, [w, h, w, h])
        width, height = box[2:] - box[:2]
        if width < max(2, 0.1 * w) or height < max(2, 0.1 * h):
            continue
        if not 0.02 <= width * height / (w * h) <= 0.9:
            continue
        if not any(iou(box, other) >= 0.5 for other in scene["boxes"]):
            return box, float(score)
    return None
