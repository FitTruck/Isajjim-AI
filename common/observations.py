"""Match repeated views within one estimate, without retaining images or descriptors."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import combinations

import cv2
import numpy as np
from PIL import Image

from common.base import DetectedObject, PipelineResult
from common.distinct_cargo import possible_fragments


@dataclass(frozen=True)
class Features:
    points: np.ndarray
    descriptors: np.ndarray | None
    scale: np.ndarray
    rgb: np.ndarray
    pixel_count: int


def extract_features(image: Image.Image) -> Features:
    # Bound CPU work and descriptor memory even for high-resolution camera images.
    with image.convert("L") as gray:
        gray.thumbnail((1024, 1024))
        gray_size = np.asarray(gray.size)
        try:
            points, descriptors = cv2.SIFT_create(nfeatures=650).detectAndCompute(
                np.asarray(gray), None
            )
        except cv2.error:
            # No usable registration evidence. Keep the detections separate.
            points, descriptors = [], None
    xy = np.asarray([p.pt for p in points], dtype=np.float32).reshape(-1, 2)
    # Keep a small color reference for smooth objects with too few local
    # keypoints. Put all geometry in its coordinate system.
    size = np.maximum(1, np.rint(gray_size * min(1, 320 / gray_size.max())).astype(int))
    with image.resize(tuple(size), Image.Resampling.BILINEAR) as thumbnail:
        rgb = np.asarray(thumbnail)
    xy = (xy + 0.5) * (size / gray_size) - 0.5
    return Features(
        xy.astype(np.float32), descriptors, size / image.size, rgb, image.width * image.height
    )


def _alignment(a: Features, b: Features):
    if min(len(a.points), len(b.points)) < 12:
        return None
    pairs = cv2.BFMatcher().knnMatch(a.descriptors, b.descriptors, k=2)
    unique = {}
    for m, n in pairs:
        if m.distance < 0.72 * n.distance:
            previous = unique.get(m.trainIdx)
            if previous is None or m.distance < previous.distance:
                unique[m.trainIdx] = m
    if len(unique) < 12:
        return None
    src = a.points[[m.queryIdx for m in unique.values()]]
    dst = b.points[list(unique)]
    transform, mask = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=1.5)
    if transform is None or mask.sum() < max(12, 0.5 * len(src)):
        return None
    ok = mask.ravel().astype(bool)
    return transform, src[ok], dst[ok]


def _inside(points, rect):
    return ((points >= rect[:2]) & (points <= rect[2:])).all(axis=1)


def _rect(obj: DetectedObject, features: Features):
    return np.asarray(obj.bbox_xyxy) * np.tile(features.scale, 2)


def _copy_errors(a, b, matrix):
    # A resize, crop or JPEG copy may lose keypoints on a small item. Only
    # consider a direct color comparison when the shared scene is nearly identical.
    size = b.rgb.shape[1::-1]
    valid = cv2.warpAffine(
        np.ones(a.rgb.shape[:2], np.uint8), matrix, size, flags=cv2.INTER_NEAREST
    )
    if cv2.countNonZero(valid) < 0.5 * min(valid.size, a.rgb.shape[0] * a.rgb.shape[1]):
        return None
    warped = cv2.warpAffine(a.rgb, matrix, size)
    errors = cv2.cvtColor(cv2.absdiff(warped, b.rgb), cv2.COLOR_RGB2GRAY)
    if cv2.mean(errors, mask=valid)[0] > 5:
        return None
    errors[valid == 0] = 255
    return errors


def _same_pixels(errors, rect):
    if errors is None:
        return False
    left, top, right, bottom = np.rint(rect).astype(int)
    if min(left, top) < 0 or right > errors.shape[1] or bottom > errors.shape[0]:
        return False
    patch = errors[top:bottom, left:right]
    return min(patch.shape) >= 6 and patch.mean() <= 5 and (patch > 20).mean() <= 0.04


def _consistent_size(a, b):
    if not (a.measured and b.measured):
        return True

    # The horizontal axes may be swapped between observations.
    def sizes(o):
        return [*sorted((o.width_mm, o.depth_mm)), o.height_mm]

    return all(max(x, y) <= min(x, y) * 1.25 for x, y in zip(sizes(a), sizes(b), strict=True))


def _kind(label):
    # The same light can switch between the generic and specific OWLv2 prompt
    # after cropping. Retain both reported labels in the observations.
    return "lamp" if label == "table lamp" else label


def _confirms_footprint(label, target, low, high, iou, errors):
    if iou < 0.7 or not _same_pixels(errors, target):
        return False
    if label != "sofa":
        return True
    # Reject a chair extending the known sofa footprint on any single edge.
    delta = np.abs(target - np.r_[low, high])
    return iou >= 0.85 and np.all(delta <= np.tile(high - low, 2) * 0.1)


def _matches(left, right, a, b, *, confirm_crop=False):
    if not {_kind(o.label) for o in left}.intersection(_kind(o.label) for o in right):
        return []
    aligned = _alignment(a, b)
    if aligned is None:
        return []
    matrix, src, dst = aligned
    errors = _copy_errors(a, b, matrix)
    close_copy = errors is not None and len(src) >= 25 and errors.mean() <= 3
    if confirm_crop and not close_copy:
        return []
    targets = np.array([_rect(obj, b) for obj in right])
    sizes = targets[:, 2:] - targets[:, :2]
    matches = []
    for i, obj in enumerate(left):
        rect = _rect(obj, a)
        w, h = rect[2:] - rect[:2]
        if min(w, h) <= 0:
            continue
        # A matching room alone is insufficient. Require evidence inside the object
        # and in the surrounding scene, away from the silhouette.
        margin = np.array([w, h, -w, -h]) * 0.1
        inside = _inside(src, rect + margin)
        if inside.sum() < 5 and errors is None:
            continue
        x, y, u, v = rect
        corners = np.array([[x, y], [u, v], [x, v], [u, y]]) @ matrix[:, :2].T + matrix[:, 2]
        low, high = corners.min(axis=0), corners.max(axis=0)
        overlap = np.maximum(0, np.minimum(high, targets[:, 2:]) - np.maximum(low, targets[:, :2]))
        inter = overlap.prod(axis=1)
        union = sizes.prod(axis=1) + (high - low).prod() - inter
        candidates = []
        for j in np.flatnonzero((inter > 0) & (inter >= 0.55 * union)):
            other = right[j]
            if _kind(obj.label) != _kind(other.label):
                continue
            if obj.label != other.label and inter[j] < 0.85 * union[j]:
                continue
            target = targets[j]
            pad = np.r_[sizes[j], -sizes[j]] * 0.1
            # Depth can be unstable for a cushion against a sofa. Require
            # a close copy of both the scene and the actual soft object.
            if not _consistent_size(obj, other) and not (
                obj.label in {"cushion", "pillow"}
                and close_copy
                and inter[j] >= 0.65 * union[j]
                and _same_pixels(errors, target + pad)
            ):
                continue
            if confirm_crop and not _confirms_footprint(
                other.label, target, low, high, inter[j] / union[j], errors
            ):
                continue
            common = inside & _inside(dst, target + pad)
            outside = ~_inside(src, rect - margin) & ~_inside(dst, target - pad)
            if outside.sum() < 6:
                continue
            textured = common.sum() >= 5 and np.all(
                np.ptp(src[common], axis=0) >= 0.18 * np.array([w, h])
            )
            if not textured:
                # A tighter detection can lose one edge of a smooth item. Require
                # nearly complete containment and verify unchanged local pixels.
                smaller = min(sizes[j].prod(), (high - low).prod())
                nested = close_copy and inter[j] >= 0.95 * smaller
                min_iou = 0.65 if nested else 0.75
                if inter[j] < min_iou * union[j] or not _same_pixels(errors, target + pad):
                    continue
            candidates.append(int(j))
        if len(candidates) == 1:
            matches.append((i, candidates[0]))
    # A many-to-one match is ambiguous. Do not absorb two chairs into one track.
    counts = Counter(j for _, j in matches)
    return [(i, j) for i, j in matches if counts[j] == 1]


def _confirm_fragments(originals, features):
    for crop in originals:
        if crop.image_id not in features:
            continue
        dropped = set()
        for i, j, merged in possible_fragments(crop.objects):
            labels = {"sofa", "armchair"} if merged.label == "sofa" else {merged.label}
            for wide in originals:
                if wide is crop or wide.image_id not in features:
                    continue
                candidates = [obj for obj in wide.objects if obj.label in labels]
                if len(candidates) != 1 or not candidates[0].measured:
                    continue
                a, b = features[wide.image_id], features[crop.image_id]
                # Require a larger reference image and close agreement across
                # the entire crop, not just a shared background or class name.
                if a.pixel_count <= b.pixel_count or not _matches(
                    candidates, [merged], a, b, confirm_crop=True
                ):
                    continue
                if merged.label == "sofa":
                    # Keep the measured sofa only if it also matches independently.
                    if not _matches(candidates, [crop.objects[i]], a, b):
                        continue
                else:
                    crop.objects[i] = merged
                dropped.add(j)
                break
        if dropped:
            crop.objects = [o for i, o in enumerate(crop.objects) if i not in dropped]


def link_views(results: list[PipelineResult], features: dict[int, Features]) -> None:
    """Resolve only mutually supported observations. Every group has at most one per photo."""
    # Downloads may finish out of order. Choose the first submitted photo for
    # every set of identical images, independent of which worker ran inference.
    first = {}
    for r in results:
        producer = r.duplicate_of if r.duplicate_of is not None else r.image_id
        primary = first.setdefault(producer, r.image_id)
        r.duplicate_of = None if r.image_id == primary else primary
        if primary != producer and producer in features:
            features[primary] = features.pop(producer)
    originals = [r for r in results if r.duplicate_of is None and not r.error]
    _confirm_fragments(originals, features)
    incoming = defaultdict(set)
    for a, b in combinations(originals, 2):
        if a.image_id not in features or b.image_id not in features:
            continue
        # Project the larger view onto the crop in either submission order.
        # Otherwise pixels beyond the crop would be counted as changed scene.
        left, right = features[a.image_id], features[b.image_id]
        if left.pixel_count >= right.pixel_count:
            pairs = _matches(a.objects, b.objects, left, right)
        else:
            pairs = [(j, i) for i, j in _matches(b.objects, a.objects, right, left)]
        for i, j in pairs:
            incoming[b.image_id, j].add((a.image_id, i))

    groups = {}
    for r in originals:
        for i, obj in enumerate(r.objects):
            key = (r.image_id, i)
            # Require direct agreement with every existing view. A chain of
            # pairwise matches cannot merge conflicting objects from one photo.
            previous = incoming.get(key, set())
            options = [ref for ref in previous if ref in groups and groups[ref] <= previous]
            ref = options[0] if len(options) == 1 else key
            groups.setdefault(ref, set()).add(key)
            obj.object_id = f"{ref[0]}:{ref[1]}"
            obj.match_method = "ORIGINAL" if key == ref else "OVERLAP"

    by_id = {r.image_id: r for r in originals}
    for r in results:
        if r.duplicate_of is None or r.error:
            continue
        source = by_id[r.duplicate_of]
        r.objects = [
            replace(obj, image_id=r.image_id, match_method="DUPLICATE") for obj in source.objects
        ]
