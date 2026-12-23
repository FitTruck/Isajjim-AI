"""Optional, frozen Danpra-5 regression heads for detected clothing regions."""

import logging
import math

import numpy as np
import torch

from boxer.clothing_recovery import pile_probe, split_rail
from common.base import DetectedObject
from common.distinct_cargo import MIN_PILE_CONFIRMATION, competing_bedding

logger = logging.getLogger(__name__)

PROMPTS = [
    "a pile of clothes",
    "a pile of laundry",
    "a stack of folded clothes",
    "a heap of crumpled clothes",
    "a photo of clothes hanging in a closet",
    "a photo of clothes on hangers",
    "a photo of a row of hanging shirts",
    "a photo of hanging clothes",
]

# From re-folding the training wardrobes only, for the assumed 47 x 37 x 33 cm interior.
# scripts/boxer/eval_clothing_packing.py reproduces this factor and tests held-out pairs.
POST5_SCALE = 1.122042694764459
MODEL_VERSION = "dan5-v1-post-v1"


def prediction(amount: float) -> dict | None:
    if not math.isfinite(amount):
        return None
    dan, post = round(amount, 6), round(amount * POST5_SCALE, 6)
    if not 0 < dan <= post <= 100:
        return None
    return {"model": MODEL_VERSION, "dan5": dan, "post5": post}


class ClothingHead:
    """The continuous output before the original per-image classifier rounds."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(data["size_cm"], [54, 39, 34]):
                raise ValueError("Expected a Danpra-5 checkpoint for 54 x 39 x 34 cm")
            self.weights = dict(data)
        # Fail on startup rather than silently using a different model or missing arrays.
        probe = self.amounts(np.ones((1, 3, 768), dtype=np.float32))
        if probe.shape != (1,) or not np.isfinite(probe).all():
            raise ValueError("Invalid Danpra-5 checkpoint")

    @staticmethod
    def normalize(descriptors):
        v = np.asarray(descriptors, dtype=np.float64)
        if v.ndim != 3 or v.shape[1:] != (3, 768) or not np.isfinite(v).all():
            raise ValueError("Expected an array of finite 3 x 768 OWLv2 features")
        norms = np.linalg.norm(v, axis=2, keepdims=True)
        if (norms <= 0).any():
            raise ValueError("Empty OWLv2 descriptor")
        return (v / norms).reshape(len(v), -1) / math.sqrt(3)

    def amounts(self, descriptors):
        m = self.weights
        z = (self.normalize(descriptors) - m["center"]) / m["scale"]
        ref = m["ref"]
        gram = z @ ref.T
        if m["gamma"] > 0:
            squared = (z**2).sum(1)[:, None] + (ref**2).sum(1)[None, :] - 2 * gram
            gram = np.exp(-m["gamma"] * np.maximum(squared, 0))
        kernel = gram @ m["coeff"] + m["base"]
        heads = []
        for i in range(3):
            h = (z * math.sqrt(z.shape[1])).astype(np.float32)
            for layer in (0, 3, 6):
                key = f"m{i}.{layer}."
                h = h @ m[key + "weight"].T + m[key + "bias"]
                if layer != 6:
                    h = torch.nn.functional.gelu(torch.from_numpy(h)).numpy()
            heads.append(h[:, int(m["k"])].astype(float) * m["sd"] + m["means"])
        weight = m["neural_weight"]
        return np.maximum((1 - weight) * kernel + weight * np.mean(heads, axis=0), 0)


def _same_region(a, b, hanging_a, hanging_b):
    size, other = a[2:] - a[:2], b[2:] - b[:2]
    overlap = np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
    shared = np.maximum(overlap, 0).prod() / min(size.prod(), other.prod())
    if shared >= 0.8:
        return True
    if hanging_a != hanging_b:
        return False
    if not hanging_a:
        # Overlapping folds, but never bridge a gap between two piles.
        return shared >= 0.15
    # OWLv2 can return individual hangers in addition to segments of a rail.
    aligned = overlap[1] >= 0.55 * max(size[1], other[1])
    adjacent = overlap[0] >= -0.2 * min(size[0], other[0])
    return (aligned and adjacent) or shared >= 0.35


def _regions(image, detections, *, split_tiers=False):
    boxes = []
    for raw, score, label in zip(
        detections["boxes"], detections["scores"], detections["labels"], strict=True
    ):
        if not np.isfinite(raw).all() or not math.isfinite(score):
            continue
        box = np.clip(raw, 0, [*image.size, *image.size])
        if min(box[2:] - box[:2]) >= 2:
            boxes.append((box, float(score), label in PROMPTS[4:]))

    # Start with large regions so fragments cannot become extra boxes merely
    # because they were detected with higher confidence than the complete rail.
    boxes.sort(key=lambda row: (row[0][2:] - row[0][:2]).prod(), reverse=True)
    regions = []
    for box, score, hanging in boxes:
        for index, (area, confidence, kind, members) in enumerate(regions):
            if _same_region(area, box, kind, hanging):
                merged = np.r_[np.minimum(area[:2], box[:2]), np.maximum(area[2:], box[2:])]
                if split_tiers and hanging:
                    members.append((box, score))
                regions[index] = (merged, max(score, confidence), kind, members)
                break
        else:
            regions.append((box, score, hanging, [(box, score)] if split_tiers and hanging else []))
    # Spend at most one additional crop per frame. Never emit both the
    # enclosing box and the two sections that replace it.
    for box, score, hanging, members in sorted(regions, key=lambda row: -row[1]):
        if split_tiers and hanging:
            pair = split_rail(box, members, image.size)
            if pair:
                yield from pair
                split_tiers = False
                continue
        yield box, score


class ClothingEstimator:
    def __init__(self, detector, head: ClothingHead, *, recover=True, split_tiers=False):
        if detector.model_name != "google/owlv2-base-patch16-ensemble":
            raise ValueError("The clothing checkpoint requires OWLv2 base patch16 ensemble")
        self.detector = detector
        self.head = head
        self.recover = recover
        # Experimental only. Two better crops can still overestimate quantity.
        self.split_tiers = split_tiers

    @torch.inference_mode()
    def estimate(self, crop) -> float:
        pixels = self.detector.processor.image_processor(
            images=crop, return_tensors="pt"
        ).pixel_values
        patches, vision = self.detector.model.image_embedder(
            pixel_values=pixels.to(self.detector.device)
        )
        return self._amount(patches, vision)

    def _amount(self, patches, vision) -> float:
        patches = patches.float().flatten(1, 2)
        v = torch.stack(
            [vision.last_hidden_state[:, 0].float(), patches.mean(1), patches.std(1)], 1
        )
        return float(self.head.amounts(v.cpu().numpy())[0])

    @torch.inference_mode()
    def _check_pile(self, crop):
        """Use the same vision pass for local detection and packing features."""
        detector = self.detector
        inputs = detector.processor(text=[PROMPTS[:4]], images=crop, return_tensors="pt")
        result = detector.model(**inputs.to(detector.device))
        hits = detector.processor.post_process_grounded_object_detection(
            outputs=result,
            target_sizes=torch.tensor([(crop.height, crop.width)], device=detector.device),
            threshold=0.25,
        )[0]
        score = 0.0
        for raw, value in zip(hits["boxes"].cpu().numpy(), hits["scores"].tolist(), strict=True):
            if not np.isfinite(raw).all() or not 0 < value <= 1:
                continue
            box = np.clip(raw, 0, [*crop.size, *crop.size])
            w, h = box[2:] - box[:2]
            if w > 0 and h > 0 and w * h >= 0.55 * crop.width * crop.height:
                score = max(score, value)
        amount = self._amount(result.image_embeds, result.vision_model_output)
        return amount, score

    def objects(self, image, image_id, detections, *, scene=None):
        regions = list(_regions(image, detections, split_tiers=self.split_tiers))
        provisional = not regions
        if provisional and self.recover and scene is not None:
            probe = pile_probe(scene, image.size, PROMPTS[:4])
            if probe:
                regions.append(probe)
        for box, score in regions:
            crop_score = 0.0
            check = provisional or (
                self.recover and scene is not None and competing_bedding(box, score, scene)
            )
            with image.crop(tuple(box)) as crop:
                try:
                    if check:
                        value, crop_score = self._check_pile(crop)
                    else:
                        value = self.estimate(crop)
                    amount = prediction(value)
                except (RuntimeError, ValueError, ArithmeticError):
                    logger.exception("[clothing] image=%s crop estimation failed", image_id)
                    amount = None
            if provisional and (amount is None or crop_score < MIN_PILE_CONFIRMATION):
                continue
            x, y, u, v = box.tolist()
            yield DetectedObject(
                image_id,
                "clothing",
                score,
                box.tolist(),
                ((x + u) / 2, (y + v) / 2),
                clothing=amount,
                clothing_crop_score=crop_score,
            )
