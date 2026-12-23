"""Paired localization test on one annotated clothing area per photo."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image, ImageOps

from ai.pipeline.base import DetectedObject
from ai.pipeline.clothing_amount import (
    PROMPTS,
    ClothingEstimator,
    ClothingHead,
    _regions,
)
from ai.pipeline.clothing_recovery import pile_probe
from ai.pipeline.distinct_cargo import competing_bedding, distinct_cargo, iou
from ai.pipeline.owlv2_detection import Owlv2Detector


def evaluate(name, split, kind, target, old, new, route):
    """Count a frame only once, including when several crops cover its label."""
    row = {"id": name, "split": split, "kind": kind, "route": route}
    for stage, boxes in (("before", old), ("after", new)):
        score = None if target is None else max((iou(b, target) for b in boxes), default=0.0)
        row[f"count_{stage}"] = len(boxes)
        row[f"iou_{stage}"] = score
        row[f"hit_{stage}"] = None if score is None else int(score >= 0.5)
    return row


def summarize(rows):
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate photo id")
    positive = [r for r in rows if r["kind"] != "negative"]
    negative = [r for r in rows if r["kind"] == "negative"]
    return {
        "positive": len(positive),
        "hits_before": sum(r["hit_before"] for r in positive),
        "hits_after": sum(r["hit_after"] for r in positive),
        "recovered": sum(r["hit_after"] > r["hit_before"] for r in positive),
        "lost": sum(r["hit_after"] < r["hit_before"] for r in positive),
        "empty_before": sum(not r["count_before"] for r in positive),
        "empty_after": sum(not r["count_after"] for r in positive),
        "negative": len(negative),
        "false_before": sum(r["count_before"] > 0 for r in negative),
        "false_after": sum(r["count_after"] > 0 for r in negative),
        "new_false": sum(not r["count_before"] and r["count_after"] > 0 for r in negative),
        "regions_before": sum(r["count_before"] for r in rows),
        "regions_after": sum(r["count_after"] for r in rows),
        "probes": sum(r["route"] == "probe" for r in rows),
        "bedding_checks": sum(r["route"] == "bedding" for r in rows),
    }


def _furniture(scene):
    return [
        DetectedObject(None, label, float(score), list(map(float, box)), (0, 0))
        for label, box, score in zip(scene["labels"], scene["boxes"], scene["scores"], strict=True)
    ]


def baseline(image, scene):
    """The original tie break needs geometry and scene scores only."""
    objects = _furniture(scene)
    regions = list(_regions(image, scene["clothing"]))
    objects.extend(
        DetectedObject(None, "clothing", score, box.tolist(), (0, 0)) for box, score in regions
    )
    old = [o.bbox_xyxy for o in distinct_cargo(objects) if o.label == "clothing"]
    route = "unchanged"
    if any(competing_bedding(box, score, scene) for box, score in regions):
        route = "bedding"
    elif not regions and pile_probe(scene, image.size, PROMPTS[:4]) is not None:
        route = "probe"
    return old, route


def reference(row, size, offset=(0, 0)):
    if row["kind"] == "negative":
        return None
    coords = [float(row[k]) for k in ("x1", "y1", "x2", "y2")]
    x, y, u, v = coords
    if not (0 <= x < u <= 1 and 0 <= y < v <= 1):
        raise ValueError(f"Invalid reference for {row['id']}")
    return [offset[i % 2] + size[i % 2] * value for i, value in enumerate(coords)]


def scaled(image):
    """Controlled size perturbation. This is not a new room photograph."""
    image.thumbnail((256, 256), Image.Resampling.LANCZOS)
    view = Image.new("RGB", (1024, 1024), (127, 127, 127))
    view.paste(image, (384, 384))
    return view


def measure(args):
    torch.set_num_threads(4)
    detector = Owlv2Detector(device=args.device)
    estimator = ClothingEstimator(detector, ClothingHead(args.head))
    seen = set()
    for manifest, root in args.dataset:
        root = root.resolve()
        with manifest.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if args.small and not (
                    row["kind"] == "negative" or (row["kind"] == "pile" and row["split"] != "dev")
                ):
                    continue
                path = (root / row["local_file"]).resolve()
                if not path.is_relative_to(root):
                    raise ValueError("Photo outside dataset")
                sha = hashlib.sha256(path.read_bytes()).hexdigest()
                if sha != row["sha256"] or sha in seen:
                    raise ValueError(f"Duplicate or modified photo {row['id']}")
                seen.add(sha)
                with Image.open(path) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                if image.size != (int(row["width"]), int(row["height"])):
                    raise ValueError(f"Unexpected dimensions for {row['id']}")
                view = scaled(image) if args.small else image
                target = reference(row, image.size, (384, 384) if args.small else (0, 0))
                scene = detector.detect(
                    view, clothing_prompts=PROMPTS, probe_missing=args.probe_missing
                )
                old, route = baseline(view, scene)
                # Skip quantity inference if it cannot affect localization.
                new = old
                if route != "unchanged":
                    clothes = estimator.objects(view, None, scene["clothing"], scene=scene)
                    new = [
                        o.bbox_xyxy
                        for o in distinct_cargo([*_furniture(scene), *clothes])
                        if o.label == "clothing"
                    ]
                yield {
                    "name": row["id"],
                    "split": row["split"],
                    "kind": row["kind"],
                    "target": target,
                    "old": old,
                    "new": new,
                    "route": route,
                }


def report(records, out):
    rows = [evaluate(**r) for r in records]
    if not rows:
        raise ValueError("No records to score")
    stats = {"total": summarize(rows)}
    for split in sorted({r["split"] for r in rows}):
        cases = [r for r in rows if r["split"] == split]
        stats[split] = summarize(cases)
        for kind in ("pile", "closet"):
            stats[f"{split}_{kind}"] = summarize([r for r in cases if r["kind"] == kind])
    out.mkdir(parents=True, exist_ok=True)
    with (out / "cases.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    return stats["total"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--replay", type=Path)
    source.add_argument("--dataset", type=Path, nargs=2, action="append", metavar=("CSV", "ROOT"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--head", type=Path)
    parser.add_argument("--small", action="store_true")
    parser.add_argument(
        "--probe-missing", action="store_true", help="Test one weak candidate on empty frames"
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.replay:
        if args.small or args.probe_missing:
            parser.error("Image options cannot be applied during replay")
        records = [json.loads(line) for line in args.replay.read_text().splitlines()]
    else:
        if not args.head:
            parser.error("--head is required for image inference")
        records = list(measure(args))
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "regions.jsonl").open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, allow_nan=False) + "\n")
    print(json.dumps(report(records, args.out)))


if __name__ == "__main__":
    main()
