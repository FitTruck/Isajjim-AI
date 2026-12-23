"""Forward check on new synthetic households. See docs/boxer/packing-upper.md.

Run 'generate' before the external renderer, 'predict' on the frozen vision
model, and 'export' after all renders have finished. No network or training.
"""

import argparse
import csv
import json
import os
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Cohort:
    seeds: range
    shuffle_seed: int
    prefix: str


FORWARD = Cohort(range(590, 826), 20261221, "new")
CONFIRM = Cohort(range(826, 1062), 20261222, "confirm")
STYLES = ("pile", "scatter", "hanger")
REFERENCE_IMAGES = ("w0000_pile", "w0058_hanger", "w0160_scatter", "w0257_pile")


def generate(work, cohort=FORWARD):
    from recipes import make_group

    with (work / "wardrobes.jsonl").open("x", encoding="utf-8") as stream:
        for seed in cohort.seeds:
            group = make_group(seed)
            group["split"] = "holdout"
            print(json.dumps(group, separators=(",", ":")), file=stream)


def load_groups(work, cohort=FORWARD):
    records = [
        json.loads(line)
        for line in (work / "wardrobes.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if [(r["group"], r["seed"], r["split"]) for r in records] != [
        (f"w{i:04d}", i, "holdout") for i in cohort.seeds
    ]:
        raise ValueError("Incomplete or unexpected holdout assignments")
    return {record["group"]: record["items"] for record in records}


def pairs(groups, cohort=FORWARD):
    names = sorted(groups)
    np.random.default_rng(cohort.shuffle_seed).shuffle(names)
    return list(zip(names[::2], names[1::2], strict=True))


def predict(work, data, device, cohort=FORWARD):
    import torch
    from PIL import Image

    from boxer.clothing_amount import ClothingEstimator, ClothingHead, prediction
    from boxer.owlv2_detection import Owlv2Detector

    torch.set_num_threads(3)
    groups = load_groups(work, cohort)
    head = ClothingHead(data / "danpra5.npz")
    detector = Owlv2Detector(
        device=device, model_name="google/owlv2-base-patch16-ensemble"
    )
    estimator = ClothingEstimator(detector, head)
    # A changed resize or input normalization can invalidate a learned upper bound.
    for name in REFERENCE_IMAGES:
        with Image.open(data.parent / "images" / f"{name}.png") as img:
            current = estimator.estimate(img.convert("RGB"))
        with np.load(data / "features" / f"{name}.npz", allow_pickle=False) as features:
            reference = head.amounts(features["v"][None])[0]
        if not np.isclose(current, reference, rtol=0, atol=1e-4):
            raise ValueError(
                f"OWLv2 reference mismatch on {name}: {current} vs {reference}"
            )
        print(f"verified {name} delta={abs(current - reference):.7f}", flush=True)

    path = work / "amounts.jsonl"
    completed = set(load_amounts(path)) if path.exists() else set()
    if completed.difference(f"{g}_{s}" for g, s in product(groups, STYLES)):
        raise ValueError("Unexpected previous predictions for this cohort")
    started = time.monotonic()
    with path.open("a", encoding="utf-8") as stream:
        for index, (group, style) in enumerate(product(groups, STYLES), 1):
            name = f"{group}_{style}"
            if name in completed:
                continue
            with Image.open(work / "images" / f"{name}.png") as img:
                amount = prediction(estimator.estimate(img.convert("RGB")))
            print(json.dumps({"id": name, "amount": amount}), file=stream, flush=True)
            if index % 12 == 0:
                print(
                    f"{index} / {len(groups) * len(STYLES)} in {time.monotonic() - started:.1f}s",
                    flush=True,
                )


def load_amounts(path):
    from boxer.clothing_amount import MODEL_VERSION, POST5_SCALE

    amounts = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        key = record["id"]
        if key in amounts:
            raise ValueError(f"Duplicate prediction {key}")
        value = record["amount"]
        if value is not None:
            if not isinstance(value, dict) or value.get("model") != MODEL_VERSION:
                raise ValueError(f"Unexpected model for {key}")
            dan, post = value.get("dan5"), value.get("post5")
            # Both values were rounded separately before writing six decimal places.
            if (
                not all(
                    type(v) in (float, int) and 0 < v <= 100 and round(v, 6) == v
                    for v in (dan, post)
                )
                or abs(post - dan * POST5_SCALE) > (1 + POST5_SCALE) * 0.5e-6 + 1e-12
            ):
                raise ValueError(f"Invalid amounts for {key}")
        amounts[key] = value
    return amounts


def expected_amount(first, second, spec):
    if first is None or second is None:
        return {"expected_boxes": "", "expected_amount": ""}
    total = round(first[spec] * 1_000_000) + round(second[spec] * 1_000_000)
    return {
        "expected_boxes": (total + 999_999) // 1_000_000,
        "expected_amount": f"{total / 1_000_000:.6f}",
    }


def export(work, source, dest, cohort=FORWARD):
    import patterns

    from scripts.boxer.eval_clothing_packing import DAN5, POST5, repack

    groups = {
        name: [patterns.Item(**item) for item in items]
        for name, items in load_groups(work, cohort).items()
    }
    cases = pairs(groups, cohort)
    amounts = load_amounts(work / "amounts.jsonl")
    if set(amounts) != {f"{g}_{s}" for g, s in product(groups, STYLES)}:
        raise ValueError("Missing or unexpected holdout predictions")
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if "expected_amount" not in (reader.fieldnames or []):
            raise ValueError("Re-export calibration with the expected_amount column")
        calibration = [row for row in reader if row["split"] == "calibration"]
        fields = reader.fieldnames
    if not calibration or any(
        row["source"] != "synthetic"
        or set(row["set_ids"].split("|")).intersection(groups)
        for row in calibration
    ):
        raise ValueError("Calibration must consist of disjoint synthetic sets")
    # Only the joint count is needed. Do not re-fit a scale from the new groups.
    truth = {
        key: repack(size, groups, cases, include_individual=False)[1]
        for key, size in (("dan5", DAN5), ("post5", POST5))
    }
    with dest.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(calibration)
        for index, (a, b) in enumerate(cases, 1):
            for left, right in product(STYLES, repeat=2):
                for spec, box in (("dan5", "DAN_PLASTIC_BOX_5"), ("post5", "BOX_5")):
                    writer.writerow(
                        {
                            "source": "synthetic",
                            "split": "test",
                            "home_id": f"{cohort.prefix}-{index:03}",
                            "view_id": f"{left}-{right}",
                            "set_ids": f"{a}|{b}",
                            "category": "clothes",
                            "box_type": box,
                            "actual_boxes": truth[spec][a, b],
                            **expected_amount(
                                amounts[f"{a}_{left}"], amounts[f"{b}_{right}"], spec
                            ),
                        }
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["generate", "predict", "export"])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cohort", choices=["forward", "confirm"], default="forward")
    args = parser.parse_args()
    cohort = CONFIRM if args.cohort == "confirm" else FORWARD
    args.work.mkdir(exist_ok=True, parents=True)
    if args.action == "generate":
        generate(args.work, cohort)
    elif args.action == "predict":
        if not args.data_dir:
            parser.error("--data-dir is required for prediction")
        os.environ["HF_HUB_OFFLINE"] = "1"
        predict(args.work, args.data_dir, args.device, cohort)
    else:
        if not args.source or not args.dest:
            parser.error("--source and --dest are required for export")
        export(args.work, args.source, args.dest, cohort)


if __name__ == "__main__":
    main()
