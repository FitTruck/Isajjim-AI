"""Reproduce the post-5 correction and held-out metrics with the frozen Danpra-5 study.

Run in a separate process with the research folder (patterns.py, recipes.py)
and the repository root on PYTHONPATH. No weights are updated.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

DAN5 = (54, 39, 34)
POST5 = (47, 37, 33)


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def repack(size, groups, pairs, *, include_individual=True):
    import patterns
    import recipes

    # The original folding simulator reads process-local dimensions and grid sizes.
    box = tuple(edge / 100 for edge in size)
    for module in (patterns, recipes):
        module.BOX = box
        module.NX, module.NY = (round(edge / patterns.GRID) for edge in box[:2])
    amounts = {}
    if include_individual:
        for name, items in groups.items():
            result = recipes.pack(items)
            assert 0 < result["last_cm"] <= size[2]
            amounts[name] = result["boxes"] - 1 + result["last_cm"] / size[2]
    joint = {(a, b): recipes.pack(groups[a] + groups[b])["boxes"] for a, b in pairs}
    return amounts, joint


def score(ground, estimated):
    diff = np.asarray(estimated) - np.asarray(ground)
    big = np.asarray(ground) >= 4
    return {
        "views": len(diff),
        "exact": int((diff == 0).sum()),
        "mae": float(np.abs(diff).mean()),
        "short": int((diff < 0).sum()),
        "extra": int((diff > 0).sum()),
        "large_views": int(big.sum()),
        "large_short": int((diff[big] < 0).sum()),
    }


def export_upper_rows(path, pairs, views, valid, counts):
    """One household per pre-shuffled, disjoint pair, keeping all nine views together."""
    pair_ids = {pair: i for i, pair in enumerate(pairs)}
    if len(pair_ids) != len(pairs) or len({g for pair in pairs for g in pair}) != 2 * len(pairs):
        raise ValueError("Each wardrobe must belong to one pair")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "source", "split", "home_id", "set_ids", "view_id", "category",
            "box_type", "actual_boxes", "expected_boxes", "expected_amount",
        ])
        for index, view in enumerate(views):
            a, b = view["a"], view["b"]
            pair_id = pair_ids[a, b]
            split = "calibration" if pair_id < len(pairs) // 2 else "test"
            view_id = f'{view["view_a"]}-{view["view_b"]}'
            for box, (truth, predicted, raw) in counts.items():
                writer.writerow([
                    "synthetic", split, f"pair-{pair_id + 1:02}", f"{a}|{b}", view_id,
                    "clothes", box, truth[index], predicted[index] if valid[index] else "",
                    f"{raw[index] / 1_000_000:.6f}" if valid[index] else "",
                ])


def evaluate(data, study, upper_csv=None):
    import patterns

    from ai.pipeline.clothing_amount import POST5_SCALE, ClothingHead, prediction

    records = [json.loads(s) for s in (data / "wardrobes.jsonl").read_text().splitlines()]
    groups = {r["group"]: [patterns.Item(**item) for item in r["items"]] for r in records}
    train = [r["group"] for r in records if r["split"] == "train"]
    test = {r["group"] for r in records if r["split"] == "test"}
    pairs = [(r["a"], r["b"]) for r in rows(study / "pairs.csv")]
    assert len(groups) == len(records) == 472 and len(train) == 295
    assert len(test) == 2 * len(pairs) == 118 and {name for pair in pairs for name in pair} == test
    assert not test.intersection(train)
    dan, dan_truth = repack(DAN5, groups, pairs)
    catalog = [r for r in rows(data / "catalog.csv") if r["split"] != "transfer"]
    assert {r["group"] for r in catalog} == set(groups)
    for r in catalog:
        # The original wardrobe records predate the 54 x 39 x 34 cm labels.
        expected = int(r["boxes"]) - 1 + float(r["last_cm"]) / DAN5[2]
        assert math.isclose(dan[r["group"]], expected, abs_tol=1e-7)
    post, post_truth = repack(POST5, groups, pairs)
    x = np.array([dan[g] for g in train])
    y = np.array([post[g] for g in train])
    scale = float(x @ y / (x @ x))
    assert math.isclose(POST5_SCALE, scale, rel_tol=1e-10)

    head = ClothingHead(data / "danpra5.npz")
    inputs = {}
    for r in rows(data / "predictions.csv"):
        if r["split"] != "test":
            continue
        assert r["group"] in test
        with np.load(data / "features" / (r["id"] + ".npz"), allow_pickle=False) as features:
            inputs[r["group"], r["style"]] = features["v"]
    assert len(inputs) == 3 * len(test)
    values = head.amounts(np.stack(list(inputs.values())))
    amounts = dict(zip(inputs, values, strict=True))
    errors, truth, alt, predictions, corrected, volume = [], [], [], [], [], []
    seen, available = set(), []
    raw = {"dan5": [], "post5": []}
    views = rows(study / "views.csv")
    for r in views:
        a, b = r["a"], r["b"]
        key = (a, b, r["view_a"], r["view_b"])
        assert key not in seen and dan_truth[a, b] == int(r["joint"])
        seen.add(key)
        first, second = amounts[a, key[2]], amounts[b, key[3]]
        errors.extend([abs(first - float(r["amount_a"])), abs(second - float(r["amount_b"]))])
        # Match the wire format and the integer-millionths summation in the app.
        parts = [prediction(float(v)) for v in (first, second)]
        # The original study includes clamped zero regressions. Reproduce that
        # baseline on all views, and report the serving subset separately.
        available.append(all(parts))
        if not all(parts):
            assert all(v == 0 or p is not None for v, p in zip((first, second), parts, strict=True))
        for attr, output in (("dan5", predictions), ("post5", corrected)):
            total = sum(round(p[attr] * 1_000_000) for p in parts if p is not None)
            raw[attr].append(total)
            output.append(math.ceil(total / 1_000_000))
        volume.append(math.ceil((first + second) * math.prod(DAN5) / math.prod(POST5)))
        truth.append(dan_truth[a, b])
        alt.append(post_truth[a, b])
    assert len(seen) == len(pairs) * 9 and max(errors) < 1e-5
    valid = np.array(available)
    if upper_csv is not None:
        export_upper_rows(upper_csv, pairs, views, valid, {
            "DAN_PLASTIC_BOX_5": (truth, predictions, raw["dan5"]),
            "BOX_5": (alt, corrected, raw["post5"]),
        })
    return {
        "training_bundles": len(train),
        "held_out_pairs": len(pairs),
        "descriptors": len(inputs),
        "max_prediction_delta": float(max(errors)),
        "post5_scale": scale,
        "all_views_including_zero": {
            "dan5": score(truth, predictions),
            "post5_raw_dan5": score(alt, predictions),
            "post5_volume_ratio": score(alt, volume),
            "post5": score(alt, corrected),
        },
        "unmeasured_views": int((~valid).sum()),
        "complete_views": {
            "dan5": score(np.array(truth)[valid], np.array(predictions)[valid]),
            "post5": score(np.array(alt)[valid], np.array(corrected)[valid]),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--upper-csv", type=Path, help="Write grouped calibration/test inputs")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.data_dir, args.study_dir, args.upper_csv), indent=2))
