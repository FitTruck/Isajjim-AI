"""The score concerns one annotated area, not all objects or packing accuracy."""

import pytest

from scripts.boxer.eval_clothing_recovery import evaluate, summarize


def area(name, target, old, new):
    return evaluate(name, "confirm", "pile" if target else "negative", target, old, new, "crop")


def test_measure_one_reference_once_and_count_negative_frames_separately():
    box = [12, 12, 88, 88]
    partial = [12, 12, 50, 88]
    wrong = [0, 0, 10, 10]
    rows = [
        area("a", box, [], [partial, box]),
        area("b", box, [wrong], []),
        area("c", None, [], [wrong, box]),
        area("d", None, [wrong], []),
    ]
    stats = summarize(rows)
    assert stats["positive"] == 2
    assert stats["hits_before"] == 0
    assert stats["hits_after"] == stats["recovered"] == 1
    assert stats["negative"] == 2
    assert stats["false_before"] == stats["false_after"] == 1
    assert stats["new_false"] == 1
    assert stats["lost"] == 0


def test_use_unrounded_iou_and_reject_duplicates():
    row = area("a", [0, 0, 1, 1], [[0, 0, 1, 0.5]], [[0, 0, 1, 0.49999999]])
    assert summarize([row])["lost"] == 1
    with pytest.raises(ValueError, match="Duplicate"):
        summarize([row, row])


def test_command_replays_both_photo_sizes_and_preserves_truth(tmp_path, monkeypatch):
    import csv
    import hashlib
    import json
    import sys
    from unittest.mock import Mock

    from PIL import Image

    import scripts.boxer.eval_clothing_recovery as experiment
    from boxer.clothing_amount import PROMPTS
    from common.base import DetectedObject

    source = tmp_path / "outfit.jpg"
    Image.new("RGB", (512, 384)).save(source)
    manifest = tmp_path / "labels.csv"
    row = {
        "id": "x",
        "local_file": source.name,
        "split": "test",
        "kind": "pile",
        "x1": 0,
        "y1": 0,
        "x2": 1,
        "y2": 1,
        "width": 512,
        "height": 384,
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }
    with manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        writer.writeheader()
        writer.writerow(row)
    model = Mock()
    estimator = Mock()
    monkeypatch.setattr(experiment, "Owlv2Detector", Mock(return_value=model))
    monkeypatch.setattr(experiment, "ClothingHead", Mock())
    monkeypatch.setattr(experiment, "ClothingEstimator", Mock(return_value=estimator))
    monkeypatch.setattr(experiment.torch, "set_num_threads", Mock())
    for mode, box in [("normal", [0, 0, 512, 384]), ("small", [384, 384, 640, 576])]:
        model.detect.return_value = {
            "boxes": [box],
            "labels": ["blanket"],
            "scores": [0.5],
            "clothing": {"boxes": [box], "labels": [PROMPTS[0]], "scores": [0.3]},
        }
        estimator.objects.return_value = [
            DetectedObject(
                None, "clothing", 0.3, box, (0, 0), clothing={"dan5": 0.4}, clothing_crop_score=0.7
            )
        ]
        out = tmp_path / mode
        argv = [
            "audit",
            "--dataset",
            str(manifest),
            str(tmp_path),
            "--head",
            "fixture",
            "--out",
            str(out),
        ]
        monkeypatch.setattr(sys, "argv", argv + (["--small"] if mode == "small" else []))
        experiment.main()
        assert json.loads((out / "summary.json").read_text())["test"]["recovered"] == 1
        assert json.loads((out / "regions.jsonl").read_text())["target"] == box
        replay = tmp_path / f"{mode}-copy"
        monkeypatch.setattr(
            sys, "argv", ["audit", "--replay", str(out / "regions.jsonl"), "--out", str(replay)]
        )
        experiment.main()
        for name in ("cases.csv", "summary.json"):
            assert (out / name).read_bytes() == (replay / name).read_bytes()
    assert model.detect.call_count == 2


def test_negative_label_is_not_an_empty_positive_region():
    from scripts.boxer.eval_clothing_recovery import reference

    assert reference({"kind": "negative"}, (640, 480)) is None
    with pytest.raises(ValueError, match="reference"):
        reference({"id": "x", "kind": "pile", "x1": 0.3, "x2": 0.2, "y1": 0, "y2": 1}, (100, 100))
