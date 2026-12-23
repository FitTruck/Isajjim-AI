"""No downloaded weights required for the serving-contract checks."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image

from ai.pipeline import FurniturePipeline, ImagePipeline
from ai.pipeline.clothing_amount import (
    PROMPTS,
    ClothingEstimator,
    ClothingHead,
    _regions,
    prediction,
)
from ai.pipeline.furniture_pipeline import _dims_mm
from ai.pipeline.owlv2_detection import Owlv2Detector, empty_detections


def test_no_3d_box_is_never_clamped_to_a_furniture_minimum():
    for value in (0.0, -4.0, float("nan"), float("inf")):
        obb = SimpleNamespace(width_m=1.8, depth_m=value, height_m=0.8)
        assert _dims_mm("sofa", obb)[:4] == (0.0, 0.0, 0.0, 0.0)


def test_model_version_and_calibrated_amounts_are_not_rounded_to_boxes():
    entry = prediction(0.47)
    assert entry["model"]
    assert entry["dan5"] == 0.47
    assert entry["post5"] == pytest.approx(0.52736, abs=1e-6)
    for invalid in (-1, 0, 1e-10, float("nan"), float("inf"), 99):
        assert prediction(invalid) is None


def test_incompatible_descriptor_or_checkpoint_is_rejected(tmp_path):
    invalid = tmp_path / "incorrect.npz"
    np.savez(invalid, size_cm=[47, 37, 33])
    with pytest.raises(ValueError, match="54"):
        ClothingHead(invalid)
    for features in (np.zeros((1, 3, 768)), np.ones((3, 768)), np.full((1, 3, 768), np.inf)):
        with pytest.raises(ValueError):
            ClothingHead.normalize(features)


def test_frozen_head_blends_normalized_kernel_and_three_networks(tmp_path):
    # A unit descriptor is one unit away from the zero reference, so
    # exp(-1) * e = 1. Each neural head outputs the training mean of 2.
    weights = {
        "size_cm": [54, 39, 34],
        "center": np.zeros(2304),
        "scale": 1.0,
        "ref": np.zeros((1, 2304)),
        "coeff": [np.e],
        "gamma": 1.0,
        "base": 0.0,
        "k": 0,
        "means": 2.0,
        "sd": 1.0,
        "neural_weight": 0.4,
    }
    for i in range(3):
        for layer in (0, 3, 6):
            key = f"m{i}.{layer}."
            weights[key + "weight"] = np.zeros((1, 2304 if layer == 0 else 1), np.float32)
            weights[key + "bias"] = np.zeros(1, np.float32)
    path = tmp_path / "test.npz"
    np.savez(path, **weights)
    detector = Mock(model_name="google/owlv2-base-patch16-ensemble", device="cpu")
    pixels = torch.ones(1, 3, 24, 24)
    detector.processor.image_processor.return_value.pixel_values = pixels
    detector.model.image_embedder.return_value = (
        torch.arange(4).view(1, 2, 2, 1).expand(1, 2, 2, 768),
        SimpleNamespace(last_hidden_state=torch.ones(1, 1, 768)),
    )
    estimator = ClothingEstimator(detector, ClothingHead(path))
    assert estimator.estimate(Image.new("RGB", (48, 48))) == pytest.approx(1.4)
    detector.model.image_embedder.assert_called_once_with(pixel_values=pixels)


def test_failed_crop_does_not_erase_the_next_clothing_region():
    detector = Mock(model_name="google/owlv2-base-patch16-ensemble")
    estimator = ClothingEstimator(detector, Mock())
    estimator.estimate = Mock(side_effect=[RuntimeError("embedding failed"), 0.6])
    detections = {
        "boxes": [[0, 0, 40, 45], [51, 1, 90, 44]],
        "labels": [PROMPTS[0]] * 2,
        "scores": [0.9, 0.7],
    }
    first, second = estimator.objects(Image.new("RGB", (100, 50)), 8, detections)
    assert first.clothing is None
    assert first.bbox_xyxy == [0, 0, 40, 45]
    assert second.clothing == prediction(0.6)


def test_model_shares_one_scene_pass_but_has_independent_suppression():
    detector = Owlv2Detector.__new__(Owlv2Detector)
    detector.device, detector.chunk_size = "cpu", 256
    detector.confidence, detector.nms_iou = 0.31, 0.5
    detector.prompts, detector.display_labels = ["a sofa"], ["sofa"]
    detector.model = Mock(
        return_value=SimpleNamespace(
            logits=torch.tensor([[[0.5, 0.6, 0.3]]]),
            pred_boxes=torch.tensor([[[0.3, 0.3, 0.2, 0.1]]]),
        )
    )
    detector.processor = Mock()
    detector.processor.return_value.to.return_value = {}

    def post(outputs, target_sizes, threshold):
        logits = outputs.logits[0]
        return [
            {
                "boxes": torch.tensor([[10.0, 10.0, 50.0, 30.0]]),
                "scores": logits.max(dim=1).values,
                "labels": logits.argmax(dim=1),
            }
        ]

    detector.processor.post_process_grounded_object_detection.side_effect = post
    result = detector.detect(Image.new("RGB", (100, 80)), clothing_prompts=["pile", "hanger"])
    detector.model.assert_called_once()
    assert result["labels"] == ["sofa"]
    assert result["scores"] == pytest.approx([0.5])
    assert result["clothing"]["scores"] == pytest.approx([0.6])


def test_two_distinct_clothing_groups_and_no_furniture_keep_their_own_regions():
    pipe = FurniturePipeline.__new__(FurniturePipeline)
    pipe.device = "cpu"
    pipe.detector = Mock(model_name="google/owlv2-base-patch16-ensemble")
    pipe.detector.detect.return_value = {
        **empty_detections(),
        "clothing": {
            "boxes": np.array(
                [[-2, 2, 83, 66], [20, 10, 42, 46], [110, 5, 198, 74], [220, 0, 240, 50]]
            ),
            "scores": np.array([0.93, 0.8, 0.76, 0.6]),
            "labels": [PROMPTS[0]] * 4,
        },
    }
    pipe.clothing = ClothingEstimator(pipe.detector, Mock())
    pipe.clothing.estimate = Mock(side_effect=[0.47, 0.0])
    result = pipe.process_pil(Image.new("RGB", (200, 100)), image_id=8)
    items = ImagePipeline.to_json_response([result])["results"][0]["objects"]
    assert [i["label"] for i in items] == ["clothing", "clothing"]
    assert [i["object_id"] for i in items] == ["8:0", "8:1"]
    assert [i["measurement_status"] for i in items] == ["ESTIMATED", "UNMEASURED"]
    assert items[0]["bbox_xyxy"] == [0, 2, 83, 66]
    assert items[0]["clothing"]["dan5"] == 0.47
    assert "clothing" not in items[1] and "width" not in items[1]


def test_group_adjacent_rail_segments_and_do_not_add_hooks_or_folded_items_to_the_rail():
    detections = {
        "boxes": [
            [10, 15, 130, 180],
            [139, 20, 241, 166],
            [249, 23, 336, 180],
            [54, 8, 70, 27],
            [190, 193, 256, 275],
            [264, 216, 319, 250],
        ],
        "scores": [0.43, 0.34, 0.36, 0.45, 0.37, 0.36],
        "labels": [PROMPTS[-1]] * 4 + [PROMPTS[0]] * 2,
    }
    crops = list(_regions(Image.new("RGB", (480, 320)), detections))
    assert len(crops) == 3
    assert sorted(box.tolist() for box, _ in crops) == [
        [10, 8, 336, 180],
        [190, 193, 256, 275],
        [264, 216, 319, 250],
    ]
