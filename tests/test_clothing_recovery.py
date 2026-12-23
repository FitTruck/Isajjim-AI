"""Photo-level regression cases for missed laundry. No model download required."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from PIL import Image

from ai.pipeline import FurniturePipeline
from ai.pipeline.clothing_amount import PROMPTS, ClothingEstimator, _regions
from ai.pipeline.owlv2_detection import Owlv2Detector, empty_detections


def detections(boxes, scores, label=PROMPTS[0]):
    return {"boxes": boxes, "scores": scores, "labels": [label] * len(boxes)}


def rails(boxes, scores):
    image = Image.new("RGB", (400, 400))
    found = detections(boxes, scores, PROMPTS[-1])
    return sorted((b.tolist(), s) for b, s in _regions(image, found, split_tiers=True))


def test_a_weak_wardrobe_box_cannot_swallow_two_supported_rows():
    upper = [10, 20, 210, 170]
    lower = [10, 210, 210, 380]
    wrapper = [10, 20, 210, 380]
    assert rails([wrapper, upper, lower], [0.3, 0.53, 0.48]) == [(upper, 0.53), (lower, 0.48)]
    assert rails([lower, upper, wrapper], [0.48, 0.53, 0.3]) == [(upper, 0.53), (lower, 0.48)]


def test_a_gap_between_hangers_is_not_proof_of_two_rails():
    a, b = [0, 20, 110, 210], [230, 20, 350, 210]
    wrapper = [0, 20, 350, 210]
    assert rails([a, b, wrapper], [0.47, 0.5, 0.27]) == [(wrapper, 0.5)]


@pytest.mark.parametrize(
    "second,score",
    [([120, 20, 350, 210], 0.28), ([230, 20, 350, 210], 0.65), ([230, 20, 350, 54], 0.27)],
)
def test_nearby_garments_strong_wrapper_or_small_hooks_keep_one_rail(second, score):
    wrapper = [0, 20, 350, 210]
    assert len(rails([[0, 20, 110, 210], second, wrapper], [0.47, 0.5, score])) == 1


def make_pipe(
    *, furniture, clothes, weak=None, crop_score=0.47, crop_box=(0, 0, 60, 60), amount=0.62
):
    pipe = FurniturePipeline.__new__(FurniturePipeline)
    pipe.device = "cpu"
    pipe._measure = Mock(return_value={})
    det = pipe.detector = Mock(model_name="google/owlv2-base-patch16-ensemble", device="cpu")
    det.detect.return_value = {**furniture, "clothing": clothes, "clothing_probe": weak}
    det.processor.return_value.to.return_value = {}
    det.model.return_value = SimpleNamespace(
        image_embeds=torch.ones(1, 2, 2, 768),
        vision_model_output=SimpleNamespace(last_hidden_state=torch.ones(1, 1, 768)),
    )
    det.processor.post_process_grounded_object_detection.return_value = [
        {"boxes": torch.tensor([crop_box]), "scores": torch.tensor([crop_score])}
    ]
    head = Mock()
    head.amounts.return_value = [amount]
    pipe.clothing = ClothingEstimator(det, head)
    return pipe


def run(pipe):
    return pipe.process_pil(Image.new("RGB", (100, 100)), image_id=13).objects


BOX = [5, 20, 65, 80]


def contested(**options):
    return make_pipe(
        furniture=detections([BOX], [0.65], "blanket"),
        clothes=detections([BOX], [0.35]),
        **options,
    )


def test_verified_pile_replaces_bedding_once_and_reuses_crop_features():
    pipe = contested()
    (item,) = run(pipe)
    assert item.label == "clothing" and item.confidence == 0.35
    assert item.bbox_xyxy == BOX
    assert item.observation(13, 0)["clothing"]["dan5"] == 0.62
    pipe.detector.model.assert_called_once()
    pipe.detector.model.image_embedder.assert_not_called()
    pipe.clothing.head.amounts.assert_called_once()


@pytest.mark.parametrize(
    "options", [{"crop_score": 0.34}, {"crop_box": (0, 0, 10, 10)}, {"amount": 0}]
)
def test_weak_small_or_unmeasured_crop_cannot_override_a_blanket(options):
    assert [x.label for x in run(contested(**options))] == ["blanket"]


def test_no_crop_recheck_on_uncontested_measurement():
    pipe = make_pipe(furniture=empty_detections(), clothes=detections([BOX], [0.5]))
    pipe.clothing.estimate = Mock(return_value=0.5)
    assert run(pipe)[0].clothing["dan5"] == 0.5
    pipe.detector.model.assert_not_called()


def missing(**options):
    return make_pipe(
        furniture=empty_detections(),
        clothes=empty_detections(),
        weak=detections([BOX, [70, 10, 100, 80]], [0.23, 0.18]),
        **options,
    )


def test_only_one_weak_pile_is_rechecked_and_it_keeps_its_scene_coordinates():
    pipe = missing()
    (item,) = run(pipe)
    assert item.label == "clothing" and item.bbox_xyxy == BOX
    assert item.center_xy == (35, 50)
    assert item.clothing["dan5"] == 0.62
    pipe.detector.model.assert_called_once()
    pipe._measure.assert_not_called()


@pytest.mark.parametrize("options", [{"crop_score": 0.29}, {"amount": float("nan")}])
def test_unconfirmed_hypothesis_does_not_add_inventory(options):
    pipe = missing(**options)
    assert run(pipe) == []
    pipe.detector.model.assert_called_once()


def test_crop_failure_leaves_the_previous_result_intact():
    for pipe, expected in [(contested(), ["blanket"]), (missing(), [])]:
        pipe.detector.model.side_effect = RuntimeError("out of memory")
        assert [x.label for x in run(pipe)] == expected
        pipe.detector.model.assert_called_once()


def test_a_weak_hit_coincident_with_furniture_cannot_create_a_pile():
    pipe = missing()
    result = pipe.detector.detect.return_value
    result.update(detections([BOX], [0.72], "armchair"))
    result["clothing_probe"] = detections([BOX], [0.2])
    assert [x.label for x in run(pipe)] == ["armchair"]
    pipe.detector.model.assert_not_called()


def test_only_weak_scene_scores_stay_separate_from_real_detections():
    detector = Owlv2Detector.__new__(Owlv2Detector)
    detector.device, detector.chunk_size = "cpu", 256
    detector.confidence, detector.nms_iou = 0.25, 0.5
    detector.prompts, detector.display_labels = ["a photo of a sofa"], ["sofa"]
    detector.processor = Mock()
    detector.processor.return_value.to.return_value = {}
    detector.model = Mock(
        return_value=SimpleNamespace(logits=torch.zeros(1, 1, 9), pred_boxes=torch.zeros(1, 1, 4))
    )
    weak = {
        "boxes": torch.tensor([BOX]),
        "scores": torch.tensor([0.21]),
        "labels": torch.tensor([0]),
    }
    none = {k: v[:0] for k, v in weak.items()}
    post = detector.processor.post_process_grounded_object_detection
    post.side_effect = [[weak], [none], [none], [none]]
    image = Image.new("RGB", (100, 100))
    result = detector.detect(image, clothing_prompts=PROMPTS, probe_missing=True)
    assert not result["clothing"]["labels"] and not result["labels"]
    assert result["clothing_probe"]["labels"] == PROMPTS[:1]
    detector.model.assert_called_once()
    normal = detector.detect(image, clothing_prompts=PROMPTS)
    assert "clothing_probe" not in normal
    assert post.call_args_list[0].kwargs["threshold"] == 0.12
    assert post.call_args_list[2].kwargs["threshold"] == 0.25


def test_experimental_tier_split_is_off_for_standard_quotes():
    wrapper = [0, 0, 90, 100]
    clothes = detections(
        [wrapper, [0, 0, 90, 42], [0, 52, 90, 100]], [0.3, 0.51, 0.49], PROMPTS[-1]
    )
    pipe = make_pipe(furniture=empty_detections(), clothes=clothes)
    pipe.clothing.estimate = Mock(return_value=1.2)
    assert [x.bbox_xyxy for x in run(pipe)] == [wrapper]
    pipe.clothing.estimate.assert_called_once()


def test_unmodified_baseline_can_be_replayed_without_a_crop_check():
    pipe = contested()
    pipe.clothing = ClothingEstimator(pipe.detector, Mock(), recover=False)
    pipe.clothing.estimate = Mock(return_value=0.5)
    assert [x.label for x in run(pipe)] == ["blanket"]
    pipe.detector.model.assert_not_called()


@pytest.mark.parametrize(
    "box, score, label",
    [
        ([0, 0, 100, 100], 0.19, PROMPTS[0]),
        ([1, 1, 8, 8], 0.18, PROMPTS[0]),
        ([0, 0, 11, 11], 0.17, PROMPTS[0]),
        (BOX, 0.12, PROMPTS[0]),
        (BOX, 0.2, PROMPTS[-1]),
        ([float("nan"), 4, 80, 75], 0.16, PROMPTS[0]),
    ],
)
def test_no_zoom_for_unusable_scene_candidates(box, score, label):
    pipe = missing()
    pipe.detector.detect.return_value["clothing_probe"] = detections([box], [score], label)
    assert run(pipe) == []
    pipe.detector.model.assert_not_called()


async def test_duplicate_uploads_keep_one_recovered_pile_and_one_crop_call(tmp_path):
    from ai.gpu.gpu_pool_manager import GPUPoolManager
    from ai.pipeline import ImagePipeline
    from api.services.analysis import analyze_images

    pipe = contested()
    pool = GPUPoolManager(["cpu"])
    await pool.initialize_pipelines(lambda device: pipe)
    file = tmp_path / "pile.png"
    Image.new("RGB", (100, 100)).save(file)
    observations = await analyze_images(pool, 5, [(i, str(file)) for i in (8, 9, 10)])
    frames = ImagePipeline.to_json_response(observations)["results"]
    assert [f["image_id"] for f in frames] == [8, 9, 10]
    items = [item for frame in frames for item in frame["objects"]]
    assert len(items) == 3
    assert len({item["object_id"] for item in items}) == 1
    assert all(item["clothing"]["dan5"] == 0.62 for item in items)
    assert all("clothing_crop_score" not in item for item in items)
    pipe.detector.detect.assert_called_once()
    pipe.detector.model.assert_called_once()


def test_infinite_zoom_coordinates_are_not_evidence_even_when_clipping_would_fill_the_crop():
    assert run(missing(crop_box=(0.0, 0.0, float("inf"), 60.0))) == []


def test_probe_cannot_weaken_matching_for_a_strong_blanket():
    pipe = contested(crop_score=0.4)
    pipe.detector.detect.return_value["scores"] = [0.9]
    assert [item.label for item in run(pipe)] == ["blanket"]


def test_empty_scene_without_a_candidate_never_guesses_a_box():
    pipe = make_pipe(furniture=empty_detections(), clothes=empty_detections())
    assert run(pipe) == []
    pipe.detector.model.assert_not_called()


def test_tier_experiment_needs_two_rows_and_an_actual_wrapper():
    import numpy as np

    from ai.pipeline.clothing_recovery import split_rail

    parent = np.array([0, 0, 100, 100])
    upper = np.array([0, 0, 90, 30])
    lower = np.array([0, 70, 90, 100])
    members = [(upper, 0.55), (lower, 0.49)]
    assert split_rail(parent, members, (100, 100)) is None
    assert split_rail(parent, members + [(np.array([20, 45, 70, 60]), 0.33)], (100, 100)) is None
    extra = (np.array([0, 67, 80, 93]), 0.39)
    result = split_rail(parent, [*members, extra, (parent, 0.26)], (100, 100))
    assert [score for _, score in result] == [0.55, 0.49]
