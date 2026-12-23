"""Post-NMS selection tests with no inference or downloads."""

import numpy as np
import pytest

from ai.pipeline.clothing_groups import select_clothing_group


def test_empty_or_clipped_detections_do_not_create_a_group():
    assert select_clothing_group([], [], []) is None
    assert select_clothing_group(np.empty((0, 4)), [], []) is None
    assert select_clothing_group([[0, 0, 0, 1]], [0.9], ["pile"]) is None


def test_touching_shirts_are_grouped_without_the_other_rail():
    boxes = np.array([[1, 1, 7, 9], [7, 1, 11, 9], [2, 10, 9, 17]], dtype=np.float32)
    group = select_clothing_group(boxes, [0.5, 0.6, 0.3], ["hanging"] * 3)
    assert group.xyxy == (1, 1, 11, 9)
    assert group.members == (0, 1)
    assert group.anchor == 0
    assert boxes[0, 2] == 7


def test_vertical_join_is_reserved_for_piles():
    boxes = [[0, 0, 40, 25], [0, 24, 40, 48]]
    result = select_clothing_group(boxes, [0.5, 0.4], ["pile"] * 2)
    assert result.xyxy == (0, 0, 40, 48)
    for kinds in (["hanging"] * 2, ["hanging", "pile"]):
        result = select_clothing_group(boxes, [0.5, 0.4], kinds)
        assert result.xyxy == (0, 0, 40, 25)


def test_no_chain_through_a_small_middle_box():
    boxes = [[0, 0, 10, 10], [10, 0, 13, 10], [13, 0, 23, 10]]
    group = select_clothing_group(boxes, [0.8, 0.5, 0.3], ["hanging"] * 3, gap=0.1)
    assert group.members == (0, 1)
    assert group.xyxy == (0, 0, 13, 10)


@pytest.mark.parametrize("scale", [1, 100])
def test_equal_area_neighbors_survive_coordinate_roundoff(scale):
    boxes = np.array([[10, 0, 20, 40], [20, 0, 30, 40], [30, 0, 40, 40]])
    group = select_clothing_group(boxes / scale, [0.5, 0.55, 0.5], ["hanging"] * 3)
    assert group.members == (0, 1, 2)


def test_overlapping_pile_fragments_and_mixed_horizontal_labels():
    boxes = [[4, 0, 14, 10], [0, 6, 6, 10]]
    group = select_clothing_group(boxes, [0.6, 0.5], ["pile", "pile"])
    assert group.xyxy == (0, 0, 14, 10)
    group = select_clothing_group(
        [[0, 0, 10, 20], [8, 3, 18, 20]], [0.7, 0.5], ["hanging", "pile"]
    )
    assert group.members == (0, 1)


def test_nested_duplicate_and_distant_outlier():
    boxes = [[0, 0, 1, 1], [10, 10, 50, 46], [11, 11, 30, 40]]
    scores = [0.9, 0.7, 0.6]
    kinds = ["pile"] * 3
    group = select_clothing_group(boxes, scores, kinds)
    assert group.xyxy == (10, 10, 50, 46)
    assert group.anchor == 1
    duplicate = select_clothing_group(
        boxes + [boxes[2]], scores + [0.6], kinds + ["pile"]
    )
    assert duplicate.xyxy == group.xyxy


def test_scale_permutation_and_original_indices_after_clipping():
    boxes = np.array([[8, 2, 8, 5], [0, 0, 30, 30], [28, 0, 50, 30]])
    scores = np.array([0.8, 0.5, 0.6])
    selected = select_clothing_group(boxes, scores, ["hanging"] * 3)
    assert selected.members == (1, 2)
    scale = np.array([100, 200, 100, 200])
    other = select_clothing_group(boxes[::-1] / scale, scores[::-1], ["hanging"] * 3)
    np.testing.assert_allclose(np.array(other.xyxy) * scale, selected.xyxy)


@pytest.mark.parametrize(
    "box, scores, kinds",
    [
        ([0, 0, 1], [0.5], ["pile"]),
        ([0, 0, 1, 1], [], ["pile"]),
        ([0, 0, 1, 1], [0.4], ["chair"]),
        ([0, 0, 1, np.inf], [0.4], ["hanging"]),
        ([0, 0, 1, 1], [np.nan], ["hanging"]),
        ([0, 0, 1, 1], [1.1], ["hanging"]),
        ([1, 1, 0, 0], [0.3], ["pile"]),
    ],
)
def test_bad_inputs(box, scores, kinds):
    with pytest.raises(ValueError):
        select_clothing_group([box], scores, kinds)


def test_single_pile_uses_only_pile_queries_when_largest_is_pile():
    result = select_clothing_group(
        [[0, 0, 6, 4], [7, 4, 10, 8], [20, 11, 25, 14], [80, 0, 80, 3]],
        [0.3, 0.4, 0.8, 0.7],
        ["pile", "pile", "hanging", "pile"],
        strategy="single_pile",
    )
    assert result.xyxy == (0, 0, 10, 8)
    assert result.anchor == 0
    assert result.members == (0, 1)


def test_single_pile_preserves_dominant_rail_and_abstains_without_boxes():
    result = select_clothing_group(
        [[0, 0, 2, 3], [4, 0, 14, 10], [14, 0, 20, 10]],
        [0.9, 0.5, 0.6],
        ["pile", "hanging", "hanging"],
        strategy="single_pile",
    )
    assert result.members == (1,)
    assert result.xyxy == (4, 0, 14, 10)
    assert select_clothing_group([], [], [], strategy="single_pile") is None
    with pytest.raises(ValueError):
        select_clothing_group([], [], [], strategy="invalid")


@pytest.mark.parametrize("scale", [1, 100])
def test_single_pile_tied_areas_prefer_the_stronger_prompt(scale):
    boxes = np.array([[10, 0, 20, 10], [20, 0, 30, 10], [30, 0, 40, 10]])
    result = select_clothing_group(
        boxes / scale,
        [0.8, 0.5, 0.3],
        ["pile", "pile", "hanging"],
        strategy="single_pile",
    )
    assert result.members == (0, 1)
    assert result.anchor == 0
