"""Behavior of the optional representative crop ranker."""

import numpy as np
import pytest

from ai.pipeline.clothing_groups import select_clothing_group


def ranked(boxes, scores, tags, size=(100, 100)):
    return select_clothing_group(
        boxes, scores, tags, strategy="ranked", image_size=size
    )


def test_no_detection_or_zero_area():
    assert ranked([], [], []) is None
    assert ranked([[0, 0, 0, 7]], [0.68], ["pile"]) is None


def test_single_detection_keeps_input_coordinates_and_index():
    g = ranked([[2, 2, 2, 3], [10, 10, 50, 70]], [0.8, 0.5], ["pile", "hanging"])
    assert g.xyxy == (10, 10, 50, 70)
    assert g.members == (1,) and g.anchor == 1


def test_adjacent_row_and_not_other_tier():
    boxes = [[10, 10, 50, 47], [48, 12, 90, 46], [16, 62, 39, 95]]
    result = ranked(boxes, [0.6, 0.58, 0.3], ["hanging"] * 3)
    assert result.xyxy == (10, 10, 90, 47)
    assert result.members == (0, 1)


def test_pile_fragments_form_one_region():
    g = ranked([[3, 10, 46, 75], [43, 25, 89, 90]], [0.52, 0.45], ["pile", "pile"])
    assert g.members == (0, 1)
    assert g.xyxy == (3, 10, 89, 90)


def test_separate_rows_never_create_vertical_rail_union():
    g = ranked([[5, 5, 94, 46], [5, 52, 94, 94]], [0.62, 0.45], ["hanging", "hanging"])
    assert len(g.members) == 1


def test_scale_and_order_invariance():
    boxes = np.array([[8, 12, 47, 52], [45, 11, 83, 54], [47, 79, 81, 91]], dtype=float)
    val = np.array([0.47, 0.45, 0.29])
    tags = ["hanging"] * 3
    a = ranked(boxes, val, tags)
    b = ranked(boxes[::-1] * [3, 2, 3, 2], val[::-1], tags, (300, 200))
    np.testing.assert_allclose(np.array(a.xyxy) * [3, 2, 3, 2], b.xyxy)


@pytest.mark.parametrize(
    "size", [(100, 0), (np.nan, 100), (50, 50), (-1, 10), None, (100,)]
)
def test_invalid_frame_rejected(size):
    with pytest.raises(ValueError):
        ranked([[10, 10, 90, 90]], [0.5], ["hanging"], size)


@pytest.mark.parametrize("width", [100, 300])
def test_gap_boundary_is_inclusive(width):
    result = ranked(
        [[0, 1, 20, 31], [26, 1, 46, 31]],
        [0.55, 0.55],
        ["hanging", "hanging"],
        (width, 100),
    )
    assert result.members == (0, 1)


def test_two_strong_pile_votes_ignore_weaker_hanger():
    result = ranked(
        [[0, 10, 25, 25], [30, 10, 55, 28], [0, 65, 90, 95]],
        [0.5, 0.5, 0.4],
        ["pile", "pile", "hanging"],
    )
    assert result.members == (0, 1)
    assert result.xyxy == (0, 10, 55, 28)


def test_disconnected_piles_do_not_form_one_unbounded_rectangle():
    result = ranked([[5, 10, 24, 32], [70, 68, 95, 96]], [0.6, 0.5], ["pile"] * 2)
    assert len(result.members) == 1


def test_pile_connected_component_retains_all_branches():
    boxes = [[20, 20, 65, 65], [5, 24, 22, 57], [64, 48, 83, 72], [22, 3, 49, 22]]
    group = ranked(boxes, [0.6, 0.45, 0.45, 0.4], ["pile"] * 4)
    assert group.members == (0, 1, 2, 3)
    assert group.xyxy == (5, 3, 83, 72)


def test_closeup_rail_can_span_several_disjoint_shirt_fragments():
    boxes = [[0, 15, 28, 100], [46, 14, 67, 100], [89, 17, 100, 99]]
    group = ranked(boxes, [0.46, 0.4, 0.35], ["hanging"] * 3)
    assert group.xyxy == (0, 14, 100, 100)
    assert group.members == (0, 1, 2)
