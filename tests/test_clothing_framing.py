import pytest
from ai.pipeline.clothing_framing import assess_clothing_framing as assess


def test_empty_and_degenerate():
    for b in ([], [[0, 0, 0, 10]]):
        out = assess(b, [0.7] * len(b), ["pile"] * len(b), image_size=(100, 100))
        assert not out.accepted and out.group is None and out.score == 0


def test_small_peripheral_box_rejected():
    out = assess([[0, 0, 9, 8]], [0.91], ["pile"], image_size=(100, 100))
    assert not out.accepted and out.group


@pytest.mark.parametrize("tag", ["hanging", "pile"])
def test_centered_subject_and_scaling(tag):
    a = assess([[10, 15, 90, 85]], [0.8], [tag], image_size=(100, 100))
    b = assess([[0.1, 0.15, 0.9, 0.85]], [0.8], [tag], image_size=(1, 1))
    assert a.accepted and b.accepted
    assert a.score == pytest.approx(b.score)
    assert a.group.xyxy == (10, 15, 90, 85)


def test_reject_invalid_coordinates():
    with pytest.raises(ValueError):
        assess([[0, 0, 120, 80]], [0.8], ["pile"], image_size=(100, 100))
