"""Detections for one physical load can come from more than one prompt family."""

from ai.pipeline.base import DetectedObject
from ai.pipeline.distinct_cargo import distinct_cargo


def hit(label, box, confidence=0.7):
    x, y, u, v = box
    return DetectedObject(12, label, confidence, box, ((x + u) / 2, (y + v) / 2))


def test_same_region_is_not_both_clothing_and_a_separately_loaded_blanket():
    first = hit("clothing", [707, 777, 1074, 1089], 0.56)
    second = hit("clothing", [68, 771, 367, 1043], 0.48)
    other = hit("blanket", [430, 778, 676, 1020])
    blanket = hit("blanket", first.bbox_xyxy, 0.59)
    folded = hit("blanket", [74, 872, 367, 1040], 0.29)
    assert distinct_cargo([blanket, folded, other, first, second]) == [other, first, second]


def test_a_blanket_under_a_pile_and_a_high_confidence_quilt_are_preserved():
    bed = hit("bedspread", [10, 15, 910, 820])
    first = hit("clothing", [240, 250, 450, 570])
    quilt = hit("quilt", [540, 340, 770, 540], 0.8)
    weak = hit("clothing", [541, 339, 769, 541], 0.28)
    assert distinct_cargo([bed, first, quilt, weak]) == [bed, first, quilt]


def test_stacked_drawer_faces_are_parts_of_a_dresser_but_other_furniture_survives():
    parent = hit("dresser", [0, 0, 300, 400])
    upper = hit("drawer", [10, 20, 290, 130])
    lower = hit("drawer", [12, 150, 288, 260])
    handle = hit("drawer", [55, 316, 112, 365])
    adjacent = hit("drawer", [310, 0, 570, 390])
    detached = hit("drawer", [0, 340, 290, 460])
    assert distinct_cargo([parent, upper, lower, handle, adjacent, detached]) == [
        parent,
        adjacent,
        detached,
    ]
    assert distinct_cargo([upper, lower, adjacent]) == [upper, lower, adjacent]
    assert distinct_cargo([parent, upper]) == [parent, upper]


def test_neither_identical_chairs_nor_their_cushions_are_merged():
    chairs = [hit("chair", [0, 0, 50, 80]), hit("chair", [51, 0, 101, 80])]
    items = [*chairs, hit("cushion", [5, 16, 45, 47])]
    assert distinct_cargo(items) == items
