"""Offline checks for household assignment, replay and upper-bound inputs."""

import csv
import json
import sys
from types import SimpleNamespace

import pytest

from scripts.boxer import eval_clothing_holdout as holdout
from scripts.boxer.eval_clothing_packing import export_upper_rows


def test_frozen_pairs_are_unique_and_unaffected_by_input_order():
    names = [f"w{i:04d}" for i in holdout.FORWARD.seeds]
    pairs = holdout.pairs(names)
    assert len(pairs) == 118
    assert sorted(g for pair in pairs for g in pair) == names
    assert pairs == holdout.pairs(reversed(names))
    assert set(holdout.FORWARD.seeds).isdisjoint(range(472))
    confirm = holdout.CONFIRM
    assert set(confirm.seeds).isdisjoint(range(826))
    assert len(confirm.seeds) == len(names)
    assert holdout.pairs(names, confirm) != pairs


def test_only_the_requested_cohort_can_be_resumed(tmp_path, monkeypatch):
    def make_group(i):
        return {"group": f"w{i:04d}", "seed": i, "items": []}

    monkeypatch.setitem(sys.modules, "recipes", SimpleNamespace(make_group=make_group))
    holdout.generate(tmp_path, holdout.CONFIRM)
    assert len(holdout.load_groups(tmp_path, holdout.CONFIRM)) == 236
    with pytest.raises(ValueError, match="Incomplete"):
        holdout.load_groups(tmp_path)
    with pytest.raises(FileExistsError):
        holdout.generate(tmp_path)


def test_integer_millionths_use_one_rounding_and_keep_missing_distinct():
    first = {"dan5": 0.1, "post5": 0.3}
    second = {"dan5": 0.9, "post5": 0.700001}
    assert holdout.expected_amount(first, second, "dan5") == {
        "expected_boxes": 1,
        "expected_amount": "1.000000",
    }
    assert holdout.expected_amount(first, second, "post5") == {
        "expected_boxes": 2,
        "expected_amount": "1.000001",
    }
    assert holdout.expected_amount(None, second, "dan5") == {
        "expected_boxes": "",
        "expected_amount": "",
    }


def test_resume_rejects_duplicated_predictions_and_partial_wardrobes(tmp_path):
    row = json.dumps({"id": "w0600_pile", "amount": None}) + "\n"
    path = tmp_path / "amounts.jsonl"
    path.write_text(row)
    assert holdout.load_amounts(path) == {"w0600_pile": None}
    path.write_text(row + row)
    with pytest.raises(ValueError, match="Duplicate"):
        holdout.load_amounts(path)
    (tmp_path / "wardrobes.jsonl").write_text("")
    with pytest.raises(ValueError, match="Incomplete"):
        holdout.load_groups(tmp_path)


def test_resume_rejects_changed_models_or_invalid_wire_amounts(tmp_path):
    from boxer.clothing_amount import prediction

    path = tmp_path / "amounts.jsonl"
    amount = prediction(0.875)
    for change in (
        {"model": "old"},
        {"dan5": 0},
        {"post5": float("nan")},
        {"post5": "1"},
        {"dan5": True},
        {"post5": 1.002},
        {"dan5": 0.8750001},
    ):
        path.write_text(
            json.dumps({"id": "w0600_pile", "amount": {**amount, **change}})
        )
        with pytest.raises(ValueError, match="w0600_pile"):
            holdout.load_amounts(path)


def test_export_keeps_all_views_together_and_never_fills_in_missing_counts(tmp_path):
    path = tmp_path / "calibration.csv"
    pairs = [("a", "b"), ("c", "d")]
    views = [
        {"a": a, "b": b, "view_a": style, "view_b": "hanger"}
        for a, b in pairs
        for style in ("pile", "scatter")
    ]
    counts = {"BOX_5": ([2, 2, 3, 3], [2, 1, 3, 3], [1500000, 0, 2100000, 3000000])}
    export_upper_rows(path, pairs, views, [True, False, True, True], counts)
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["split"] for r in rows] == ["calibration"] * 2 + ["test"] * 2
    assert rows[0]["expected_amount"] == "1.500000"
    assert rows[1]["expected_boxes"] == rows[1]["expected_amount"] == ""
    assert rows[0]["home_id"] == rows[1]["home_id"] != rows[2]["home_id"]
    with pytest.raises(ValueError, match="one pair"):
        export_upper_rows(path, [("a", "b"), ("a", "c")], [], [], {})


def test_forward_export_reuses_only_calibration_and_packs_each_pair_once(
    tmp_path, monkeypatch
):
    from boxer.clothing_amount import prediction

    seen = []

    def pack(items):
        seen.append((len(items), patterns.BOX))
        return {"boxes": 2}

    patterns = SimpleNamespace(Item=lambda **kwargs: kwargs, GRID=0.002)
    monkeypatch.setitem(sys.modules, "patterns", patterns)
    monkeypatch.setitem(sys.modules, "recipes", SimpleNamespace(pack=pack))
    cohort = holdout.Cohort(range(590, 592), 20261221, "new")
    with (
        (tmp_path / "wardrobes.jsonl").open("w") as stream,
        (tmp_path / "amounts.jsonl").open("w") as amounts,
    ):
        for seed in cohort.seeds:
            group = f"w{seed:04d}"
            print(
                json.dumps(
                    {"group": group, "seed": seed, "split": "holdout", "items": [{}]}
                ),
                file=stream,
            )
            for style in holdout.STYLES:
                value = None if (seed, style) == (590, "pile") else prediction(0.5)
                print(
                    json.dumps({"id": f"{group}_{style}", "amount": value}),
                    file=amounts,
                )
    source = tmp_path / "first.csv"
    pairs = [("a", "b"), ("c", "d")]
    views = [{"a": a, "b": b, "view_a": "pile", "view_b": "pile"} for a, b in pairs]
    export_upper_rows(
        source, pairs, views, [True, True], {"BOX_5": ([1, 1], [1, 1], [1, 1])}
    )
    dest = tmp_path / "forward.csv"
    holdout.export(tmp_path, source, dest, cohort)
    assert seen == [(2, (0.54, 0.39, 0.34)), (2, (0.47, 0.37, 0.33))]
    with dest.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 19
    assert {r["home_id"] for r in rows} == {"pair-01", "new-001"}
    assert sum(not r["expected_boxes"] for r in rows) == 6
    assert {r["expected_boxes"] for r in rows[1:] if r["box_type"] == "BOX_5"} == {
        "",
        "2",
    }
    source.write_text(source.read_text().replace("a|b", "w0590|b"))
    with pytest.raises(ValueError, match="disjoint"):
        holdout.export(tmp_path, source, tmp_path / "bad.csv", cohort)
