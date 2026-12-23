"""One observation per photo, one physical item per estimate."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from PIL import Image, ImageFilter

from api.services.analysis import analyze_images
from boxer.pipeline import FurniturePipeline
from common.base import DetectedObject, ImagePipeline, PipelineResult
from common.fake_pipeline import FakePipeline
from common.gpu_pool_manager import GPUPoolManager
from common.image_fetch import ImageFetcher
from common.observations import extract_features, link_views


def sofa(box, width=1800):
    x0, y0, x1, y1 = box
    return DetectedObject(None, "sofa", 0.88, box, ((x0 + x1) / 2, (y0 + y1) / 2), width, 860, 840)


def scene(seed=100):
    # Two textured sofas and a textured background for independent correspondence checks.
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 255, (192, 256, 3), dtype=np.uint8)
    return Image.fromarray(pixels).resize((800, 600))


def linked(left, right, a, b):
    results = [PipelineResult(7, None, a), PipelineResult(12, None, b)]
    features = {7: extract_features(left), 12: extract_features(right)}
    link_views(results, features)
    return [r["objects"] for r in ImagePipeline.to_json_response(results)["results"]]


A, B = [100, 120, 330, 440], [420, 120, 720, 440]


def test_partial_overlap_maps_one_of_two_sofas_and_keeps_both_dimensions():
    frame = scene()
    cropped = frame.crop((40, 30, 410, 530))
    a, b = linked(frame, cropped, [sofa(A), sofa(B, 2200)], [sofa([60, 90, 290, 410], 1770)])
    assert len({v["object_id"] for v in a + b}) == 2
    assert b[0]["object_id"] == a[0]["object_id"]
    assert b[0]["match_method"] == "OVERLAP"
    assert [v["width"] for v in a] == [1800, 2200]
    assert a[0]["bbox_xyxy"] == A
    assert a[0]["confidence"] == pytest.approx(0.88)


def test_matching_sizes_and_labels_are_not_identity():
    a, b = linked(scene(), scene(59), [sofa(A), sofa(B)], [sofa(A), sofa(B)])
    assert len({v["object_id"] for v in a + b}) == 4


def test_lamp_label_drift_requires_a_strong_match_and_keeps_raw_labels():
    frame = scene()
    cropped = frame.crop((20, 10, 780, 570))

    def item(label, box):
        x, y, u, v = box
        return DetectedObject(None, label, 0.8, box, ((x + u) / 2, (y + v) / 2), 320, 285, 580)

    for label, box, matches in [
        ("lamp", [80, 110, 310, 430], True),
        ("lamp", [128, 110, 310, 430], False),
        ("lamp", [400, 110, 700, 430], False),
        ("chair", [80, 110, 310, 430], False),
    ]:
        a, b = linked(frame, cropped, [item("table lamp", A)], [item(label, box)])
        assert (a[0]["object_id"] == b[0]["object_id"]) is matches
        assert [a[0]["label"], b[0]["label"]] == ["table lamp", label]


def table(box):
    x, y, u, v = box
    return DetectedObject(
        None, "coffee table", 0.7, box, ((x + u) / 2, (y + v) / 2), 1100, 620, 500
    )


def test_one_table_split_by_a_crop_is_not_added_twice_as_new_cargo():
    frame = scene().filter(ImageFilter.GaussianBlur(3))
    crop = frame.crop((20, 20, 760, 560))
    full = [table([100, 110, 500, 310])]
    parts = [table([80, 90, 355, 268]), table([230, 93, 469, 278])]
    copies = [PipelineResult(8, None, parts), PipelineResult(9, None, list(parts), duplicate_of=8)]
    results = copies + [PipelineResult(12, None, full)]
    link_views(results, {8: extract_features(crop), 12: extract_features(frame)})
    rows = ImagePipeline.to_json_response(results)["results"]
    assert [len(row["objects"]) for row in rows] == [1, 1, 1]
    assert {row["objects"][0]["object_id"] for row in rows} == {"8:0"}
    assert rows[0]["objects"][0]["bbox_xyxy"] == [80, 90, 469, 278]
    assert rows[0]["objects"][0]["measurement_status"] == "UNMEASURED"
    assert rows[2]["objects"][0]["width"] == 1100


def test_overlapping_tables_need_unique_confirmation_of_one_whole_table():
    frame = scene().filter(ImageFilter.GaussianBlur(3))
    crop = frame.crop((20, 20, 760, 560))
    parts = [table([80, 90, 355, 268]), table([230, 93, 469, 278])]
    single = table([100, 110, 500, 310])
    for other, detections in (
        (frame, []),
        (frame, [single, single]),
        (scene(22), [single]),
        (frame, [table([100, 110, 375, 288]), table([250, 113, 489, 298])]),
    ):
        _, observed = linked(other, crop, detections, parts.copy())
        assert len(observed) == 2
    changed = crop.copy()
    changed.paste((255, 255, 255), (126, 110, 284, 234))
    _, observed = linked(frame, changed, [single], parts.copy())
    assert len(observed) == 2


def test_armchair_over_a_sofa_end_needs_strong_independent_evidence_of_one_sofa():
    frame = scene().filter(ImageFilter.GaussianBlur(3))
    crop = frame.crop((20, 20, 760, 560))

    def seat(box):
        x, y, u, v = box
        return DetectedObject(12, "armchair", 0.45, box, ((x + u) / 2, (y + v) / 2), 920, 720, 830)

    whole = sofa([100, 110, 600, 330], 2050)
    main = sofa([80, 90, 510, 310], 1980)
    end = seat([390, 90, 610, 310])
    a, b = linked(frame, crop, [whole], [main, end])
    assert len(a) == len(b) == 1
    assert a[0]["object_id"] == b[0]["object_id"]
    assert b[0]["width"] == 1980
    for wide, other_view, chair in (
        ([whole], crop, seat([520, 90, 730, 310])),  # Next to the sofa.
        ([whole], crop, seat([390, 120, 610, 320])),  # In front of it.
        ([whole, seat([410, 110, 630, 330])], crop, end),  # Also visible separately.
        ([whole], scene(171).crop((20, 20, 760, 560)), end),
    ):
        _, observed = linked(frame, other_view, wide, [chair, main])
        assert len(observed) == 2


def test_two_identical_chairs_reversed_in_another_photo_remain_two():
    def chair(box):
        x0, y0, x1, y1 = box
        return DetectedObject(
            None, "chair", 0.9, box, ((x0 + x1) / 2, (y0 + y1) / 2), 420, 430, 900
        )

    left = scene()
    right = left.crop((20, 10, 780, 570))
    a, b = linked(
        left, right, [chair(A), chair(B)], [chair([400, 110, 700, 430]), chair([80, 110, 310, 430])]
    )
    assert [v["object_id"] for v in a] == [v["object_id"] for v in reversed(b)]
    assert a[0]["object_id"] != a[1]["object_id"]


def test_ambiguous_or_contradictory_matches_preserve_all_instances():
    frame = scene()
    for left, right in (
        ([sofa(A)], [sofa(A), sofa(A)]),
        ([sofa(A), sofa(A)], [sofa(A)]),
        ([sofa(A)], [sofa(A, 2700)]),
    ):
        a, b = linked(frame, frame, left, right)
        assert len({v["object_id"] for v in a + b}) == len(left + right)
    a, b = linked(
        Image.new("RGB", (800, 600)), Image.new("RGB", (800, 600), "gray"), [sofa(A)], [sofa(A)]
    )
    assert a[0]["object_id"] != b[0]["object_id"]


def test_shared_background_alone_does_not_merge_a_replacement():
    left, right = scene(), scene()
    right.paste(scene(59).crop(A), A)
    a, b = linked(left, right, [sofa(A)], [sofa(A)])
    assert a[0]["object_id"] != b[0]["object_id"]


def test_verified_resize_keeps_small_smooth_objects_without_many_keypoints():
    frame = scene()
    box = [144, 186, 198, 246]
    frame.paste((222, 51, 52), box)
    other = frame.resize((400, 300))
    small = [72, 93, 99, 123]
    a, b = linked(frame, other, [sofa(box)], [sofa(small)])
    assert a[0]["object_id"] == b[0]["object_id"]
    # The background is unchanged, but the replacement has the same luminance
    # and a different color. Matching the room alone must not swallow it.
    other.paste((44, 141, 57), small)
    a, b = linked(frame, other, [sofa(box)], [sofa(small)])
    assert a[0]["object_id"] != b[0]["object_id"]


def test_tighter_box_needs_high_coverage_and_same_pixels_in_a_registered_crop():
    frame = scene().filter(ImageFilter.GaussianBlur(3))
    frame.paste((97, 132, 201), (175, 155, 410, 338))
    crop = frame.crop((20, 20, 760, 560))
    for box, matches in (
        ([175, 155, 305, 290], True),  # A tighter box inside the same smooth item.
        ([175, 155, 247, 290], False),
        ([207, 155, 397, 290], False),  # A shifted neighbour.
    ):
        a, b = linked(frame, crop, [sofa([195, 175, 385, 310])], [sofa(box)])
        assert (a[0]["object_id"] == b[0]["object_id"]) is matches
        b, a = linked(crop, frame, [sofa(box)], [sofa([195, 175, 385, 310])])
        assert (a[0]["object_id"] == b[0]["object_id"]) is matches


@pytest.mark.parametrize("label", ["pillow", "cushion", "chair"])
def test_only_same_pixels_can_overrule_unstable_soft_item_dimensions(label):
    frame = scene().filter(ImageFilter.GaussianBlur(3))
    crop = frame.crop((20, 20, 760, 560))
    first = DetectedObject(7, label, 0.8, [100, 120, 330, 440], (215, 280), 580, 330, 180)
    next_view = DetectedObject(12, label, 0.7, [80, 100, 310, 420], (195, 260), 560, 350, 335)
    a, b = linked(frame, crop, [first], [next_view])
    assert (a[0]["object_id"] == b[0]["object_id"]) is (label != "chair")
    assert (a[0]["height"], b[0]["height"]) == (180, 335)
    crop.paste((64, 196, 35), (113, 145, 238, 280))
    a, b = linked(frame, crop, [first], [next_view])
    assert a[0]["object_id"] != b[0]["object_id"]


def test_same_product_in_a_different_room_does_not_merge():
    left, right = scene(), scene(159)
    right.paste(left.crop(A), A)
    a, b = linked(left, right, [sofa(A)], [sofa(A)])
    assert a[0]["object_id"] != b[0]["object_id"]


def test_missing_3d_lift_keeps_region_without_zero_sized_cargo():
    payload = ImagePipeline.to_json_response([PipelineResult(3, None, [sofa(A, 0)])])
    item = payload["results"][0]["objects"][0]
    assert item["measurement_status"] == "UNMEASURED"
    assert item.get("width") is None
    assert item["bbox_xyxy"] == A


@pytest.mark.parametrize("stage", ["depth", "boxer", "partial"])
def test_depth_or_lift_failure_keeps_all_2d_observations(stage):
    pipe = FurniturePipeline.__new__(FurniturePipeline)
    pipe.device, pipe.clothing = "cpu", None
    pipe.detector, pipe.depth_model, pipe.boxer = Mock(), Mock(), Mock()
    pipe.detector.detect.return_value = {
        "labels": ["sofa", "sofa"],
        "scores": [0.9, 0.8],
        "boxes": [A, B],
    }
    if stage == "depth":
        pipe.depth_model.estimate.side_effect = RuntimeError("depth unavailable")
    elif stage == "boxer":
        pipe.boxer.lift.side_effect = ValueError("invalid depth")
    else:
        pipe.boxer.lift.return_value = [
            SimpleNamespace(input_index=1, width_m=2.2, depth_m=0.9, height_m=0.85)
        ]
    result = pipe.process_pil(scene(), 7)
    objects = ImagePipeline.to_json_response([result])["results"][0]["objects"]
    assert [v["bbox_xyxy"] for v in objects] == [A, B]
    assert [v["measurement_status"] for v in objects] == [
        "UNMEASURED",
        "MEASURED" if stage == "partial" else "UNMEASURED",
    ]
    assert "width" not in objects[0]
    if stage == "partial":
        assert objects[1]["width"] == 2200


async def test_identical_rgb_across_uploads_shares_inference_but_keeps_each_photo(tmp_path):
    pool = GPUPoolManager(["cpu"])
    await pool.initialize_pipelines(FakePipeline)
    for fn in ("room.png", "copy.png"):
        scene().save(tmp_path / fn)
    items = [(i, str(tmp_path / name)) for i, name in [(8, "room.png"), (9, "copy.png")]]
    with patch.object(
        FakePipeline, "process_pil", autospec=True, side_effect=FakePipeline.process_pil
    ) as run:
        results = await analyze_images(pool, 4, items)
        assert run.call_count == 1
        await analyze_images(pool, 5, items)
        assert run.call_count == 2
    a, b = ImagePipeline.to_json_response(results)["results"]
    assert (a["image_id"], b["image_id"]) == (8, 9)
    assert len(a["objects"]) == len(b["objects"]) == 2
    assert [v["object_id"] for v in a["objects"]] == [v["object_id"] for v in b["objects"]]
    assert all(v["match_method"] == "DUPLICATE" for v in b["objects"])
    assert all(obj.image_id == 9 for obj in results[1].objects)


async def test_twenty_photos_of_four_chairs_preserve_four_ids_across_two_views(tmp_path):
    # The first and second views are different crops. Both files occur ten times.
    frame = scene()
    frame.save(tmp_path / "wide.png")
    frame.crop((20, 10, 780, 570)).save(tmp_path / "cropped.png")
    uploads = [(i + 1, str(tmp_path / ("cropped.png" if i % 2 else "wide.png"))) for i in range(20)]
    pool = GPUPoolManager(["cpu"])
    await pool.initialize_pipelines(FakePipeline)

    def detect(self, image, image_id, image_url):
        objects = []
        cropped = image.width == 760
        for x, y in ((90, 60), (440, 60), (90, 315), (440, 315)):
            if cropped:
                x, y = x - 20, y - 10
            objects.append(
                DetectedObject(
                    image_id,
                    "chair",
                    0.9,
                    [x, y, x + 240, y + 200],
                    (x + 120, y + 100),
                    420,
                    430,
                    900,
                )
            )
        return PipelineResult(image_id, image_url, objects[::-1] if cropped else objects)

    with patch.object(FakePipeline, "process_pil", autospec=True, side_effect=detect) as run:
        results = await analyze_images(pool, 6, uploads)
        assert run.call_count == 2
    for index, photo in enumerate(results):
        ids = [f"1:{i}" for i in range(4)]
        assert [o.object_id for o in photo.objects] == (ids[::-1] if index % 2 else ids)
        expected = {0: "ORIGINAL", 1: "OVERLAP"}.get(index, "DUPLICATE")
        assert all(o.match_method == expected for o in photo.objects)


async def test_reencoded_and_scaled_copies_reuse_one_scene_and_rescale_only_pixels(tmp_path):
    pool = GPUPoolManager(["cpu"])
    await pool.initialize_pipelines(FakePipeline)
    frame = scene().filter(ImageFilter.GaussianBlur(4))
    frame.save(tmp_path / "wide.png")
    frame.resize((400, 300)).save(tmp_path / "half.png")
    frame.save(tmp_path / "copy.jpg", quality=90)
    files = ["wide.png", "half.png", "copy.jpg"]
    for order in (files, files[::-1], [files[1], files[0], files[2]]):
        entries = [(i + 1, str(tmp_path / filename)) for i, filename in enumerate(order)]
        with patch.object(
            FakePipeline, "process_pil", autospec=True, side_effect=FakePipeline.process_pil
        ) as run:
            results = await analyze_images(pool, 4, entries)
            assert run.call_count == 1
        for i, result in enumerate(results):
            obj = result.objects[0]
            assert obj.object_id == "1:0"
            assert obj.match_method == ("ORIGINAL" if i == 0 else "DUPLICATE")
            assert obj.width_mm == 2000
            scale = 0.5 if order[i] == "half.png" else 1.0
            assert obj.bbox_xyxy == pytest.approx([x * scale for x in [40, 240, 440, 540]])
            assert obj.center_xy == pytest.approx((240 * scale, 390 * scale))


async def test_crop_smooth_wall_and_local_changes_still_run_independent_inference(tmp_path):
    pool = GPUPoolManager(["cpu"])
    await pool.initialize_pipelines(FakePipeline)
    frame = scene().filter(ImageFilter.GaussianBlur(4))
    edited = frame.copy()
    edited.paste((60, 192, 122), (150, 150, 166, 166))
    photos = [
        frame,
        edited,
        frame.crop((16, 12, 784, 588)),
        Image.new("RGB", frame.size, (120, 120, 120)),
        Image.new("RGB", frame.size, (121, 121, 121)),
    ]
    items = []
    for i, image in enumerate(photos, 1):
        path = tmp_path / f"{i}.png"
        image.save(path)
        items.append((i, str(path)))
    with patch.object(
        FakePipeline, "process_pil", autospec=True, side_effect=FakePipeline.process_pil
    ) as run:
        results = await analyze_images(pool, 4, items)
        assert run.call_count == len(items)
    assert all(r.duplicate_of is None for r in results)


async def test_object_id_uses_input_order_when_the_second_copy_finishes_first():
    pool = GPUPoolManager(["cpu"])
    await pool.initialize_pipelines(FakePipeline)
    done = asyncio.Event()
    loop = asyncio.get_running_loop()

    async def fetch(self, url):
        if url == "slow":
            await done.wait()
        return scene()

    original = FakePipeline.process_pil

    def process(self, image, image_id, image_url):
        loop.call_soon_threadsafe(done.set)
        return original(self, image, image_id, image_url)

    with (
        patch.object(ImageFetcher, "fetch_async", fetch),
        patch.object(FakePipeline, "process_pil", process),
    ):
        results = await asyncio.wait_for(analyze_images(pool, 9, [(8, "slow"), (9, "fast")]), 3)
    assert [r.duplicate_of for r in results] == [None, 8]
    assert [r.objects[0].match_method for r in results] == ["ORIGINAL", "DUPLICATE"]
    assert [r.objects[0].object_id for r in results] == ["8:0", "8:0"]
