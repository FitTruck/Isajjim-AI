"""Numbered local inputs exercise the same frame and observation logic as the API."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from scripts.gemini.replay_gemini_rooms import main, replay

ROOT = Path(__file__).resolve().parents[2]


def test_offline_callback_links_crop_and_repeated_photo(tmp_path):
    rooms, images = tmp_path / "rooms", tmp_path / "images"
    rooms.mkdir()
    images.mkdir()
    rng = np.random.default_rng(100)
    pixels = rng.integers(0, 255, (192, 256, 3), dtype=np.uint8)
    frame = Image.fromarray(pixels).resize((800, 600))
    frame.save(images / "01.png")
    frame.crop((40, 30, 410, 530)).save(images / "02.png")
    sofa = {"label": "sofa", "confidence": 0.91, "width_cm": 180, "depth_cm": 86, "height_cm": 84}
    for i, box in enumerate(([200, 125, 733, 413], [180, 162, 820, 784]), 1):
        room = {"objects": [dict(sofa, box_2d=box)]}
        (rooms / f"{i:02}.json").write_text(json.dumps(room))
    for i in range(3, 11):
        Image.new("RGB", (40, 30), (i, 0, 0)).save(images / f"{i:02}.png")
        (rooms / f"{i:02}.json").write_text('{"objects":[]}')

    output = tmp_path / "results" / "callback.json"
    run = """
import runpy, sys
def offline(event, args):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise AssertionError(event)
sys.addaudithook(offline)
runpy.run_module("scripts.gemini.replay_gemini_rooms", run_name="__main__")
assert "torch" not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", run, "--input", rooms, "--images", images, "--output", output,
         "--repeat-first"],
        cwd=ROOT, env={}, check=True, timeout=20,
    )
    payload = json.loads(output.read_text())
    assert set(payload) == {"results"}
    rows = payload["results"]
    assert [row["image_id"] for row in rows] == list(range(1, 12))
    assert all(row["objects"] == [] for row in rows[2:10])
    (original,), (crop,), (copy,) = (rows[i]["objects"] for i in (0, 1, 10))
    assert original["width"] == 1800
    assert original["bbox_xyxy"] == [100, 120, 330.4, 439.8]
    assert original["match_method"] == "ORIGINAL"
    assert (crop["match_method"], crop["object_id"]) == ("OVERLAP", original["object_id"])
    assert copy == dict(original, match_method="DUPLICATE")


@pytest.mark.parametrize("bad", ['{"objects":[],"objects":[]}', '{"objects":[{"label":"sofa"}]}'])
async def test_invalid_answer_fails_whole_replay(tmp_path, bad):
    for i, room in enumerate(('{"objects":[]}', bad), 1):
        Image.new("RGB", (40, 30), (i, 0, 0)).save(tmp_path / f"{i:02}.png")
        (tmp_path / f"{i:02}.json").write_text(room)
    with pytest.raises(ValueError, match="image IDs 2"):
        await replay(tmp_path, tmp_path)


async def test_missing_answer_is_not_an_empty_room(tmp_path):
    Image.new("RGB", (40, 30)).save(tmp_path / "01.png")
    with pytest.raises(ValueError, match="matching"):
        await replay(tmp_path, tmp_path)


@pytest.mark.parametrize("second", ['{"objects":[]}', 'malformed'])
@pytest.mark.parametrize("repeat_first", [False, True])
async def test_separately_numbered_copies_cannot_skip_an_answer(tmp_path, second, repeat_first):
    frame = Image.new("RGB", (40, 30), "red")
    for i, answer in enumerate(('{"objects":[]}', second), 1):
        frame.save(tmp_path / f"{i:02}.png", compress_level=i * 4)
        (tmp_path / f"{i:02}.json").write_text(answer)
    with pytest.raises(ValueError, match="02.png.*01.png.*--repeat-first"):
        await replay(tmp_path, tmp_path, repeat_first)


@pytest.mark.parametrize("source", ["01.png", "01.json", "alias.json"])
def test_cli_protects_source_files(tmp_path, source, monkeypatch, capsys):
    Image.new("RGB", (40, 30)).save(tmp_path / "01.png")
    (tmp_path / "01.json").write_text('{"objects":[]}')
    (tmp_path / "alias.json").hardlink_to(tmp_path / "01.json")
    output = tmp_path / source
    before = output.read_bytes()
    monkeypatch.setattr(sys, "argv", [
        "replay", "--input", str(tmp_path), "--images", str(tmp_path), "--output", str(output)
    ])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2 and "--output" in capsys.readouterr().err
    assert output.read_bytes() == before
