"""PIPELINE_MODE=fake: fixed objects, real image download, real JSON shape."""

import asyncio

import pytest
from PIL import Image

from ai.config import Config
from ai.pipeline import FurniturePipeline, create_pipeline
from ai.pipeline.fake_pipeline import FAKE_OBJECTS, FakePipeline


@pytest.fixture
def fake_mode(monkeypatch):
    monkeypatch.setattr(Config, "PIPELINE_MODE", "fake")


def test_factory_returns_fake_pipeline_in_fake_mode(fake_mode):
    assert isinstance(create_pipeline("cpu"), FakePipeline)


def test_factory_rejects_unknown_mode(monkeypatch):
    monkeypatch.setattr(Config, "PIPELINE_MODE", "boxr")
    with pytest.raises(ValueError):
        create_pipeline("cpu")


def test_fake_objects_use_backend_contract_units_and_labels():
    result = FakePipeline().process_pil(Image.new("RGB", (400, 200)), image_id=7)
    payload = FurniturePipeline.to_json_response([result])

    objects = payload["results"][0]["objects"]
    assert payload["results"][0]["image_id"] == 7
    assert [o["label"] for o in objects] == [label for label, *_ in FAKE_OBJECTS]
    assert objects[0]["width"] == 2000.0  # mm, as the backend expects
    assert 0 <= objects[0]["center_x"] <= 400 and 0 <= objects[0]["center_y"] <= 200


def test_failed_download_is_reported_as_error(tmp_path):
    missing = str(tmp_path / "missing.jpg")
    result = asyncio.run(FakePipeline().process_single_image(missing, image_id=3))
    assert result.error == "Failed to fetch image"
    assert result.objects == []
