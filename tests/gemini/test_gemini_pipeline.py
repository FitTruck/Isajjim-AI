"""Offline tests only. Neither the user key nor a real project may be used here."""

import base64
import io
import json
from unittest.mock import patch

import pytest
from PIL import Image

from common.base import ImagePipeline
from common.config import Config
from gemini.pipeline import GeminiPipeline
from gemini.schema import ROOM_SCHEMA, parse_response

ITEM = {
    "label": "dining_table",
    "box_2d": [125, 250, 750, 875],
    "confidence": 0.9,
    "width_cm": 150,
    "depth_cm": 80,
    "height_cm": 75,
}


def envelope(*items):
    data = json.dumps({"objects": items})
    return {
        "candidates": [{
            "finishReason": "STOP",
            "content": {"parts": [{"thought": True, "text": "ignore"}, {"text": data}]},
        }]
    }


@pytest.fixture
def gemini(monkeypatch):
    monkeypatch.setattr(Config, "PIPELINE_MODE", "gemini")
    monkeypatch.setenv("GEMINI_ALLOW_REQUESTS", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "test-credential")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    return GeminiPipeline()


@pytest.fixture
def connection():
    with patch("gemini.pipeline.HTTPSConnection") as cls:
        conn = cls.return_value
        response = conn.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps(envelope(ITEM)).encode()
        yield cls


def test_guard_requires_both_settings(monkeypatch):
    monkeypatch.setattr(Config, "PIPELINE_MODE", "boxer")
    with pytest.raises(ValueError, match="PIPELINE_MODE"):
        GeminiPipeline()
    monkeypatch.setattr(Config, "PIPELINE_MODE", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "placeholder")
    monkeypatch.delenv("GEMINI_ALLOW_REQUESTS", raising=False)
    with pytest.raises(ValueError, match="GEMINI_ALLOW_REQUESTS"):
        GeminiPipeline()
    monkeypatch.setenv("GEMINI_ALLOW_REQUESTS", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "  ")
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiPipeline()
    monkeypatch.setenv("GEMINI_API_KEY", "placeholder")
    monkeypatch.setenv("GEMINI_MODEL", "../bad?key=other")
    with pytest.raises(ValueError, match="GEMINI_MODEL"):
        GeminiPipeline()


def test_request_metadata_removed_and_original_pixels_preserved(gemini, connection):
    with Image.new("RGB", (2400, 1600)) as image:
        image.info["exif"] = b"sensitive-camera-metadata"
        result = gemini.process_pil(image, 7, "https://store.invalid/p.jpg?private")
        assert image.size == (2400, 1600)
    assert result.error is None and result.objects[0].volume_m3 == 0.9
    obj = ImagePipeline.to_json_response([result])["results"][0]["objects"][0]
    assert obj == {
        "label": "dining table", "object_id": "7:0", "match_method": "ORIGINAL",
        "confidence": 0.9, "bbox_xyxy": [600, 200, 2100, 1200],
        "center_x": 1350, "center_y": 700, "measurement_status": "MEASURED",
        "width": 1500, "depth": 800, "height": 750,
    }
    assert connection.call_args.args[0] == "generativelanguage.googleapis.com"
    conn = connection.return_value
    call = conn.request.call_args
    assert call.args == ("POST", "/v1beta/models/gemini-4-hydrogen:generateContent")
    assert call.kwargs["headers"]["x-goog-api-key"] == "test-credential"
    body = call.kwargs["body"].decode()
    assert "test-credential" not in body and "store.invalid" not in body
    data = json.loads(body)
    inline = next(part["inlineData"] for part in data["contents"][0]["parts"] if "inlineData" in part)
    raw = base64.b64decode(inline["data"])
    assert b"sensitive-camera-metadata" not in raw
    with Image.open(io.BytesIO(raw)) as jpeg:
        assert max(jpeg.size) <= 1536 and jpeg.format == "JPEG"
    assert data["generationConfig"]["responseMimeType"] == "application/json"
    assert data["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "LOW"}
    conn.close.assert_called_once()


def test_empty_room_and_distinct_identical_chairs():
    assert parse_response(envelope(), (1200, 800), 9) == []
    objects = parse_response(envelope(
        dict(ITEM, label="chair"), dict(ITEM, label="chair", box_2d=[400, 80, 580, 190])
    ), (1200, 800), 9)
    assert [o.observation(9, i)["object_id"] for i, o in enumerate(objects)] == ["9:0", "9:1"]
    assert objects[0].bbox_xyxy == [300, 100, 1050, 600]


def test_default_prompt_prefers_scene_then_fills_only_uncertain_dimensions(gemini, connection):
    with Image.new("RGB", (32, 32)) as image:
        gemini.process_pil(image)
    body = json.loads(connection.return_value.request.call_args.kwargs["body"])
    prompt = next(p["text"] for p in body["contents"][0]["parts"] if "text" in p)
    assert "일반 규격보다 사진의 공간적 단서를 우선" in prompt
    assert "세면대" in prompt and "배관에 연결된 라디에이터" in prompt
    assert "벽에 고정한 선반" in prompt and "독립형 선반" in prompt
    assert "일반적인 제품 치수로 그 변을 추정" in prompt
    assert "매트리스 윗면" in prompt and "여유율을 더하지" in prompt
    assert "앞을 가리는 다른 물건과 소품은 제외" in prompt
    assert "규격으로도 추정할 근거가 없는 변만 null" in prompt


def test_unknown_dimension_preserves_detection_without_a_volume():
    obj, = parse_response(envelope(dict(ITEM, width_cm=None)), (1200, 800), 9)
    info = obj.observation(9, 0)
    assert info["measurement_status"] == "UNMEASURED"
    assert {"width", "depth", "height"}.isdisjoint(info)


@pytest.mark.parametrize("change", [
    {"label": "unrecognized"}, {"box_2d": [300, 10, 10, 800]},
    {"box_2d": [0, 0, 1001, 10]}, {"confidence": 1.1}, {"width_cm": float("nan")},
    {"height_cm": -2}, {"quantity": 4}, {"depth_cm": True},
])
def test_invalid_detection_rejects_entire_photo(change):
    with pytest.raises(ValueError):
        parse_response(envelope(ITEM, dict(ITEM, **change)), (1200, 800), 9)


@pytest.mark.parametrize("response", [
    {}, {"candidates": []}, {"candidates": [{"finishReason": "MAX_TOKENS"}]},
    {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "truncated"}]}}]},
    {"promptFeedback": {"blockReason": "SAFETY"}},
])
def test_bad_model_result_fails_closed(gemini, connection, response):
    connection.return_value.getresponse.return_value.read.return_value = json.dumps(response).encode()
    result = gemini.process_pil(Image.new("RGB", (30, 30)))
    assert result.error and not result.objects


@pytest.mark.parametrize("code", [302, 401, 429, 500, 503])
def test_no_redirect_retry_or_error_body_in_logs(gemini, connection, caplog, code):
    conn = connection.return_value
    conn.getresponse.return_value.status = code
    conn.getresponse.return_value.read.return_value = b"test-credential"
    result = gemini.process_pil(Image.new("RGB", (30, 30)))
    assert str(code) in result.error and "test-credential" not in result.error + caplog.text
    conn.request.assert_called_once()
    connection.assert_called_once()
    conn.close.assert_called_once()


def test_timeout_fails_closed(gemini, connection, caplog):
    connection.return_value.request.side_effect = TimeoutError("test-credential")
    result = gemini.process_pil(Image.new("RGB", (30, 30)))
    assert result.error and "test-credential" not in result.error + caplog.text
    connection.return_value.close.assert_called_once()


def test_same_object_same_location_counts_once_and_conflicts_fail():
    assert len(parse_response(envelope(ITEM, ITEM), (1024, 768), 5)) == 1
    with pytest.raises(ValueError):
        parse_response(envelope(ITEM, dict(ITEM, width_cm=160)), (1024, 768), 5)


def test_repeated_object_with_another_confidence_counts_once():
    for scores in ((0.92, 0.9), (0.9, 0.92)):
        obj, = parse_response(envelope(*(dict(ITEM, confidence=c) for c in scores)), (1024, 768), 5)
        assert obj.confidence == 0.92 and obj.measured


def test_both_tv_names_become_one_label():
    tv = dict(ITEM, label="tv", width_cm=145, depth_cm=6, height_cm=83)
    obj, = parse_response(envelope(tv, dict(tv, label="television_set")), (1024, 768), 5)
    assert obj.label == "television set" and obj.width_mm == 1450
    labels = ROOM_SCHEMA["$defs"]["_Detection"]["properties"]["label"]["enum"]
    assert "television_set" in labels and "tv" not in labels


def test_physical_extremes_are_unmeasured_and_large_sectionals_remain_measured():
    chair = dict(ITEM, label="chair", width_cm=0.1, depth_cm=0.1)
    sofa = dict(ITEM, label="sofa", width_cm=280, depth_cm=230, height_cm=85)
    a, b = parse_response(envelope(chair, sofa), (1024, 768), 1)
    assert not a.measured and b.measured


@pytest.mark.parametrize("reason", ["blocked", "duplicated", "thought"])
def test_ambiguous_or_blocked_response_cannot_hide_an_object(reason):
    response = envelope()
    parts = response["candidates"][0]["content"]["parts"]
    if reason == "blocked":
        response["promptFeedback"] = {"blockReason": "SAFETY"}
    elif reason == "duplicated":
        parts[1]["text"] = '{"objects":[{}],"objects":[]}'
    else:
        parts[0]["thought"] = "false"
    with pytest.raises(ValueError):
        parse_response(response, (1200, 800), 5)


def test_public_room_replay_needs_no_credentials_or_network(connection):
    from pathlib import Path

    from scripts.gemini.check_gemini import replay

    result = replay(Path(__file__).parent / "fixtures" / "gemini-room.json")
    assert len(result.objects) == 11
    assert result.objects[0].label == "sofa"
    assert result.objects[0].width_mm == 3500
    connection.assert_not_called()


def test_explicit_model_override_for_experiments(monkeypatch, gemini, connection):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
    result = GeminiPipeline().process_pil(Image.new("RGB", (120, 80)))
    assert result.error is None
    assert connection.return_value.request.call_args.args[1] == "/v1beta/models/gemini-3.1-flash-lite:generateContent"


def test_usage_logs_only_numeric_counters_even_when_output_is_incomplete(gemini, caplog, connection):
    reply = {
        "candidates": [{"finishReason": "MAX_TOKENS"}],
        "usageMetadata": {
            "promptTokenCount": 900,
            "candidatesTokenCount": 125,
            "thoughtsTokenCount": 20,
            "cachedContentTokenCount": 100,
            "totalTokenCount": 1045,
            "private": "sensitive-text",
        },
    }
    connection.return_value.getresponse.return_value.read.return_value = json.dumps(reply).encode()
    with caplog.at_level("INFO"), Image.new("RGB", (48, 48)) as image:
        result = gemini.process_pil(image, 42, "https://photos.invalid/secret")
    assert result.error
    assert "model=gemini-4-hydrogen" in caplog.text
    assert "prompt=900 candidates=125 thoughts=20 cached=100 total=1045" in caplog.text
    assert not any(s in caplog.text for s in ("sensitive-text", "secret", "test-credential"))


@pytest.mark.parametrize("usage", [None, [], {"promptTokenCount": "private", "totalTokenCount": True}])
def test_missing_usage_is_unknown_and_does_not_break_measurement(gemini, connection, caplog, usage):
    data = dict(envelope(ITEM), usageMetadata=usage)
    connection.return_value.getresponse.return_value.read.return_value = json.dumps(data).encode()
    with caplog.at_level("INFO"), Image.new("RGB", (48, 48)) as image:
        result = gemini.process_pil(image)
    assert result.objects[0].measured
    assert "prompt=None" in caplog.text and "total=None" in caplog.text
    assert "private" not in caplog.text
