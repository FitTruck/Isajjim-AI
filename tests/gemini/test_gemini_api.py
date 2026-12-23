"""Exercise Gemini mode through FastAPI without sending images or using API keys."""

import io
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer as CallbackServer
from PIL import Image

from api import app, config
from api.routes import furniture
from api.services import callback as callback_service
from common import image_fetch
from common.config import Config
from common.image_fetch import ImageFetcher
from gemini.pipeline import GeminiPipeline

TOKEN = "test" * 8
HOST = "photos.invalid"
URL = f"https://{HOST}/one.jpg?sig=private"
BODY = {"estimate_id": 321, "image_urls": [{"id": 1, "url": URL}, {"id": 2, "url": URL}]}


async def test_hydrogen_default_ten_frames_and_copy_to_loopback(monkeypatch, caplog):
    """Replay saved objects for the wire contract, never as a Hydrogen accuracy test."""
    fixture = json.loads((Path(__file__).parent / "fixtures" / "gemini-room.json").read_text())
    callbacks = []

    async def receive(request):
        callbacks.append((request.path, request.headers.get("X-Internal-Token"), await request.json()))
        return web.Response(status=204)

    async def photo(url):
        index = int(url.rsplit("/", 1)[-1])
        return Image.new("RGB", tuple(fixture["size"]), (index * 20, 10, 20))

    backend = web.Application()
    backend.router.add_post("/api/v1/estimates/{id}/callback", receive)
    monkeypatch.setattr(Config, "PIPELINE_MODE", "gemini")
    monkeypatch.setattr(Config, "GEMINI_IMAGE_HOSTS", frozenset({HOST}))
    monkeypatch.setenv("GEMINI_API_KEY", "offline-only")
    monkeypatch.setenv("GEMINI_ALLOW_REQUESTS", "true")
    monkeypatch.setenv("GEMINI_CONCURRENCY", "2")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    images = [{"id": n + 1, "url": f"https://{HOST}/{n % 10}"} for n in range(11)]
    async with CallbackServer(backend, host="127.0.0.1") as endpoint:
        template = str(endpoint.make_url("/")) + "api/v1/estimates/{estimateId}/callback"
        for module in (config, callback_service):
            monkeypatch.setattr(module, "X_INTERNAL_TOKEN", TOKEN)
            monkeypatch.setattr(module, "CALLBACK_URL_TEMPLATE", template)
        with patch.object(ImageFetcher, "fetch_async", side_effect=photo), \
                patch("gemini.pipeline.HTTPSConnection") as gateway, caplog.at_level("INFO"):
            connection = gateway.return_value
            response = connection.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps(fixture["response"]).encode()
            async with app.router.lifespan_context(app), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver",
                headers={"X-Internal-Token": TOKEN},
            ) as client:
                reply = await client.post("/analyze-furniture", json={"estimate_id": 17, "image_urls": images})
                assert reply.json() == {"success": True, "estimate_id": 17, "status": "processing"}
    assert gateway.call_count == connection.request.call_count == 10
    assert all(c.args[:2] == ("POST", "/v1beta/models/gemini-4-hydrogen:generateContent")
               for c in connection.request.call_args_list)
    assert caplog.text.count("gemini_usage model=gemini-4-hydrogen") == 10
    (path, token, payload), = callbacks
    assert (path, token) == ("/api/v1/estimates/17/callback", TOKEN)
    results = payload["results"]
    assert [r["image_id"] for r in results] == list(range(1, 12))
    assert all(len(r["objects"]) == 11 for r in results)
    assert results[0]["objects"][0]["width"] == 3500
    assert [x["object_id"] for x in results[0]["objects"]] == [
        x["object_id"] for x in results[-1]["objects"]
    ]
    for secret in (TOKEN, "offline-only"):
        assert secret not in caplog.text + json.dumps(payload)


@pytest.fixture
async def server(monkeypatch):
    monkeypatch.setattr(Config, "PIPELINE_MODE", "gemini")
    monkeypatch.setattr(config, "X_INTERNAL_TOKEN", TOKEN)
    monkeypatch.setattr(Config, "GEMINI_IMAGE_HOSTS", frozenset({HOST}))
    monkeypatch.setenv("GEMINI_API_KEY", "offline")
    monkeypatch.setenv("GEMINI_ALLOW_REQUESTS", "true")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-4-hydrogen")
    monkeypatch.setenv("GEMINI_CONCURRENCY", "2")
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver",
        headers={"X-Internal-Token": TOKEN},
    ) as client:
        with patch.object(GeminiPipeline, "generate") as generate, \
                patch.object(furniture, "send_callback", AsyncMock()) as callback:
            yield client, generate, callback


async def test_reject_before_any_image_download(server, monkeypatch):
    client, generate, callback = server
    with patch.object(ImageFetcher, "fetch_async") as download:
        for url in ("/etc/photo.png", "file:///photo", "https://photos.invalid@other.invalid/a",
                    "https://photos.invalid.evil.invalid/x", "https://photos.invalid:8080/a",
                    "https://[broken", "http://photos.invalid/a"):
            result = await client.post("/analyze-furniture", json={
                "estimate_id": 1, "image_urls": [{"id": 1, "url": url}],
            })
            assert result.status_code == 422
        client.headers.pop("X-Internal-Token")
        for headers in ({}, {"X-Internal-Token": "wrong"}, [("X-Internal-Token", TOKEN)] * 2):
            response = await client.post("/analyze-furniture", json=BODY, headers=headers)
            assert response.status_code == 401
        monkeypatch.setattr(config, "X_INTERNAL_TOKEN", "")
        assert (await client.post("/analyze-furniture", json=BODY)).status_code == 503
        download.assert_not_called()
        generate.assert_not_called()
        callback.assert_not_awaited()


async def test_duplicate_photos_call_gemini_once_and_share_id(server):
    client, generate, callback = server
    generate.return_value = {"candidates": [{"finishReason": "STOP", "content": {"parts": [{
        "text": '{"objects":[{"label":"sofa","confidence":0.95,"box_2d":[0,0,800,900],'
                '"width_cm":230,"depth_cm":90,"height_cm":80}]}'
    }]}}]}
    with patch.object(ImageFetcher, "fetch_async", side_effect=lambda url: Image.new("RGB", (280, 180))):
        result = await client.post("/analyze-furniture", json=BODY)
    assert result.json()["status"] == "processing"
    generate.assert_called_once()
    callback.assert_awaited_once()
    first, copy = callback.await_args.kwargs["result_data"]["results"]
    assert [first["image_id"], copy["image_id"]] == [1, 2]
    a, b = first["objects"][0], copy["objects"][0]
    assert a["label"] == b["label"] == "sofa"
    assert a["width"] == b["width"] == 2300
    assert a["object_id"] == b["object_id"]
    assert {a["match_method"], b["match_method"]} == {"ORIGINAL", "DUPLICATE"}


async def test_rejected_generation_reports_failure_not_empty_room(server):
    client, generate, callback = server
    generate.return_value = {"promptFeedback": {"blockReason": "SAFETY"}}
    with patch.object(ImageFetcher, "fetch_async", side_effect=lambda url: Image.new("RGB", (100, 50))):
        await client.post("/analyze-furniture", json=BODY)
    callback.assert_awaited_once_with(321, error="All images failed to process")


async def test_fetch_gemini_source_stops_redirects_and_large_downloads(server):
    session = MagicMock()
    response = session.get.return_value.__aenter__.return_value
    response.status = 302
    fetch = ImageFetcher(session=session)
    assert await fetch.fetch_async(URL) is None
    assert session.get.call_args.kwargs["allow_redirects"] is False
    response.status = 200
    response.content_length = 100 * 1024 * 1024
    assert await fetch.fetch_async(URL) is None
    response.read.assert_not_called()
    data = io.BytesIO()
    Image.new("RGB", (48, 42)).save(data, "PNG")
    response.content_length = len(data.getvalue())

    async def chunks(size):
        yield data.getvalue()
    response.content.iter_chunked = MagicMock(side_effect=chunks)
    with await fetch.fetch_async(URL) as image:
        assert image.size == (48, 42)


@pytest.mark.parametrize("fmt", image_fetch._GEMINI_FORMATS)
def test_source_formats(monkeypatch, fmt):
    monkeypatch.setattr(Config, "PIPELINE_MODE", "gemini")
    if fmt not in Image.registered_extensions().values():
        pytest.skip(f"{fmt} decoder unavailable")
    data = io.BytesIO()
    Image.new("RGB", (60, 80)).save(data, fmt)
    with ImageFetcher._decode(data) as image:
        assert image.mode == "RGB" and image.size == (60, 80)


async def test_stream_limit_without_content_length(server, monkeypatch):
    session = MagicMock()
    response = session.get.return_value.__aenter__.return_value
    response.status = 200
    response.content_length = None
    monkeypatch.setattr(image_fetch, "_MAX_IMAGE_BYTES", 8)

    async def chunks(size):
        yield b"12345"
        yield b"6789"
        pytest.fail("Must stop reading after limit is exceeded")
    response.content.iter_chunked = MagicMock(side_effect=chunks)
    assert await ImageFetcher(session=session).fetch_async(URL) is None


def test_pixel_limit_precedes_conversion(monkeypatch):
    monkeypatch.setattr(Config, "PIPELINE_MODE", "gemini")
    with patch.object(Image, "open") as open_image:
        source = open_image.return_value.__enter__.return_value
        source.width, source.height = 8000, 4000
        with pytest.raises(ValueError, match="too large"):
            ImageFetcher._decode(io.BytesIO())
        source.load.assert_not_called()
