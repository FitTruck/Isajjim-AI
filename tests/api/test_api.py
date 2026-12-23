"""API smoke tests. The fake pipeline still downloads images and posts callbacks."""

import io
from unittest.mock import AsyncMock

import httpx
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from api.app import app


@pytest.fixture
async def client():
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        yield client


class TestHealth:
    async def test_health_uses_the_first_working_device(self, client, monkeypatch):
        from api import pipelines as pipeline
        from common.config import Config

        def load(device):
            if device == "cuda:0":
                raise RuntimeError("model unavailable")
            return object()

        monkeypatch.setattr(Config, "DEVICES", "cuda:0,cpu")
        monkeypatch.setattr(pipeline, "create_pipeline", load)
        async with app.router.lifespan_context(app):
            assert (await client.get("/health")).json()["device"] == "cpu"
            assert (await client.get("/gpu-status")).json()["pipelines_initialized"] == 1

    async def test_health_endpoint(self, client):
        r = await client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "healthy"
        assert body["device"] == "unavailable"

    async def test_gpu_status_endpoint(self, client):
        r = await client.get("/gpu-status")
        assert r.status_code == 200
        body = r.json()
        # Pool may not be initialized in unit tests; the route still returns a dict.
        assert "total_gpus" in body
        assert "gpus" in body
        assert body["available_devices"] == body["pipelines_initialized"] == 0


class TestAnalyzeFurniture:
    async def test_download_and_callback_over_http(self, client, monkeypatch):
        from api.services import callback
        from common.config import Config

        callbacks = []

        async def photo(request):
            buffer = io.BytesIO()
            Image.new("RGB", (120, 80)).save(buffer, format="PNG")
            return web.Response(body=buffer.getvalue(), content_type="image/png")

        async def receive(request):
            token = request.headers.get("X-Internal-Token")
            callbacks.append((request.path, token, await request.json()))
            return web.Response(status=204)

        backend = web.Application()
        backend.router.add_get("/photo", photo)
        backend.router.add_post("/estimates/{id}/callback", receive)
        monkeypatch.setattr(Config, "PIPELINE_MODE", "fake")
        monkeypatch.setattr(Config, "DEVICES", "cpu")
        monkeypatch.setattr(callback, "X_INTERNAL_TOKEN", "test-token")
        async with TestServer(backend) as server:
            origin = str(server.make_url("/"))
            monkeypatch.setattr(
                callback, "CALLBACK_URL_TEMPLATE", origin + "estimates/{estimateId}/callback"
            )
            async with app.router.lifespan_context(app):
                for estimate_id, paths in [(7, ["photo", "photo"]), (8, ["missing"]), (9, ["missing", "photo"])]:
                    urls = [{"id": i, "url": origin + path} for i, path in enumerate(paths, 1)]
                    response = await client.post(
                        "/analyze-furniture", json={"estimate_id": estimate_id, "image_urls": urls}
                    )
                    assert response.json()["status"] == "processing"

        assert len(callbacks) == 3
        path, token, payload = callbacks[0]
        assert (path, token) == ("/estimates/7/callback", "test-token")
        assert payload["results"][0]["image_id"] == 1
        assert payload["results"][0]["objects"][0]["object_id"] == "1:0"
        assert payload["results"][1]["image_id"] == 2
        assert payload["results"][1]["objects"][0]["object_id"] == "1:0"
        assert payload["results"][1]["objects"][0]["match_method"] == "DUPLICATE"
        assert payload["results"][1]["objects"][0]["width"] == 2000
        assert callbacks[1] == (
            "/estimates/8/callback", "test-token", {"error": "All images failed to process"}
        )
        assert callbacks[2] == (
            "/estimates/9/callback", "test-token", {"error": "Some images failed to process"}
        )

    async def test_empty_image_urls_rejected(self, client):
        # Pydantic min_length=1 → 422
        r = await client.post("/analyze-furniture", json={"estimate_id": 1, "image_urls": []})
        assert r.status_code == 422

    async def test_duplicate_image_ids_rejected_before_starting_a_job(self, client, monkeypatch):
        job = AsyncMock()
        monkeypatch.setattr("api.routes.furniture._analyze_and_callback", job)
        urls = [{"id": 8, "url": "https://x/a"}, {"id": 8, "url": "https://x/b"}]
        r = await client.post("/analyze-furniture", json={"estimate_id": 1, "image_urls": urls})
        assert r.status_code == 422
        job.assert_not_awaited()

    async def test_too_many_image_urls_rejected(self, client):
        urls = [{"id": i, "url": f"https://x/{i}.jpg"} for i in range(21)]
        r = await client.post(
            "/analyze-furniture", json={"estimate_id": 1, "image_urls": urls}
        )
        assert r.status_code == 422
