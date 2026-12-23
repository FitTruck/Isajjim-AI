"""ImageFetcher against local files and a loopback photo server."""

import asyncio
import io
import ssl
from unittest.mock import Mock

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from common import image_fetch
from common.image_fetch import ImageFetcher


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr(image_fetch, "_RETRY_DELAYS", (0, 0))


def _png_bytes() -> bytes:
    img = Image.new("RGB", (10, 10), color="red")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestImageFetcher:
    def test_local_file_loads(self, tmp_path):
        path = tmp_path / "img.png"
        path.write_bytes(_png_bytes())
        fetcher = ImageFetcher()
        img = fetcher._load_local(str(path))
        assert img is not None
        assert img.size == (10, 10)

    @pytest.mark.asyncio
    async def test_fetch_async_returns_none_on_404(self):
        fetcher = ImageFetcher(timeout=1)
        # We can't easily intercept aiohttp without extra deps; verify graceful failure
        result = await fetcher.fetch_async("http://127.0.0.1:1/nonexistent.jpg")
        assert result is None


class PhotoServer:
    """Plays one scripted reply per request, then repeats the last one."""

    def __init__(self, *replies):
        self.replies, self.calls = replies, 0

    async def handle(self, request):
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        if reply == "drop":
            request.transport.close()
            return web.Response()
        if reply == "cut":  # connection lost halfway through the photo
            response = web.StreamResponse(headers={"Content-Length": "5000"})
            await response.prepare(request)
            await response.write(b"half")
            request.transport.close()
            return response
        if reply == "hang":
            await asyncio.sleep(0.5)
        if isinstance(reply, int):
            return web.Response(status=reply)
        return web.Response(body=reply if isinstance(reply, bytes) else _png_bytes())

    async def fetch(self, timeout=5):
        app = web.Application()
        app.router.add_get("/photo.png", self.handle)
        async with TestServer(app) as server, aiohttp.ClientSession() as session:
            fetcher = ImageFetcher(timeout=timeout, session=session)
            return await fetcher.fetch_async(str(server.make_url("/photo.png")))


@pytest.mark.parametrize("failure", ["drop", "cut", 408, 429, 500, 502, 503, 504])
async def test_temporary_failure_is_downloaded_again(failure):
    server = PhotoServer(failure, failure, "ok")
    image = await server.fetch()
    assert image is not None and image.size == (10, 10)
    assert server.calls == 3


async def test_timeout_is_downloaded_again():
    server = PhotoServer("hang", "ok")
    assert await server.fetch(timeout=0.2) is not None
    assert server.calls == 2


async def test_gives_up_after_three_downloads():
    server = PhotoServer(503)
    assert await server.fetch() is None
    assert server.calls == 3


@pytest.mark.parametrize("reply", [400, 401, 403, 404, 410, b"not an image"])
async def test_permanent_failure_is_not_downloaded_again(reply):
    server = PhotoServer(reply)
    assert await server.fetch() is None
    assert server.calls == 1


async def test_rejected_certificate_is_not_retried():
    error = aiohttp.ClientConnectorCertificateError(Mock(), ssl.SSLCertVerificationError())
    session = Mock(get=Mock(side_effect=error))
    assert await ImageFetcher(session=session).fetch_async("https://photos.invalid/1.jpg") is None
    session.get.assert_called_once()


async def test_cancelled_download_is_not_retried():
    session = Mock(get=Mock(side_effect=asyncio.CancelledError))
    with pytest.raises(asyncio.CancelledError):
        await ImageFetcher(session=session).fetch_async("https://photos.invalid/1.jpg")
    session.get.assert_called_once()
