"""Stage 1: Fetch images from Firebase Storage / arbitrary HTTPS URLs."""

import asyncio
import io
import logging
from typing import Optional

import aiohttp
from PIL import Image, ImageOps
from yarl import URL

from common.config import Config

logger = logging.getLogger(__name__)
_MAX_IMAGE_BYTES = 20 * 1024 * 1024
# One bad photo fails the whole estimate, so ride out short storage outages.
_RETRY_DELAYS = (1, 2)  # seconds before the second and third download
_RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
_GEMINI_FORMATS = ("JPEG", "PNG", "WEBP", "GIF", "AVIF")

if Config.PIPELINE_MODE == "gemini":
    # The dedicated Gemini install includes this decoder for iPhone photos.
    try:
        from pillow_heif import register_heif_opener
    except ImportError:
        logger.warning("HEIF decoder unavailable. Install requirements-gemini.txt for HEIC support.")
    else:
        register_heif_opener()
        _GEMINI_FORMATS += ("HEIF",)


class _TemporaryStatus(Exception):
    """The photo server may answer the same request correctly in a moment."""


def _reason(exc: Exception) -> str:
    """Name the failure without logging the photo host or URL."""
    return str(exc) if isinstance(exc, _TemporaryStatus) else type(exc).__name__


def _is_temporary(exc: Exception) -> bool:
    # A rejected certificate is also a connection error, but it stays rejected.
    if isinstance(exc, (aiohttp.ClientSSLError, aiohttp.ClientConnectorCertificateError)):
        return False
    return isinstance(exc, (
        _TemporaryStatus, asyncio.TimeoutError, aiohttp.ClientConnectionError, aiohttp.ClientPayloadError,
    ))


def allowed_gemini_source(url: str) -> bool:
    """Use the downloader's URL parser. Only trusted HTTPS origins may supply pixels."""
    try:
        parsed = URL(url)
        return (
            parsed.scheme == "https" and parsed.port == 443
            and parsed.raw_user is None and parsed.raw_password is None
            and parsed.raw_host in Config.GEMINI_IMAGE_HOSTS
        )
    except ValueError:
        return False


class ImageFetcher:
    """Download images from URLs (async); ``file://`` / absolute paths load locally."""

    def __init__(
        self, timeout: int = 30, *, session: Optional[aiohttp.ClientSession] = None
    ):
        self.timeout = timeout
        self.session = session

    async def fetch_async(self, url: str) -> Optional[Image.Image]:
        if Config.PIPELINE_MODE == "gemini" and not allowed_gemini_source(url):
            return None
        if url.startswith("file://") or (url.startswith("/") and not url.startswith("//")):
            return await asyncio.to_thread(self._load_local, url.removeprefix("file://"))

        try:
            if self.session is not None:
                data = await self._download_with_retry(self.session, url)
            else:
                async with aiohttp.ClientSession() as session:
                    data = await self._download_with_retry(session, url)
            if data is None:
                return None
            return await asyncio.to_thread(self._decode, io.BytesIO(data))
        except Exception as e:
            logger.warning("Image download or decoding failed: %s", _reason(e))
            return None

    async def _download_with_retry(self, session: aiohttp.ClientSession, url: str) -> Optional[bytes]:
        for delay in _RETRY_DELAYS:
            try:
                return await self._download(session, url)
            except Exception as exc:
                if not _is_temporary(exc):
                    raise
                logger.warning("Image download interrupted: %s. Retrying in %ss", _reason(exc), delay)
            await asyncio.sleep(delay)
        return await self._download(session, url)

    async def _download(self, session: aiohttp.ClientSession, url: str) -> Optional[bytes]:
        timeout = aiohttp.ClientTimeout(total=self.timeout)
        remote = Config.PIPELINE_MODE == "gemini"
        async with session.get(url, timeout=timeout, allow_redirects=not remote) as response:
            if response.status in _RETRY_STATUSES:
                raise _TemporaryStatus(f"HTTP {response.status}")
            if response.status != 200:
                logger.warning("Image download failed: HTTP %d", response.status)
                return None
            if not remote:
                return await response.read()
            if (response.content_length or 0) > _MAX_IMAGE_BYTES:
                return None
            body = bytearray()
            async for chunk in response.content.iter_chunked(64 * 1024):
                if len(body) + len(chunk) > _MAX_IMAGE_BYTES:
                    return None
                body.extend(chunk)
            return bytes(body)

    @staticmethod
    def _decode(source: str | io.BytesIO) -> Image.Image:
        remote = Config.PIPELINE_MODE == "gemini"
        formats = _GEMINI_FORMATS if remote else None
        with Image.open(source, formats=formats) as image:
            if remote and image.width * image.height > 25_000_000:
                raise ValueError("Image too large")
            return ImageOps.exif_transpose(image).convert("RGB")

    @staticmethod
    def _load_local(path: str) -> Optional[Image.Image]:
        try:
            return ImageFetcher._decode(path)
        except Exception as e:
            logger.warning("Local image read failed: %s", type(e).__name__)
            return None
