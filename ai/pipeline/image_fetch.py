"""Stage 1: Fetch images from Firebase Storage / arbitrary HTTPS URLs."""

import asyncio
import io
import logging
from typing import Optional

import aiohttp
from PIL import Image

logger = logging.getLogger(__name__)


class ImageFetcher:
    """Download images from URLs (async); ``file://`` / absolute paths load locally."""

    def __init__(
        self, timeout: int = 30, *, session: Optional[aiohttp.ClientSession] = None
    ):
        self.timeout = timeout
        self.session = session

    async def fetch_async(self, url: str) -> Optional[Image.Image]:
        if url.startswith("file://") or (url.startswith("/") and not url.startswith("//")):
            return await asyncio.to_thread(self._load_local, url.removeprefix("file://"))

        try:
            if self.session is not None:
                data = await self._download(self.session, url)
            else:
                async with aiohttp.ClientSession() as session:
                    data = await self._download(session, url)
            if data is None:
                return None
            return await asyncio.to_thread(self._decode, io.BytesIO(data))
        except Exception as e:
            logger.warning("Image download or decoding failed: %s", type(e).__name__)
            return None

    async def _download(self, session: aiohttp.ClientSession, url: str) -> Optional[bytes]:
        timeout = aiohttp.ClientTimeout(total=self.timeout)
        async with session.get(url, timeout=timeout) as response:
            if response.status != 200:
                logger.warning("Image download failed: HTTP %d", response.status)
                return None
            return await response.read()

    @staticmethod
    def _decode(source: str | io.BytesIO) -> Image.Image:
        with Image.open(source) as image:
            return image.convert("RGB")

    @staticmethod
    def _load_local(path: str) -> Optional[Image.Image]:
        try:
            return ImageFetcher._decode(path)
        except Exception as e:
            logger.warning("Local image read failed: %s", type(e).__name__)
            return None
