"""Replay numbered Gemini room JSON and original PNG pairs into one offline callback."""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.base import ImagePipeline, PipelineResult
from common.config import Config
from common.gpu_pool_manager import GPUPoolManager
from common.image_fetch import ImageFetcher
from gemini.schema import parse_response


class _LocalPhotos(ImageFetcher):
    async def fetch_async(self, url):
        return await asyncio.to_thread(self._decode, url)


class _SavedRooms(ImagePipeline):
    def __init__(self, rooms: Path):
        super().__init__()
        self.rooms = rooms

    def process_pil(self, image, image_id=None, image_url=None):
        path = self.rooms / Path(image_url).with_suffix(".json").name
        # Raw room files contain only completed candidate text. Pass it verbatim
        # to the production validator, including its duplicate JSON key checks.
        text = path.read_text(encoding="utf-8")
        response = {"candidates": [{
            "finishReason": "STOP", "content": {"parts": [{"text": text}]},
        }]}
        objects = parse_response(response, image.size, image_id)
        return PipelineResult(image_id, image_url, objects)


async def replay(rooms: Path, images: Path, repeat_first: bool = False) -> dict:
    names = sorted(path.stem for path in rooms.glob("[0-9][0-9].json"))
    photos = sorted(path.stem for path in images.glob("[0-9][0-9].png"))
    if not names or names != photos or names != [f"{i:02}" for i in range(1, len(names) + 1)]:
        raise ValueError("Expected matching consecutive 01.json/01.png pairs starting at 01")
    if repeat_first:
        names.append(names[0])

    # Import the service in Gemini mode to avoid loading PyTorch. Only the
    # local adapter reads images. The server's HTTPS policy stays unchanged.
    with patch.object(Config, "PIPELINE_MODE", "gemini"):
        from api.models import AnalyzeFurnitureRequest
        from api.services import analysis

        request = AnalyzeFurnitureRequest(estimate_id=1, image_urls=[
            {"id": i, "url": str(images / f"{name}.png")} for i, name in enumerate(names, 1)
        ])
        items = [(item.id, item.url) for item in request.image_urls]
        pool = GPUPoolManager(["offline"])
        await pool.initialize_pipelines(lambda _: _SavedRooms(rooms), skip_on_error=False)
        with patch.object(analysis, "ImageFetcher", _LocalPhotos):
            results = await analysis.analyze_images(pool, request.estimate_id, items)
    # The service parses just one answer per frame. Reject competing files even
    # if the worker that won the race failed to parse its answer.
    for result in results[:len(photos)]:
        if result.duplicate_of is not None:
            raise ValueError(
                f"{result.image_id:02}.png duplicates {result.duplicate_of:02}.png. "
                "Use distinct source photos and --repeat-first to test a copy."
            )
    failed = [str(r.image_id) for r in results if r.error]
    if failed:
        raise ValueError(f"Replay failed for image IDs {', '.join(failed)}")
    if repeat_first and results[-1].duplicate_of != 1:
        raise ValueError("The appended photo was not recognized as a copy of 01.png")
    return ImagePipeline.to_json_response(results)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True, help="01.json, 02.json, ... with objects")
    cli.add_argument("--images", type=Path, required=True, help="01.png, 02.png, ... originals")
    cli.add_argument("--output", type=Path, required=True, help="callback JSON destination")
    cli.add_argument("--repeat-first", action="store_true", help="append the first photo as a copy")
    args = cli.parse_args()
    try:
        for directory, suffix in ((args.input, "json"), (args.images, "png")):
            sources = directory.glob(f"[0-9][0-9].{suffix}")
            if args.output.exists() and any(args.output.samefile(path) for path in sources):
                cli.error("--output must be separate from all input photos and room files")
        callback = asyncio.run(replay(args.input, args.images, args.repeat_first))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(callback, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
