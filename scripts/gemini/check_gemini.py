"""One public test photo or a saved, offline room. Never contact the backend."""

import argparse
import json
import logging
from pathlib import Path

from common.base import ImagePipeline, PipelineResult
from common.image_fetch import ImageFetcher
from gemini.pipeline import GeminiPipeline
from gemini.schema import parse_response, unique_keys


def replay(path: Path) -> PipelineResult:
    saved = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
    width, height = saved["size"]
    if not all(type(n) is int and 0 < n <= 1_000_000 for n in (width, height)):
        raise ValueError("Invalid saved image dimensions")
    return PipelineResult(1, None, parse_response(saved["response"], (width, height), 1))


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", type=Path, metavar="JSON", help="local room fixture, no network")
    mode.add_argument("--live", type=Path, metavar="PHOTO",
                      help="send a photo to Google and any explicitly enabled fallback provider")
    args = cli.parse_args()
    if args.replay is not None:
        result = replay(args.replay)
    else:
        # Keep usage on stderr so the callback JSON on stdout remains machine-readable.
        logging.basicConfig(level=logging.INFO)
        pipeline = GeminiPipeline()
        with ImageFetcher._decode(str(args.live)) as image:
            result = pipeline.process_pil(image, image_id=1)
    if result.error:
        cli.error(result.error)
    print(json.dumps(ImagePipeline.to_json_response([result]), indent=2))


if __name__ == "__main__":
    main()
