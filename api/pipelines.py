"""Build the pipeline selected by PIPELINE_MODE. The only place that knows every mode."""

from common.base import ImagePipeline
from common.config import Config


def create_pipeline(device=None) -> ImagePipeline:
    """Build a fully functional server pipeline for one pool slot.

    Imports stay inside each branch so one mode never loads another's packages.
    """
    mode = Config.pipeline_mode()
    if mode == "fake":
        from common.fake_pipeline import FakePipeline

        return FakePipeline(device=device)
    if mode == "gemini":
        from gemini.pipeline import GeminiPipeline

        return GeminiPipeline(device=device)
    from boxer.pipeline import FurniturePipeline

    pipeline = FurniturePipeline(device=device)
    # Research scripts may inspect a missing net, but a server must never
    # advertise a device that can only return zero dimensions.
    if pipeline.boxer.net is None:
        raise RuntimeError("BoxerNet unavailable. Check BOXER_CHECKPOINT and BOXER_REPO_PATH.")
    return pipeline
