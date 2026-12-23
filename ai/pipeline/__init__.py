"""Public entry points shared by the API and the evaluation scripts."""

from importlib import import_module

from ai.config import Config

from .base import DetectedObject, ImagePipeline, PipelineResult
from .image_fetch import ImageFetcher

# Keep public imports such as `from ai.pipeline import BoxerLifter` available
# without loading model dependencies when routes import the shared contract.
_LAZY_CLASSES = {
    "BoxerLifter": ".boxer_lifter",
    "BoxerObb": ".boxer_lifter",
    "DepthEstimator": ".depth_estimation",
    "FakePipeline": ".fake_pipeline",
    "FurniturePipeline": ".furniture_pipeline",
    "GeminiPipeline": ".gemini_pipeline",
    "Owlv2Detector": ".owlv2_detection",
}


def __getattr__(name: str):
    if name not in _LAZY_CLASSES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(_LAZY_CLASSES[name], __name__), name)


def create_pipeline(device=None) -> ImagePipeline:
    """Build a fully functional server pipeline for one pool slot."""
    mode = Config.pipeline_mode()
    if mode == "fake":
        from .fake_pipeline import FakePipeline

        return FakePipeline(device=device)
    if mode == "gemini":
        from .gemini_pipeline import GeminiPipeline

        return GeminiPipeline(device=device)
    from .furniture_pipeline import FurniturePipeline

    pipeline = FurniturePipeline(device=device)
    # Research scripts may inspect a missing net, but a server must never
    # advertise a device that can only return zero dimensions.
    if pipeline.boxer.net is None:
        raise RuntimeError("BoxerNet unavailable. Check BOXER_CHECKPOINT and BOXER_REPO_PATH.")
    return pipeline


__all__ = [
    "ImagePipeline",
    "ImageFetcher",
    *_LAZY_CLASSES,
    "DetectedObject",
    "PipelineResult",
    "create_pipeline",
]
