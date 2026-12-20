"""Public entry points shared by the API and the evaluation scripts."""

from ai.config import Config

from .base import DetectedObject, ImagePipeline, PipelineResult
from .boxer_lifter import BoxerLifter, BoxerObb
from .depth_estimation import DepthEstimator
from .fake_pipeline import FakePipeline
from .furniture_pipeline import FurniturePipeline
from .image_fetch import ImageFetcher
from .owlv2_detection import Owlv2Detector


def create_pipeline(device=None) -> ImagePipeline:
    """Build a fully functional server pipeline for one device."""
    if Config.pipeline_mode() == "fake":
        return FakePipeline(device=device)
    pipeline = FurniturePipeline(device=device)
    # Research scripts may inspect a missing net, but a server must never
    # advertise a device that can only return zero dimensions.
    if pipeline.boxer.net is None:
        raise RuntimeError("BoxerNet unavailable. Check BOXER_CHECKPOINT and BOXER_REPO_PATH.")
    return pipeline


__all__ = [
    "ImagePipeline",
    "ImageFetcher",
    "Owlv2Detector",
    "DepthEstimator",
    "BoxerLifter",
    "BoxerObb",
    "FurniturePipeline",
    "DetectedObject",
    "PipelineResult",
    "create_pipeline",
]
