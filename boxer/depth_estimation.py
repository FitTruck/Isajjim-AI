"""Stage 3: Monocular metric depth estimation with Apple Depth Pro.

Depth Pro gives metric depth plus a predicted focal length in pixels, so
`BoxerLifter` can use real intrinsics instead of a synthetic FOV. A load
failure raises: an up-to-scale fallback would silently produce wrong mm.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from PIL import Image

from boxer.config import BoxerConfig
from common.config import Config

logger = logging.getLogger(__name__)


@dataclass
class DepthResult:
    depth: np.ndarray  # (H, W) float32, meters
    focal_length_px: Optional[float] = None


class DepthEstimator:
    """`apple/DepthPro-hf` via transformers (cuda / mps / cpu)."""

    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None):
        from transformers import DepthProForDepthEstimation, DepthProImageProcessorFast

        self.model_name = model_name or BoxerConfig.DEPTH_PRO_MODEL
        self.device = device or Config.get_default_device()
        logger.info(f"Loading Depth Pro on {self.device}: {self.model_name}")
        self.processor = DepthProImageProcessorFast.from_pretrained(self.model_name)
        self.model = (
            DepthProForDepthEstimation.from_pretrained(self.model_name)
            .to(self.device)
            .eval()
        )

    @torch.inference_mode()
    def estimate(self, image: Image.Image) -> DepthResult:
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        post = self.processor.post_process_depth_estimation(
            outputs, target_sizes=[(image.height, image.width)]
        )[0]
        depth_t = post["predicted_depth"]
        if isinstance(depth_t, torch.Tensor):
            depth = depth_t.detach().cpu().float().numpy()
        else:
            depth = np.asarray(depth_t, dtype=np.float32)

        # HF DepthPro post-processing key is `focal_length` (in pixels).
        fl = post.get("focal_length", post.get("focallength_px"))
        if isinstance(fl, torch.Tensor):
            fl = float(fl.item())
        elif fl is not None:
            fl = float(fl)
        return DepthResult(depth=depth.astype(np.float32), focal_length_px=fl)
