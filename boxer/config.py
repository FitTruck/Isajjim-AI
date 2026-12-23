"""Settings used only by the local Boxer models."""

import os
from typing import Optional


class BoxerConfig:
    # ---------------- OWLv2 detection ----------------
    OWLV2_MODEL: str = os.environ.get(
        "OWLV2_MODEL", "google/owlv2-base-patch16-ensemble"
    )
    OWLV2_CONFIDENCE: float = float(os.environ.get("OWLV2_CONFIDENCE", "0.25"))
    OWLV2_CHUNK_SIZE: int = int(os.environ.get("OWLV2_CHUNK_SIZE", "256"))
    OWLV2_CLASSES_CSV: Optional[str] = os.environ.get("OWLV2_CLASSES_CSV")
    CLOTHING_MODEL_PATH: Optional[str] = os.environ.get("CLOTHING_MODEL_PATH")

    # ---------------- Depth estimation (Depth Pro) ----------------
    DEPTH_PRO_MODEL: str = os.environ.get("DEPTH_PRO_MODEL", "apple/DepthPro-hf")

    # Clamp BoxerNet output dims to per-class physical ranges (common/dimension_bounds.py).
    SANITIZE_DIMENSIONS: bool = os.environ.get("SANITIZE_DIMENSIONS", "true").lower() == "true"
    # SANITIZE_MODE: "clamp" (legacy binary clamp/replace) | "fused"
    # (prob-weighted continuous prior fusion + aspect-preserving scale branch).
    SANITIZE_MODE: str = os.environ.get("SANITIZE_MODE", "clamp").lower()

    # ---------------- Boxer (3D OBB lifting) ----------------
    BOXER_REPO_PATH: str = os.environ.get(
        "BOXER_REPO_PATH",
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "third_party", "boxer"),
    )
    BOXER_CHECKPOINT: Optional[str] = os.environ.get("BOXER_CHECKPOINT")
    # Inference autocast precision for BoxerNet. "auto" picks per GPU
    # architecture (bf16 on Ampere+/L4, fp16 on Turing/T4, fp32 otherwise);
    # override with "bf16" | "fp16" | "fp32". See boxer/precision.py.
    BOXER_AUTOCAST: str = os.environ.get("BOXER_AUTOCAST", "auto").lower()
