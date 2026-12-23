"""AI module configuration."""

import os
from typing import List, Optional


class Config:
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

    # Clamp BoxerNet output dims to per-class physical ranges (ai/pipeline/dimension_bounds.py).
    SANITIZE_DIMENSIONS: bool = os.environ.get("SANITIZE_DIMENSIONS", "true").lower() == "true"
    # SANITIZE_MODE: "clamp" (legacy binary clamp/replace) | "fused"
    # (prob-weighted continuous prior fusion + aspect-preserving scale branch).
    SANITIZE_MODE: str = os.environ.get("SANITIZE_MODE", "clamp").lower()


    # ---------------- Boxer (3D OBB lifting) ----------------
    BOXER_REPO_PATH: str = os.environ.get(
        "BOXER_REPO_PATH",
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "boxer"),
    )
    BOXER_CHECKPOINT: Optional[str] = os.environ.get("BOXER_CHECKPOINT")
    # Inference autocast precision for BoxerNet. "auto" picks per GPU
    # architecture (bf16 on Ampere+/L4, fp16 on Turing/T4, fp32 otherwise);
    # override with "bf16" | "fp16" | "fp32". See ai/gpu/precision.py.
    BOXER_AUTOCAST: str = os.environ.get("BOXER_AUTOCAST", "auto").lower()

    # ---------------- Pipeline mode ----------------
    # "boxer" runs local models, "gemini" uses a remote model, and "fake"
    # returns fixed objects for cross-service E2E tests.
    PIPELINE_MODE: str = os.environ.get("PIPELINE_MODE", "boxer").lower()
    GEMINI_IMAGE_HOSTS = frozenset(
        host.strip().lower() for host in os.getenv("GEMINI_IMAGE_HOSTS", "").split(",")
        if host.strip()
    )

    @staticmethod
    def pipeline_mode() -> str:
        if Config.PIPELINE_MODE not in ("boxer", "gemini", "fake"):
            raise ValueError(
                f"PIPELINE_MODE must be 'boxer', 'gemini' or 'fake', got {Config.PIPELINE_MODE!r}"
            )
        return Config.PIPELINE_MODE

    @staticmethod
    def gemini_concurrency() -> int:
        """Per-process number of simultaneous Gemini requests."""
        error = "GEMINI_CONCURRENCY must be an integer from 1 to 8"
        try:
            count = int(os.environ.get("GEMINI_CONCURRENCY", "2"))
        except ValueError:
            raise ValueError(error) from None
        if not 1 <= count <= 8:
            raise ValueError(error)
        return count

    # ---------------- Device pool ----------------
    # DEVICES="cuda:0,cuda:1" / "mps" / "cpu" overrides auto-detection
    # (all CUDA GPUs -> MPS -> CPU).
    DEVICES: Optional[str] = os.environ.get("DEVICES")

    @staticmethod
    def get_available_devices() -> List[str]:
        """Allocate one pool slot per remote request or local device."""
        if Config.pipeline_mode() == "gemini":
            return [f"gemini:{i}" for i in range(Config.gemini_concurrency())]
        if Config.DEVICES:
            return [d.strip() for d in Config.DEVICES.split(",") if d.strip()]
        import torch

        if torch.cuda.is_available():
            return [f"cuda:{i}" for i in range(torch.cuda.device_count())]
        if torch.backends.mps.is_available():
            return ["mps"]
        return ["cpu"]

    @staticmethod
    def get_default_device() -> str:
        """Single best device when caller does not specify (for ad-hoc instantiations)."""
        if Config.pipeline_mode() == "gemini":
            return "gemini:0"
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
