"""Pipeline mode, pool slots and trusted photo hosts. Model settings live in boxer/config.py."""

import os
from typing import List, Optional


class Config:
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
