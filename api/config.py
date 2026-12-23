"""API configuration. Set thread caps and MPS fallback before any torch import."""

import os
import re

from yarl import URL

from common.config import Config

# ---- Pre-torch env -------------------------------------------------------
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

if Config.PIPELINE_MODE != "gemini":
    import torch

    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(4)

# ---- Callback ------------------------------------------------------------
CALLBACK_URL_TEMPLATE: str = os.environ.get(
    "CALLBACK_URL_TEMPLATE",
    "" if Config.PIPELINE_MODE == "gemini" else "https://api.isajjim.kro.kr/api/v1/estimates/{estimateId}/callback",
)
CALLBACK_TIMEOUT_SECONDS: int = int(os.environ.get("CALLBACK_TIMEOUT_SECONDS", "30"))
CALLBACK_RETRY_COUNT: int = int(os.environ.get("CALLBACK_RETRY_COUNT", "1"))
# Shared secret with Isajjim-Backend (`auth.internal-token` ← `AUTH_TOKEN`).
# Sent as the `X-Internal-Token` header; backend rejects requests without it.
X_INTERNAL_TOKEN: str = os.environ.get("AUTH_TOKEN", "")


def validate_gemini_access() -> None:
    """Require the same service credential as Backend's CallbackAuthorization."""
    if not re.fullmatch(r"[A-Za-z0-9_+/=-]{32,256}", X_INTERNAL_TOKEN):
        raise ValueError("Set a valid shared AUTH_TOKEN for Gemini requests")
    if X_INTERNAL_TOKEN == os.getenv("GEMINI_API_KEY", "").strip():
        raise ValueError("AUTH_TOKEN and GEMINI_API_KEY must be different")
    if not Config.GEMINI_IMAGE_HOSTS or any(
        not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", host) for host in Config.GEMINI_IMAGE_HOSTS
    ):
        raise ValueError("Set GEMINI_IMAGE_HOSTS to a comma-separated list of host names")
    try:
        resolved = CALLBACK_URL_TEMPLATE.replace("{estimateId}", "1")
        target = URL(resolved)
        valid = (
            target.raw_host and target.port and target.raw_user is None and target.raw_password is None
            and CALLBACK_URL_TEMPLATE.count("{estimateId}") == 1
            and "{estimateId}" in URL(CALLBACK_URL_TEMPLATE).path
            and "{" not in resolved and "}" not in resolved
            and not target.query_string and not target.fragment
            and (target.scheme == "https" or (
                target.scheme == "http" and target.raw_host in {"127.0.0.1", "::1", "localhost"}
            ))
        )
    except ValueError:
        valid = False
    if not valid:
        raise ValueError("Set CALLBACK_URL_TEMPLATE to HTTPS or a loopback server with {estimateId}")
