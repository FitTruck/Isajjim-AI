"""Shared pytest fixtures."""

import os
import sys

# Tests use explicit loopback servers or mocks. Never inherit deployed credentials
# or contact the service's default callback endpoint during request validation.
os.environ["CALLBACK_URL_TEMPLATE"] = "http://127.0.0.1:1/estimates/{estimateId}/callback"
os.environ["AUTH_TOKEN"] = ""
for name in (
    "GEMINI_API_KEY", "GEMINI_ALLOW_REQUESTS", "GEMINI_MODEL", "GEMINI_FALLBACK_MODEL",
    "VISION_FALLBACK_ALLOW_REQUESTS", "VISION_FALLBACK_MODEL",
    "VISION_FALLBACK_API_KEY", "VISION_FALLBACK_HOST",
):
    os.environ.pop(name, None)
if os.environ.get("PIPELINE_MODE", "").lower() != "gemini":
    os.environ.pop("PIPELINE_MODE", None)

# Make repo root importable.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
