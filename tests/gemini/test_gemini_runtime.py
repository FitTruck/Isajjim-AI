"""Gemini deployment uses logical pool slots and never probes local model hardware."""

import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from common.config import Config

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def gemini_mode(monkeypatch):
    monkeypatch.setattr(Config, "PIPELINE_MODE", "gemini")
    monkeypatch.setattr(Config, "DEVICES", "cuda:0,cuda:1,cpu")


@pytest.mark.parametrize("count", [1, 8])
def test_gemini_uses_logical_slots_only(gemini_mode, monkeypatch, count):
    monkeypatch.setenv("GEMINI_CONCURRENCY", str(count))
    assert Config.get_available_devices() == [f"gemini:{i}" for i in range(count)]


@pytest.mark.parametrize("value", ["0", "-1", "9", "1.5", "", "many"])
def test_gemini_rejects_invalid_concurrency(gemini_mode, monkeypatch, value):
    monkeypatch.setenv("GEMINI_CONCURRENCY", value)
    with pytest.raises(ValueError, match="GEMINI_CONCURRENCY"):
        Config.get_available_devices()


@pytest.mark.parametrize("mode", ["boxer", "fake"])
def test_local_modes_ignore_gemini_settings(monkeypatch, mode):
    monkeypatch.setattr(Config, "PIPELINE_MODE", mode)
    monkeypatch.setattr(Config, "DEVICES", "cuda:0,cpu")
    monkeypatch.setenv("GEMINI_CONCURRENCY", "invalid")
    assert Config.get_available_devices() == ["cuda:0", "cpu"]


async def test_gemini_startup_propagates_configuration_errors(gemini_mode, monkeypatch):
    from api import app, config
    from api import pipelines as pipeline
    from common.gpu_pool_manager import get_gpu_pool

    monkeypatch.setattr(config, "X_INTERNAL_TOKEN", "test" * 8)
    monkeypatch.setattr(Config, "GEMINI_IMAGE_HOSTS", frozenset({"files.invalid"}))
    monkeypatch.delenv("GEMINI_CONCURRENCY", raising=False)
    monkeypatch.setenv("GEMINI_ALLOW_REQUESTS", "true")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    factory = Mock(wraps=pipeline.create_pipeline)
    monkeypatch.setattr(pipeline, "create_pipeline", factory)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        async with app.router.lifespan_context(app):
            pytest.fail("Gemini configuration errors must fail startup")
    factory.assert_called_once_with("gemini:0")
    with pytest.raises(RuntimeError, match="not initialized"):
        get_gpu_pool()


def test_gemini_boot_factory_and_health_do_not_import_local_models():
    # Other tests may have already loaded torch. Track even attempted imports
    # in a clean interpreter, including probes hidden behind exception handlers.
    script = """
import asyncio
import json
import sys

blocked = {"torch", "torchvision", "transformers", "boxer", "boxer.lifter",
           "boxer.depth_estimation", "boxer.owlv2_detection",
           "boxer.pipeline", "common.fake_pipeline"}
attempts = []

def block_network(event, args):
    if event in {"socket.getaddrinfo", "socket.connect"}:
        attempts.append(event)
        raise AssertionError(event)

sys.addaudithook(block_network)

class BlockModels:
    def find_spec(self, fullname, path, target=None):
        if fullname in blocked:
            attempts.append(fullname)
            raise ImportError(fullname)

sys.meta_path.insert(0, BlockModels())
from api import app
from common.config import Config
from common.gpu_pool_manager import get_gpu_pool
from gemini.pipeline import GeminiPipeline
from api.routes.health import gpu_status, health_check

async def run():
    assert Config.get_default_device() == "gemini:0"
    async with app.router.lifespan_context(app):
        assert (await health_check())["device"] == "gemini"
        status = json.loads((await gpu_status()).body)
        assert status["available_devices"] == status["pipelines_initialized"] == 2
        assert set(status["devices"]) == {"gemini:0", "gemini:1"}
        async with get_gpu_pool().pipeline_context("test") as (slot, pipeline):
            assert isinstance(pipeline, GeminiPipeline)
            assert pipeline.device == slot == "gemini:0"

asyncio.run(run())
assert not attempts, attempts
"""
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env={
            "PIPELINE_MODE": "GeMiNi",
            "DEVICES": "cuda:0",
            "GEMINI_ALLOW_REQUESTS": "true",
            "GEMINI_API_KEY": "test-only",
            "GEMINI_MODEL": "gemini-4-hydrogen",
            "AUTH_TOKEN": "test" * 8,
            "GEMINI_IMAGE_HOSTS": "files.invalid",
            "CALLBACK_URL_TEMPLATE": "http://127.0.0.1:1/estimates/{estimateId}/callback",
        },
        check=True,
        timeout=20,
    )


def test_missing_callback_cannot_inherit_production_address():
    result = subprocess.run(
        [sys.executable, "-c", "from api.config import validate_gemini_access; validate_gemini_access()"],
        cwd=ROOT,
        env={"PIPELINE_MODE": "gemini", "AUTH_TOKEN": "test" * 8, "GEMINI_IMAGE_HOSTS": "files.invalid"},
        capture_output=True, text=True, timeout=20,
    )
    assert result.returncode != 0
    assert "ValueError: Set CALLBACK_URL_TEMPLATE" in result.stderr


@pytest.mark.parametrize("mode,expected", [("GeMiNi", 0), ("boxer", 1)])
def test_entrypoint_requires_boxer_checkpoint_only_for_local_mode(tmp_path, mode, expected):
    result = subprocess.run(
        ["/bin/sh", "docker/entrypoint.sh", "true"],
        cwd=ROOT,
        env={"PIPELINE_MODE": mode, "BOXER_REPO_PATH": str(tmp_path)},
    )
    assert result.returncode == expected


@pytest.mark.parametrize("token,hosts", [("", {"one.invalid"}), ("a" * 32, set()),
                                         ("a" * 32, {"https://bad.invalid"}),
                                         ("b" * 32, {"one.invalid"})])
async def test_incomplete_server_settings_fail_startup(gemini_mode, monkeypatch, token, hosts):
    from api import app, config

    monkeypatch.setenv("GEMINI_API_KEY", "b" * 32)
    monkeypatch.setenv("GEMINI_ALLOW_REQUESTS", "true")
    monkeypatch.setattr(config, "X_INTERNAL_TOKEN", token)
    monkeypatch.setattr(Config, "GEMINI_IMAGE_HOSTS", hosts)
    with pytest.raises(ValueError, match="AUTH_TOKEN|GEMINI_IMAGE_HOSTS"):
        async with app.router.lifespan_context(app):
            pytest.fail("Unusable or shared credentials should prevent startup")


@pytest.mark.parametrize("template", [
    "http://outside.invalid/{estimateId}",
    "https://backend.invalid/no-placeholder",
    "https://token@backend.invalid/{estimateId}",
    "https://backend.invalid/{unknown}",
    "https://backend.invalid/{{estimateId}}",
    "https://backend.invalid:wrong/{estimateId}",
    "https://backend.invalid:98765/{estimateId}",
])
def test_internal_callback_protects_token(gemini_mode, monkeypatch, template):
    from api import config

    monkeypatch.setattr(config, "X_INTERNAL_TOKEN", "test" * 8)
    monkeypatch.setattr(Config, "GEMINI_IMAGE_HOSTS", frozenset({"photos.invalid"}))
    monkeypatch.setattr(config, "CALLBACK_URL_TEMPLATE", template)
    with pytest.raises(ValueError, match="CALLBACK_URL_TEMPLATE"):
        config.validate_gemini_access()
