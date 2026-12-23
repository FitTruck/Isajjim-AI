"""No outgoing requests. Exercise exactly one attempt per configured model."""
import json
import socket
import ssl
from http.client import IncompleteRead
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from common.config import Config
from gemini.pipeline import GeminiPipeline


@pytest.fixture
def chain(monkeypatch):
    monkeypatch.setattr(Config, "PIPELINE_MODE", "gemini")
    for k, v in {
        "GEMINI_ALLOW_REQUESTS": "true", "GEMINI_API_KEY": "google-test-key",
        "GEMINI_MODEL": "gemini-4-hydrogen", "GEMINI_FALLBACK_MODEL": "gemini-3.1-flash-lite",
        "VISION_FALLBACK_ALLOW_REQUESTS": "true", "VISION_FALLBACK_HOST": "backup.invalid",
        "VISION_FALLBACK_MODEL": "other-vlm", "VISION_FALLBACK_API_KEY": "backup-test-key",
    }.items():
        monkeypatch.setenv(k, v)
    with patch("gemini.pipeline.HTTPSConnection") as gateway:
        yield gateway


def reply(status=200, *, other=False, answer='{"objects":[]}'):
    conn = MagicMock()
    res = conn.getresponse.return_value
    res.status = status
    payload = ({"choices": [{"finish_reason": "stop", "message": {"content": answer}}]}
               if other else {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": answer}]}}]})
    res.read.return_value = json.dumps(payload).encode()
    return conn


def run():
    with Image.new("RGB", (25, 10)) as image:
        return GeminiPipeline().process_pil(image, 123, "https://files.invalid/hidden")


def test_first_success_stops_even_for_empty_room(chain):
    chain.side_effect = [reply()]
    assert not run().error
    assert chain.call_count == 1


def test_second_model_success(chain, caplog):
    a, b = reply(503), reply()
    chain.side_effect = [a, b]
    with caplog.at_level("INFO"):
        assert not run().error
    assert "gemini-3.1-flash-lite" in b.request.call_args.args[1]
    assert b.request.call_args.kwargs["body"] == a.request.call_args.kwargs["body"]
    assert "model=gemini-3.1-flash-lite" in caplog.text
    assert chain.call_count == 2


def test_independent_provider_after_two_failures(chain, caplog):
    a, b, c = reply(429), reply(), reply(other=True)
    b.request.side_effect = TimeoutError("google-test-key")
    chain.side_effect = [a, b, c]
    with caplog.at_level("INFO"):
        assert not run().error
    assert chain.call_count == 3 and chain.call_args.args[0] == "backup.invalid"
    assert all(x.close.call_count == 1 for x in [a, b, c])
    assert "backup-test-key" not in str(a.request.call_args)
    assert "google-test-key" not in str(c.request.call_args)
    assert "hidden" not in str(c.request.call_args)
    assert c.request.call_args.kwargs["headers"]["Authorization"] == "Bearer backup-test-key"
    assert "test-key" not in caplog.text and "hidden" not in caplog.text
    body = json.loads(c.request.call_args.kwargs["body"])
    assert body["model"] == "other-vlm" and "일반적인 제품 치수" in str(body["messages"])


@pytest.mark.parametrize("status", [302, 400, 401, 403, 413])
def test_does_not_retry_client_errors(chain, status):
    chain.side_effect = [reply(status)]
    assert str(status) in run().error
    assert chain.call_count == 1


def test_no_fallback_on_blocked_answer(chain):
    blocked = reply()
    blocked.getresponse.return_value.read.return_value = b'{"promptFeedback":{"blockReason":"SAFETY"}}'
    chain.side_effect = [blocked]
    assert run().error and chain.call_count == 1


@pytest.mark.parametrize("reason", ["SAFETY", "PROHIBITED_CONTENT", "RECITATION"])
def test_no_fallback_when_generation_was_stopped_by_policy(chain, reason):
    stopped = reply()
    stopped.getresponse.return_value.read.return_value = json.dumps(
        {"candidates": [{"finishReason": reason}]}).encode()
    chain.side_effect = [stopped]
    assert run().error and chain.call_count == 1


@pytest.mark.parametrize("body", [
    b'{"candidates":[{"finishReason":"MAX_TOKENS","content":{"parts":[{"text":"{"}]}}]}',
    b'{"candidates":[]}', b'{"candidates":', b"[]", b'"text"',
    json.dumps({"candidates": [{"finishReason": "STOP", "content": {
        "parts": [{"text": '{"objects":[{"label":"unknown"}]}'}]}}]}).encode(),
])
def test_unusable_answer_moves_to_next_model(chain, caplog, body):
    broken = reply()
    broken.getresponse.return_value.read.return_value = body
    chain.side_effect = [broken, reply()]
    result = run()
    assert not result.error and result.objects == []
    assert chain.call_count == 2 and "status=InvalidResponse" in caplog.text


def test_interrupted_answer_moves_to_next_model(chain):
    broken = reply()
    broken.getresponse.return_value.read.side_effect = IncompleteRead(b"{")
    chain.side_effect = [broken, reply()]
    assert not run().error and chain.call_count == 2


def test_usage_of_an_unusable_answer_is_still_logged(chain, caplog):
    broken = reply(answer="{")
    chain.side_effect = [broken, reply()]
    with caplog.at_level("INFO"):
        run()
    assert caplog.text.count("gemini_usage") == 2


def test_all_unavailable_or_malformed_final_response_fails_closed(chain):
    chain.side_effect = [reply(504), reply(500), reply(other=True, answer='{"objects":[{}]}')]
    result = run()
    assert result.error and not result.objects and chain.call_count == 3


def test_other_provider_requires_explicit_opt_in(monkeypatch, chain):
    monkeypatch.delenv("VISION_FALLBACK_ALLOW_REQUESTS")
    chain.side_effect = [reply(503), reply(503)]
    assert run().error and chain.call_count == 2


def test_internal_token_is_never_a_backup_credential(monkeypatch, chain):
    monkeypatch.setenv("AUTH_TOKEN", "backup-test-key")
    with pytest.raises(ValueError, match="VISION_FALLBACK_API_KEY"):
        GeminiPipeline()
    chain.assert_not_called()


def test_temporary_dns_failure_and_actual_third_provider_object(chain, caplog):
    a, b, c = reply(), reply(), reply()
    for conn in (a, b):
        conn.request.side_effect = socket.gaierror(socket.EAI_AGAIN, "temporary")
    room = {"objects": [{"label": "chair", "box_2d": [10, 20, 600, 770], "confidence": 0.9,
                         "width_cm": 45, "depth_cm": 51, "height_cm": 87}]}
    c.getresponse.return_value.read.return_value = json.dumps({
        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(room)}}],
        "usage": {"prompt_tokens": 801, "completion_tokens": 60, "total_tokens": 861},
    }).encode()
    chain.side_effect = [a, b, c]
    with caplog.at_level("INFO"):
        result = run()
    assert not result.error and result.objects[0].height_mm == 870
    assert "model=other-vlm" in caplog.text and "total=861" in caplog.text


@pytest.mark.parametrize("exc", [ssl.SSLCertVerificationError(), socket.gaierror(socket.EAI_NONAME, "")])
def test_never_fails_over_on_untrusted_endpoint(chain, exc):
    conn = reply()
    conn.request.side_effect = exc
    chain.side_effect = [conn]
    assert run().error and chain.call_count == 1


def test_no_new_attempt_past_deadline(chain):
    chain.side_effect = [reply(503)]
    with patch("gemini.pipeline.monotonic", side_effect=[10, 10, 101]):
        assert run().error
    assert chain.call_count == 1 and chain.call_args.kwargs["timeout"] == 30


@pytest.mark.parametrize(("key", "value"), [
    ("VISION_FALLBACK_HOST", "example.org@another.example"),
    ("VISION_FALLBACK_HOST", "https://example.org/path"),
    ("VISION_FALLBACK_API_KEY", "google-test-key"),
    ("VISION_FALLBACK_API_KEY", ""),
    ("GEMINI_FALLBACK_MODEL", "gemini-4-hydrogen"),
    ("GEMINI_FALLBACK_MODEL", ""),
])
def test_rejects_incomplete_or_ambiguous_configuration(monkeypatch, chain, key, value):
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError):
        GeminiPipeline()
    chain.assert_not_called()
