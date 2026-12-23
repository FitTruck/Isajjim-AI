"""Callback request shape the backend's CallbackAuthorization accepts."""

import asyncio
from unittest.mock import MagicMock, patch

from api.services import callback


def _session_returning(status: int):
    response = MagicMock(status=status)
    response.__aenter__.return_value = response
    session = MagicMock()
    session.post.return_value = response
    session.__aenter__.return_value = session
    return session


def test_callback_sends_backend_internal_token_header():
    session = _session_returning(200)
    with patch.object(callback, "X_INTERNAL_TOKEN", "shared-secret"), \
         patch.object(callback.aiohttp, "ClientSession", return_value=session):
        assert asyncio.run(callback.send_callback(5, result_data={"results": []}))

    url, kwargs = session.post.call_args.args[0], session.post.call_args.kwargs
    assert url.endswith("/estimates/5/callback")
    assert kwargs["headers"] == {"X-Internal-Token": "shared-secret"}
    assert kwargs["json"] == {"results": []}


def test_callback_never_follows_a_redirect_or_logs_its_body(caplog):
    session = _session_returning(307)
    with patch.object(callback, "X_INTERNAL_TOKEN", "shared-secret"), \
         patch.object(callback, "CALLBACK_RETRY_COUNT", 0), \
         patch.object(callback.aiohttp, "ClientSession", return_value=session):
        assert not asyncio.run(callback.send_callback(5, result_data={"results": []}))
    assert session.post.call_args.kwargs["allow_redirects"] is False
    session.post.return_value.__aenter__.return_value.text.assert_not_called()
    assert "shared-secret" not in caplog.text
