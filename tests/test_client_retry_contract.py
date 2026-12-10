# SPDX-License-Identifier: Apache-2.0
"""Contract: omlx clients never retry a failed request on their own.

Every client-side call makes exactly one attempt and surfaces the failure
once. The caller owns any fallback policy (the scheduler falls back to
local prefill on HelperError; MCPClient records the error on the client).
A hidden retry loop here would duplicate side-effecting requests and
stall the request path behind a doomed peer, so this contract test fails
if one is ever introduced — including sleep-based backoff.
"""

from __future__ import annotations

import asyncio
import socket
import sys
import time
import types
from unittest.mock import MagicMock, patch

import pytest

# prefill_helper.client imports mlx at module scope; this suite runs on
# hosts without mlx, so stand in a stub module that satisfies the import
# (the code only references mx.array inside string annotations here).
_mlx = types.ModuleType("mlx")
_mlx_core = types.ModuleType("mlx.core")
setattr(_mlx_core, "array", object)
setattr(_mlx, "core", _mlx_core)
sys.modules.setdefault("mlx", _mlx)
sys.modules.setdefault("mlx.core", _mlx_core)

from omlx.mcp.client import MCPClient  # noqa: E402
from omlx.mcp.types import MCPServerConfig, MCPTransport  # noqa: E402
from omlx.prefill_helper import client as helper_client  # noqa: E402


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    """A retry loop needs a wait; forbid them. time.sleep always; a
    backoff-sized asyncio.sleep is forbidden while the zero-delay tick
    stays legal."""

    def refuse(*_args, **_kwargs):
        raise AssertionError("client retry path slept: backoff is forbidden")

    def refuse_async(_delay, *args, **kwargs):
        if _delay > 0:
            raise AssertionError(
                f"client retry path slept: asyncio.sleep({_delay})"
            )
        return _async_tick(_delay, *args, **kwargs)

    async def _async_tick(delay, *_a, **_k):
        return await _real_asyncio_sleep(delay)

    _real_asyncio_sleep = asyncio.sleep
    monkeypatch.setattr(time, "sleep", refuse)
    monkeypatch.setattr(asyncio, "sleep", refuse_async)


class TestPrefillHelperSingleAttempt:
    def test_connect_refused_single_attempt(self, monkeypatch):
        calls = []

        def refuse(_addr, **_kwargs):
            calls.append(_addr)
            raise ConnectionRefusedError("refused")

        monkeypatch.setattr(socket, "create_connection", refuse)
        with pytest.raises(ConnectionRefusedError):
            helper_client.HelperClient("127.0.0.1", 1, b"token")
        assert calls == [("127.0.0.1", 1)], "helper connect retried"

    def test_bad_greeting_closes_socket_and_raises_once(self, monkeypatch):
        sock = MagicMock()
        monkeypatch.setattr(socket, "create_connection", lambda *a, **k: sock)
        monkeypatch.setattr(helper_client.wire, "tune", lambda *_a, **_k: None)
        monkeypatch.setattr(
            helper_client.wire, "authenticate", lambda *_a, **_k: None
        )
        monkeypatch.setattr(
            helper_client.wire,
            "recv",
            lambda *_a, **_k: ({"op": "nope", "protocol": 0}, b""),
        )
        with pytest.raises(helper_client.wire.ProtocolError):
            helper_client.HelperClient("127.0.0.1", 1, b"token")
        sock.close.assert_called_once()


class TestMCPClientSingleAttempt:
    @pytest.mark.asyncio
    async def test_connect_failure_is_one_attempt(self):
        config = MCPServerConfig(
            name="contract",
            transport=MCPTransport.STDIO,
            command="definitely-missing-binary",
        )
        client = MCPClient(config)
        attempts = []

        async def one_attempt():
            attempts.append(1)
            raise OSError("transport gone")

        with patch.object(client, "_connect_stdio", side_effect=one_attempt):
            ok = await client.connect()

        assert ok is False
        assert len(attempts) == 1, "MCP connect retried internally"
        assert client._error == "transport gone"
        assert not client.is_connected

    @pytest.mark.asyncio
    async def test_reconnect_is_explicit_not_automatic(self):
        config = MCPServerConfig(
            name="contract",
            transport=MCPTransport.STDIO,
            command="definitely-missing-binary",
        )
        client = MCPClient(config)
        attempts = []

        async def one_attempt():
            attempts.append(1)
            raise OSError("transport gone")

        with patch.object(client, "_connect_stdio", side_effect=one_attempt):
            await client.connect()
            # One scheduler tick so any hidden background retry task would run.
            await asyncio.sleep(0)
        assert len(attempts) == 1, "MCP client retries in the background"

        with patch.object(client, "_connect_stdio", side_effect=one_attempt):
            await client.connect()
        assert len(attempts) == 2, "explicit reconnect should attempt once"
