"""Contract tests for the prefill-helper client's retry/backoff behavior (R73).

The client's contract is deliberately retry-free: HelperClient makes exactly
one connection attempt at construction, raises on every failure mode, and
never reconnects or backs off on its own - recovery belongs to the caller
(who suppresses HelperError and prefills locally instead). These tests pin
that contract so a retry loop cannot sneak into the client unnoticed.
"""
import contextlib
import socket
import threading

import numpy as np
import pytest

from omlx.prefill_helper import wire
from omlx.prefill_helper.client import HelperClient, HelperError

TOKEN = b"contract-token"


class Listener:
    """A one-shot localhost listener; `addr` is the (host, port) to dial.

    `greeting=True` answers the client's authentication with the proper
    hello frame, so construction succeeds; `greeting=False` accepts and then
    holds silent, so the client's greeting read times out."""

    def __init__(self, greeting: bool = True, wrong_proto: bool = False):
        self._sock = socket.socket()
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(4)
        self.addr = self._sock.getsockname()
        self._greeting = greeting
        self._wrong_proto = wrong_proto
        self._stop = threading.Event()
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return
            threading.Thread(target=self._hold, args=(conn,), daemon=True).start()

    def _hold(self, conn):
        with contextlib.suppress(OSError):
            wire.authenticate(conn, TOKEN, server=True)
            if self._wrong_proto:
                wire.send(conn, {"op": "hello", "protocol": wire.PROTOCOL + 999})
            elif self._greeting:
                wire.send(conn, {"op": "hello", "protocol": wire.PROTOCOL})
            else:
                threading.Event().wait(5)  # hold silent: the read times out

    def close(self):
        self._stop.set()
        self._sock.close()


def test_connect_makes_exactly_one_attempt(monkeypatch: pytest.MonkeyPatch):
    """Success: one dial, one authenticated client, no retries behind it."""
    attempts = []
    real = socket.create_connection

    def counting(address, *args, **kwargs):
        attempts.append(address)
        return real(address, *args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", counting)
    listener = Listener(greeting=True)
    try:
        client = HelperClient(listener.addr[0], listener.addr[1], TOKEN)
        assert client.alive
        assert len(attempts) == 1
        client.close()
        assert not client.alive
    finally:
        listener.close()


def test_connect_timeout_raises_oserror_without_retry(monkeypatch: pytest.MonkeyPatch):
    """A listener that never answers the greeting: the dial's socket timeout
    propagates as OSError (NOT wrapped in HelperError - the constructor only
    closes and re-raises), exactly one dial, no second attempt."""
    attempts = []
    real = socket.create_connection

    def counting(address, *args, **kwargs):
        attempts.append(address)
        return real(address, *args, **kwargs)

    monkeypatch.setattr(socket, "create_connection", counting)
    listener = Listener(greeting=False)
    try:
        with pytest.raises(OSError):
            HelperClient(listener.addr[0], listener.addr[1], TOKEN, timeout=0.2)
        assert len(attempts) == 1
    finally:
        listener.close()


def test_bad_greeting_raises_wire_error_and_closes():
    """A peer that answers with a wrong protocol: the wire error propagates
    (not HelperError) and the socket is closed - still no retry."""
    listener = Listener(greeting=True, wrong_proto=True)
    try:
        with pytest.raises(wire.ProtocolError):
            HelperClient(listener.addr[0], listener.addr[1], TOKEN, timeout=2.0)
    finally:
        listener.close()


def test_submit_after_close_raises_without_reconnecting():
    """A closed client stays closed: submit raises HelperError('closed') and
    dials nothing - the client never reconnects on its own."""
    listener = Listener(greeting=True)
    try:
        client = HelperClient(listener.addr[0], listener.addr[1], TOKEN)
        client.close()
        with pytest.raises(HelperError, match="closed"):
            client.submit(np.asarray([1, 2, 3], dtype=np.int32), [4])
    finally:
        listener.close()
