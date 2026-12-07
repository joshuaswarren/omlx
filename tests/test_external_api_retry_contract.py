# SPDX-License-Identifier: Apache-2.0
"""Contract test: ExternalAPIClient sends exactly one attempt per call.

Pinned behavior (R73): the client has NO retry and NO backoff. Every call
issues exactly one HTTP request; a 429, a 5xx, a connect error, a timeout
or a Retry-After header is raised to the caller immediately as a mapped
ExternalEndpointError. Any retry policy belongs to the caller
(accuracy_benchmark's preflight fails fast on the same rule).
"""

import httpx
import pytest

from omlx.admin.external_api import (
    ExternalAPIClient,
    ExternalEndpointConfig,
    ExternalEndpointError,
)


def _config():
    return ExternalEndpointConfig(
        base_url="https://api.example.com/v1",
        api_key="sk-secret-test-key",
        model="test-model",
    )


def _client(handler):
    return ExternalAPIClient(_config(), transport=httpx.MockTransport(handler))


def _counting(response_or_exc):
    """A MockTransport handler that records every request it sees."""
    calls = []

    def handler(request):
        calls.append(request)
        if isinstance(response_or_exc, Exception):
            raise response_or_exc
        return response_or_exc

    handler.calls = calls
    return handler


def _ok_body():
    return {
        "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }


class TestOneAttemptPerCall:
    async def test_rate_limit_429_raises_once_no_retry(self):
        handler = _counting(httpx.Response(429, json={"error": {"message": "slow down"}}))
        client = _client(handler)
        with pytest.raises(ExternalEndpointError) as excinfo:
            await client.chat_completion(
                messages=[{"role": "user", "content": "hi"}], max_tokens=8,
                temperature=None)
        assert excinfo.value.status == "http_error"
        assert len(handler.calls) == 1

    async def test_server_error_500_raises_once_no_retry(self):
        handler = _counting(httpx.Response(500, json={"error": {"message": "boom"}}))
        client = _client(handler)
        with pytest.raises(ExternalEndpointError) as excinfo:
            await client.chat_completion(
                messages=[{"role": "user", "content": "hi"}], max_tokens=8,
                temperature=None)
        assert excinfo.value.status == "http_error"
        assert len(handler.calls) == 1

    async def test_retry_after_header_is_not_honored(self):
        handler = _counting(httpx.Response(
            429, headers={"Retry-After": "1"},
            json={"error": {"message": "slow down"}}))
        client = _client(handler)
        with pytest.raises(ExternalEndpointError):
            await client.chat_completion(
                messages=[{"role": "user", "content": "hi"}], max_tokens=8,
                temperature=None)
        assert len(handler.calls) == 1  # no sleep-and-resend

    async def test_connect_error_raises_once_no_retry(self):
        handler = _counting(httpx.ConnectError("refused"))
        client = _client(handler)
        with pytest.raises(ExternalEndpointError) as excinfo:
            await client.chat_completion(
                messages=[{"role": "user", "content": "hi"}], max_tokens=8,
                temperature=None)
        assert excinfo.value.status == "connection_error"
        assert len(handler.calls) == 1

    async def test_timeout_raises_once_no_retry(self):
        handler = _counting(httpx.ReadTimeout("no reply"))
        client = _client(handler)
        with pytest.raises(ExternalEndpointError) as excinfo:
            await client.chat_completion(
                messages=[{"role": "user", "content": "hi"}], max_tokens=8,
                temperature=None)
        assert excinfo.value.status == "timeout"
        assert len(handler.calls) == 1

    async def test_stream_failure_raises_once_no_retry(self):
        handler = _counting(httpx.Response(503, json={"error": {"message": "down"}}))
        client = _client(handler)
        with pytest.raises(ExternalEndpointError) as excinfo:
            await client.stream_chat_completion(
                messages=[{"role": "user", "content": "hi"}], max_tokens=8,
                temperature=None)
        assert excinfo.value.status == "http_error"
        assert len(handler.calls) == 1


class TestCallsStayIndependent:
    async def test_a_failed_call_does_not_suppress_the_next_one(self):
        """After a failure the very next call still sends its request:
        no cooldown, no circuit state, no backoff between calls."""
        calls = []
        responses = [
            httpx.Response(500, json={"error": {"message": "boom"}}),
            httpx.Response(200, json=_ok_body()),
        ]

        def handler(request):
            calls.append(request)
            return responses[len(calls) - 1]

        client = _client(handler)
        with pytest.raises(ExternalEndpointError):
            await client.chat_completion(
                messages=[{"role": "user", "content": "hi"}], max_tokens=8,
                temperature=None)
        result = await client.chat_completion(
            messages=[{"role": "user", "content": "hi"}], max_tokens=8,
            temperature=None)
        assert len(calls) == 2
        assert result.text == "OK"

    async def test_every_call_is_exactly_one_request(self):
        calls = []

        def handler(request):
            calls.append(request)
            return httpx.Response(200, json=_ok_body())

        client = _client(handler)
        for _ in range(3):
            await client.chat_completion(
                messages=[{"role": "user", "content": "hi"}], max_tokens=8,
                temperature=None)
        assert len(calls) == 3
