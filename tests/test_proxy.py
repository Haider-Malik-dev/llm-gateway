import json

import anthropic
import httpx
import httpx2
import pytest
from fakes import API_VERSION, REQUEST, MakeGateway, ScriptedUpstream, failure, message, ok


async def test_forwards_the_request_and_relays_the_response(make_gateway: MakeGateway):
    upstream = ScriptedUpstream(
        ok(message("Paris"), **{"request-id": "req_1", "anthropic-ratelimit-tokens-remaining": "9"})
    )
    gw = make_gateway(upstream.transport, upstream_api_key="sk-upstream")
    raw = json.dumps(REQUEST, indent=2).encode()

    response = await gw.client.post(
        "/v1/messages",
        content=raw,
        headers={
            "anthropic-version": API_VERSION,
            "anthropic-beta": "some-beta-2026-01-01",
            "user-agent": "billing-bot/1.0",
        },
    )

    assert response.status_code == 200
    assert response.json() == message("Paris")
    assert response.headers["request-id"] == "req_1"
    assert response.headers["anthropic-ratelimit-tokens-remaining"] == "9"
    assert response.headers["x-gateway-retries"] == "0"
    sent = upstream.requests[0]
    assert sent.url == "http://upstream.test/v1/messages"
    assert sent.content == raw  # byte for byte, not re-serialised
    assert sent.headers["x-api-key"] == "sk-upstream"  # never the client's gateway key
    assert sent.headers["anthropic-version"] == API_VERSION
    assert sent.headers["anthropic-beta"] == "some-beta-2026-01-01"
    assert "billing-bot" not in sent.headers.get("user-agent", "")


async def test_every_anthropic_beta_header_counts(make_gateway: MakeGateway):
    upstream = ScriptedUpstream()
    gw = make_gateway(upstream.transport)

    async def post(*betas: str) -> httpx.Response:
        headers = [("anthropic-version", API_VERSION), *(("anthropic-beta", b) for b in betas)]
        return await gw.client.post("/v1/messages", json=REQUEST, headers=headers)

    await post("first-2026-01-01", "second-2026-01-01")
    other = await post("first-2026-01-01", "third-2026-01-01")
    as_list = await post("second-2026-01-01, first-2026-01-01")

    assert [r.headers["anthropic-beta"] for r in upstream.requests] == [
        "first-2026-01-01,second-2026-01-01",
        "first-2026-01-01,third-2026-01-01",
    ]
    assert other.headers["x-gateway-cache"] == "miss"
    assert as_list.headers["x-gateway-cache"] == "hit"


async def test_the_query_string_is_forwarded(make_gateway: MakeGateway):
    upstream = ScriptedUpstream()
    gw = make_gateway(upstream.transport, upstream_url="http://upstream.test/proxy")

    async def post(path: str) -> str:
        headers = {"anthropic-version": API_VERSION}
        response = await gw.client.post(path, json=REQUEST, headers=headers)
        return response.headers["x-gateway-cache"]

    assert await post("/v1/messages?beta=true&tag=a%26b") == "miss"
    assert upstream.requests[0].url == (
        "http://upstream.test/proxy/v1/messages?beta=true&tag=a%26b"
    )
    # It may change the answer, so it is part of the cache key.
    assert await post("/v1/messages") == "miss"
    assert upstream.requests[1].url == "http://upstream.test/proxy/v1/messages"
    assert await post("/v1/messages?beta=true&tag=a%26b") == "hit"


async def test_retries_overloaded_then_succeeds(make_gateway: MakeGateway):
    upstream = ScriptedUpstream(failure(529), failure(500, "api_error"), ok())
    gw = make_gateway(upstream.transport)

    response = await gw.post(REQUEST)

    assert response.status_code == 200
    assert response.headers["x-gateway-retries"] == "2"
    assert len(upstream.requests) == 3


async def test_rate_limit_retry_after_is_honoured(make_gateway: MakeGateway):
    upstream = ScriptedUpstream(failure(429, "rate_limit_error", **{"retry-after": "0.05"}), ok())
    gw = make_gateway(upstream.transport)

    response = await gw.post(REQUEST)

    assert response.status_code == 200
    assert float(response.headers["x-gateway-upstream-ms"]) >= 50


async def test_client_errors_pass_through_without_retry(make_gateway: MakeGateway):
    upstream = ScriptedUpstream(failure(400, "invalid_request_error"), ok())
    gw = make_gateway(upstream.transport)

    response = await gw.post(REQUEST)

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert "x-should-retry" not in response.headers
    assert len(upstream.requests) == 1


async def test_exhausted_retries_tell_the_client_not_to_retry(make_gateway: MakeGateway):
    upstream = ScriptedUpstream(failure(529))
    gw = make_gateway(upstream.transport, max_retries=2)

    response = await gw.post(REQUEST)

    assert response.status_code == 529
    assert response.json()["error"]["type"] == "overloaded_error"
    assert response.headers["x-should-retry"] == "false"
    assert response.headers["x-gateway-retries"] == "2"
    assert len(upstream.requests) == 3


async def test_with_retries_off_the_client_decides(make_gateway: MakeGateway):
    upstream = ScriptedUpstream(failure(529))
    gw = make_gateway(upstream.transport, max_retries=0)

    response = await gw.post(REQUEST)

    assert response.status_code == 529
    assert "x-should-retry" not in response.headers
    assert len(upstream.requests) == 1


async def test_connection_failure_becomes_502(make_gateway: MakeGateway):
    upstream = ScriptedUpstream(httpx.ConnectError)
    gw = make_gateway(upstream.transport, max_retries=1)

    response = await gw.post(REQUEST)

    assert response.status_code == 502
    error = response.json()["error"]
    assert error["type"] == "api_error"
    assert "connection failed after 1 retries: ConnectError" in error["message"]
    assert len(upstream.requests) == 2


async def test_read_timeout_becomes_504_without_retry(make_gateway: MakeGateway):
    upstream = ScriptedUpstream(httpx.ReadTimeout)
    gw = make_gateway(upstream.transport)

    response = await gw.post(REQUEST)

    assert response.status_code == 504
    assert response.json()["error"]["type"] == "timeout_error"
    assert len(upstream.requests) == 1


@pytest.mark.parametrize(
    "raw",
    [
        b"{not json",
        b"[1, 2]",
        b"\xff\xfe",
        b'{"model": "m", "max_tokens": ' + b"9" * 5_000 + b"}",
        b'{"model": "m", "messages": ' + b"[" * 200_000 + b"]" * 200_000 + b"}",
    ],
    ids=["not json", "not an object", "not text", "endless number", "endless nesting"],
)
async def test_bad_bodies_are_rejected_locally(make_gateway: MakeGateway, raw: bytes):
    upstream = ScriptedUpstream(ok())
    gw = make_gateway(upstream.transport)

    response = await gw.client.post("/v1/messages", content=raw)

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert upstream.requests == []


@pytest.mark.parametrize(
    "extra",
    [
        {"messages": [{"role": "user", "content": "Thanks \ud83d"}]},  # cut inside an emoji
        {"model": "claude-\ud83d"},
        {"tools": 5},
    ],
    ids=["half an emoji", "half an emoji in the model", "tools is not a list"],
)
async def test_odd_requests_are_left_to_the_api(make_gateway: MakeGateway, extra: dict):
    upstream = ScriptedUpstream(failure(400, "invalid_request_error"))
    gw = make_gateway(upstream.transport)
    raw = json.dumps({**REQUEST, **extra}).encode()

    response = await gw.client.post("/v1/messages", content=raw)

    assert response.status_code == 400
    assert response.json()["error"]["message"] == "HTTP 400"  # the upstream's own answer
    assert upstream.requests[0].content == raw
    assert gw.gateway.log.recent(1)[0].error == "invalid_request_error"


async def test_unknown_paths_use_the_api_error_shape(make_gateway: MakeGateway):
    gw = make_gateway(ScriptedUpstream().transport)

    response = await gw.client.post("/v1/complete", json={})

    assert response.status_code == 404
    assert response.json()["error"]["type"] == "not_found_error"


def sdk_client(gw, **kwargs) -> anthropic.AsyncAnthropic:
    """The official SDK, pointed at the in-process gateway through `base_url`."""
    return anthropic.AsyncAnthropic(
        base_url="http://gw",
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.ASGITransport(app=gw.app)),
        **kwargs,
    )


async def test_official_sdk_works_through_the_gateway(make_gateway: MakeGateway):
    upstream = ScriptedUpstream(ok(message("Paris", input_tokens=20, output_tokens=3)))
    gw = make_gateway(upstream.transport)
    client = sdk_client(gw, api_key=gw.secret)

    reply = await client.messages.create(
        model="claude-opus-5-5",
        max_tokens=64,
        messages=[{"role": "user", "content": "Capital of France?"}],
    )

    assert reply.content[0].text == "Paris"
    assert reply.usage.input_tokens == 20
    assert upstream.bodies()[0]["model"] == "claude-opus-5-5"


async def test_sdk_does_not_stack_its_retries_on_the_gateways(make_gateway: MakeGateway):
    upstream = ScriptedUpstream(failure(529))
    gw = make_gateway(upstream.transport, max_retries=2)
    client = sdk_client(gw, api_key=gw.secret, max_retries=2)

    with pytest.raises(anthropic.APIStatusError) as caught:
        await client.messages.create(
            model="claude-opus-5-5",
            max_tokens=64,
            messages=[{"role": "user", "content": "hi"}],
        )

    assert caught.value.status_code == 529
    # 1 + 2 gateway retries; without x-should-retry: false the SDK would make it 9.
    assert len(upstream.requests) == 3


async def test_sdk_does_not_resend_a_request_that_timed_out(make_gateway: MakeGateway):
    upstream = ScriptedUpstream(httpx.ReadTimeout)
    gw = make_gateway(upstream.transport)
    client = sdk_client(gw, api_key=gw.secret, max_retries=2)

    with pytest.raises(anthropic.APIStatusError) as caught:
        await client.messages.create(**REQUEST)

    assert caught.value.status_code == 504
    # The upstream may have generated, and billed, the answer that never arrived.
    assert len(upstream.requests) == 1


async def test_with_retries_off_the_client_decides_about_timeouts(make_gateway: MakeGateway):
    gw = make_gateway(ScriptedUpstream(httpx.ReadTimeout).transport, max_retries=0)

    response = await gw.post(REQUEST)

    assert response.status_code == 504
    assert "x-should-retry" not in response.headers
