import json
import time

import anthropic
import httpx
import httpx2
from fakes import (
    REQUEST,
    MakeGateway,
    ScriptedUpstream,
    failure,
    sse,
    sse_bytes,
    stream_events,
)

from llmgateway.app import _Call
from llmgateway.retry import UpstreamResult

STREAM_REQUEST = {**REQUEST, "stream": True}


def events_in(body: bytes) -> list[dict]:
    return [
        json.loads(line[len(b"data: ") :])
        for line in body.split(b"\n")
        if line.startswith(b"data: ")
    ]


async def test_stream_passes_through_byte_for_byte(make_gateway: MakeGateway):
    events = stream_events(input_tokens=40, output_tokens=4)
    upstream = ScriptedUpstream(sse(events))
    gw = make_gateway(upstream.transport)

    response = await gw.post(STREAM_REQUEST)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-gateway-cache"] == "bypass"
    assert response.content == sse_bytes(events)
    row = gw.gateway.log.recent(1)[0]
    assert row.stream and row.status == 200 and not row.cache_hit
    assert (row.input_tokens, row.output_tokens) == (40, 4)
    assert row.error is None
    assert gw.gateway.keys.usage_today(gw.key.id) == (40, 4)


async def test_streams_are_never_cached(make_gateway: MakeGateway):
    upstream = ScriptedUpstream(sse())
    gw = make_gateway(upstream.transport)

    await gw.post(STREAM_REQUEST)
    await gw.post(STREAM_REQUEST)

    assert len(upstream.requests) == 2


async def test_stream_is_retried_before_the_first_byte(make_gateway: MakeGateway):
    upstream = ScriptedUpstream(failure(529), sse())
    gw = make_gateway(upstream.transport)

    response = await gw.post(STREAM_REQUEST)

    assert response.status_code == 200
    assert response.headers["x-gateway-retries"] == "1"
    assert events_in(response.content)[-1] == {"type": "message_stop"}


async def test_stream_request_rejected_upstream_returns_json_error(make_gateway: MakeGateway):
    upstream = ScriptedUpstream(failure(400, "invalid_request_error"))
    gw = make_gateway(upstream.transport)

    response = await gw.post(STREAM_REQUEST)

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert gw.gateway.log.recent(1)[0].error == "invalid_request_error"


class BreaksMidway(httpx.AsyncByteStream):
    def __init__(self, first: bytes) -> None:
        self.first = first

    async def __aiter__(self):
        yield self.first
        raise httpx.ReadError("connection reset")


async def test_an_error_answer_that_breaks_off_is_a_502_with_a_log_row(make_gateway: MakeGateway):
    upstream = ScriptedUpstream(
        lambda request: httpx.Response(400, stream=BreaksMidway(b'{"type": "error", "er'))
    )
    gw = make_gateway(upstream.transport)

    response = await gw.post(STREAM_REQUEST)

    assert response.status_code == 502
    assert response.json()["error"]["type"] == "api_error"
    assert "connection failed after 0 retries: ReadError" in response.text
    row = gw.gateway.log.recent(1)[0]
    assert (row.status, row.error) == (502, "connection")


async def test_upstream_dropping_mid_stream_ends_with_an_error_event(make_gateway: MakeGateway):
    first_part = sse_bytes(stream_events()[:4])
    upstream = ScriptedUpstream(
        lambda request: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=BreaksMidway(first_part)
        )
    )
    gw = make_gateway(upstream.transport)

    response = await gw.post(STREAM_REQUEST)

    assert response.content.startswith(first_part)
    last = events_in(response.content)[-1]
    assert last["type"] == "error" and last["error"]["type"] == "api_error"
    row = gw.gateway.log.recent(1)[0]
    assert row.error == "upstream_stream_broken"
    assert row.input_tokens == 12  # message_start had arrived
    assert len(upstream.requests) == 1  # never retried once bytes reached the client


async def test_error_event_from_upstream_is_logged(make_gateway: MakeGateway):
    overloaded = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    upstream = ScriptedUpstream(sse([*stream_events()[:3], overloaded]))
    gw = make_gateway(upstream.transport)

    response = await gw.post(STREAM_REQUEST)

    assert events_in(response.content)[-1] == overloaded
    assert gw.gateway.log.recent(1)[0].error == "overloaded_error"


async def test_a_stream_that_fails_halfway_is_an_error_in_the_stats(make_gateway: MakeGateway):
    error = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    upstream = ScriptedUpstream(sse([*stream_events()[:4], error]), sse())
    gw = make_gateway(upstream.transport)
    await gw.post(STREAM_REQUEST)
    await gw.post(STREAM_REQUEST)

    stats = gw.gateway.log.stats()
    assert (stats["ok"], stats["errors"]) == (1, 1)
    assert stats["by_status"] == {"200": 2}  # the status the clients saw
    assert stats["by_client"][0]["errors"] == stats["by_model"][0]["errors"] == 1


async def test_sdk_streaming_through_the_gateway(make_gateway: MakeGateway):
    upstream = ScriptedUpstream(sse(stream_events(input_tokens=25, output_tokens=4)))
    gw = make_gateway(upstream.transport)
    client = anthropic.AsyncAnthropic(
        base_url="http://gw",
        api_key=gw.secret,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.ASGITransport(app=gw.app)),
    )

    async with client.messages.stream(**REQUEST) as stream:
        text = "".join([chunk async for chunk in stream.text_stream])
        final = await stream.get_final_message()

    assert text == "Paris is the capital."
    assert (final.usage.input_tokens, final.usage.output_tokens) == (25, 4)
    assert upstream.bodies()[0]["stream"] is True
    assert gw.gateway.log.recent(1)[0].output_tokens == 4


class OneEventPerChunk(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.closed = False

    async def __aiter__(self):
        for event in stream_events():
            yield sse_bytes([event])

    async def aclose(self) -> None:
        self.closed = True


async def test_client_disconnect_is_logged_and_frees_the_upstream(make_gateway: MakeGateway):
    body = OneEventPerChunk()
    upstream = ScriptedUpstream(
        lambda request: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=body
        )
    )
    gw = make_gateway(upstream.transport)
    gateway = gw.gateway
    request = gateway.http.build_request("POST", "/v1/messages", json=STREAM_REQUEST)
    upstream_response = await gateway.http.send(request, stream=True)
    call = _Call(started=time.perf_counter(), key=gw.key, model=REQUEST["model"], stream=True)
    response = gateway._stream(
        call, upstream_response, UpstreamResult(upstream_response, None, 0, 1.0)
    )

    # Starlette closes the body iterator when the client goes away mid-stream.
    first = await anext(response.body_iterator)
    await response.body_iterator.aclose()

    assert b"message_start" in first
    assert body.closed
    row = gateway.log.recent(1)[0]
    assert row.error == "client_disconnected"
    assert (row.input_tokens, row.output_tokens) == (12, 1)
