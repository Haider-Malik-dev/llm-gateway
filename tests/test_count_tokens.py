import anthropic
import httpx
import httpx2
from fakes import API_VERSION, MODEL, MakeGateway, ScriptedUpstream, failure, ok

from llmgateway.fake_upstream import FakeConfig, create_fake_upstream

COUNT = "/v1/messages/count_tokens"
REQUEST = {"model": MODEL, "messages": [{"role": "user", "content": "Capital of France?"}]}


async def test_count_is_relayed_and_costs_nothing(make_gateway: MakeGateway):
    upstream = ScriptedUpstream(failure(529), ok({"input_tokens": 11}))
    gw = make_gateway(upstream.transport, upstream_api_key="sk-upstream", daily_output=0)
    headers = {"anthropic-version": API_VERSION, "anthropic-beta": "a-2026-01-01"}

    response = await gw.client.post(f"{COUNT}?beta=true", json=REQUEST, headers=headers)

    assert (response.status_code, response.json()) == (200, {"input_tokens": 11})
    assert response.headers["x-gateway-retries"] == "1"
    sent = upstream.requests[-1]
    assert sent.url == f"http://upstream.test{COUNT}?beta=true"
    assert sent.headers["x-api-key"] == "sk-upstream"
    assert sent.headers["anthropic-beta"] == "a-2026-01-01"
    assert gw.gateway.keys.usage_today(gw.key.id) == (0, 0)
    assert gw.gateway.log.recent() == []


async def test_count_needs_a_key_and_reports_a_dead_upstream(make_gateway: MakeGateway):
    upstream = ScriptedUpstream(httpx.ConnectError)
    gw = make_gateway(upstream.transport)

    assert (
        await gw.client.post(COUNT, json=REQUEST, headers={"x-api-key": "x"})
    ).status_code == 401
    assert upstream.requests == []
    assert (await gw.client.post(COUNT, json=REQUEST)).status_code == 502


async def test_the_sdk_can_count_through_the_gateway(make_gateway: MakeGateway):
    fake = httpx.ASGITransport(app=create_fake_upstream(FakeConfig(latency_ms=0)))
    gw = make_gateway(fake)
    transport = httpx2.ASGITransport(app=gw.app)
    async with anthropic.AsyncAnthropic(
        base_url="http://gw",
        api_key=gw.secret,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=transport),
    ) as client:
        count = await client.messages.count_tokens(**REQUEST)
        message = await client.messages.create(**REQUEST, max_tokens=50)
    assert count.input_tokens == message.usage.input_tokens > 0
