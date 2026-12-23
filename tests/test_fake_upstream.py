import time

import httpx
import pytest
from anthropic.types import Message
from fakes import API_VERSION, REQUEST, MakeGateway

from llmgateway.fake_upstream import FakeConfig, create_fake_upstream
from llmgateway.usage import SSEUsageTracker


def fake_client(**config) -> httpx.AsyncClient:
    app = create_fake_upstream(FakeConfig(**{"latency_ms": 0, **config}))
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://fake",
        headers={"anthropic-version": API_VERSION},
    )


async def test_answers_with_a_valid_message():
    async with fake_client() as client:
        response = await client.post("/v1/messages", json=REQUEST)

    assert response.status_code == 200
    message = Message.model_validate(response.json())  # the SDK's own response model
    assert message.model == REQUEST["model"]
    assert message.stop_reason == "end_turn"
    assert message.usage.input_tokens > 0
    assert message.usage.output_tokens == len(message.content[0].text.split())


async def test_answers_are_deterministic_per_prompt():
    other = {**REQUEST, "messages": [{"role": "user", "content": "Something else"}]}
    async with fake_client() as client:
        first = (await client.post("/v1/messages", json=REQUEST)).json()
        again = (await client.post("/v1/messages", json=REQUEST)).json()
        different = (await client.post("/v1/messages", json=other)).json()

    assert first == again
    assert first["content"] != different["content"]


async def test_max_tokens_truncates():
    async with fake_client() as client:
        body = (await client.post("/v1/messages", json={**REQUEST, "max_tokens": 3})).json()

    assert body["stop_reason"] == "max_tokens"
    assert body["usage"]["output_tokens"] == 3


async def test_streams_messages_api_events():
    async with fake_client() as client:
        response = await client.post("/v1/messages", json={**REQUEST, "stream": True})

    assert response.headers["content-type"].startswith("text/event-stream")
    types = [line[7:] for line in response.text.splitlines() if line.startswith("event: ")]
    assert types[:3] == ["message_start", "content_block_start", "ping"]
    assert types[-3:] == ["content_block_stop", "message_delta", "message_stop"]
    tracker = SSEUsageTracker()
    tracker.feed(response.content)
    assert tracker.usage.output_tokens == types.count("content_block_delta")
    assert tracker.stop_reason == "end_turn"


async def test_latency_is_applied():
    async with fake_client(latency_ms=60) as client:
        started = time.perf_counter()
        await client.post("/v1/messages", json=REQUEST)
        elapsed_ms = (time.perf_counter() - started) * 1000

    assert elapsed_ms >= 55  # allow for coarse timers


async def test_injected_529():
    async with fake_client(fail_529_pct=100) as client:
        response = await client.post("/v1/messages", json=REQUEST)

    assert response.status_code == 529
    assert response.json()["error"]["type"] == "overloaded_error"


async def test_injected_429_carries_retry_after():
    async with fake_client(fail_429_pct=100, retry_after_s=2) as client:
        response = await client.post("/v1/messages", json=REQUEST)

    assert response.status_code == 429
    assert response.headers["retry-after"] == "2"
    assert response.json()["error"]["type"] == "rate_limit_error"


async def test_failure_rate_matches_the_setting():
    app = create_fake_upstream(FakeConfig(latency_ms=0, fail_529_pct=20, seed=1))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://fake",
        headers={"anthropic-version": API_VERSION},
    ) as client:
        statuses = [
            (await client.post("/v1/messages", json=REQUEST)).status_code for _ in range(500)
        ]

    assert 70 <= statuses.count(529) <= 130  # 100 expected
    assert app.state.counters["injected_529"] == statuses.count(529)
    assert app.state.counters["ok"] == statuses.count(200)


@pytest.mark.parametrize(
    ("body", "headers", "status"),
    [
        ({"max_tokens": 5, "messages": [{"role": "user", "content": "x"}]}, {}, 400),
        ({**REQUEST, "max_tokens": 0}, {}, 400),
        ({**REQUEST, "messages": []}, {}, 400),
        (REQUEST, {"anthropic-version": ""}, 400),
    ],
)
async def test_rejects_malformed_requests(body, headers, status):
    async with fake_client() as client:
        response = await client.post("/v1/messages", json=body, headers=headers)

    assert response.status_code == status
    assert response.json()["error"]["type"] == "invalid_request_error"


async def test_can_require_an_api_key():
    async with fake_client(api_key="sk-fake") as client:
        assert (await client.post("/v1/messages", json=REQUEST)).status_code == 401
        ok = await client.post("/v1/messages", json=REQUEST, headers={"x-api-key": "sk-fake"})
        assert ok.status_code == 200


def test_config_is_validated():
    with pytest.raises(ValueError):
        FakeConfig(fail_529_pct=80, fail_429_pct=30)
    with pytest.raises(ValueError):
        FakeConfig(latency_ms=-1)


async def test_gateway_retries_turn_injected_529s_into_successes(make_gateway: MakeGateway):
    fake = create_fake_upstream(FakeConfig(latency_ms=0, fail_529_pct=20, seed=3))
    gw = make_gateway(httpx.ASGITransport(app=fake), cache_ttl_s=0, max_retries=4)

    statuses = []
    for i in range(50):
        body = {**REQUEST, "messages": [{"role": "user", "content": f"ticket {i}"}]}
        statuses.append((await gw.post(body)).status_code)

    assert statuses == [200] * 50
    assert fake.state.counters["injected_529"] > 0
    stats = gw.gateway.log.stats()
    assert stats["retries"] == fake.state.counters["injected_529"]


async def test_gateway_sends_its_own_key_upstream(make_gateway: MakeGateway):
    fake = create_fake_upstream(FakeConfig(latency_ms=0, api_key="sk-upstream"))
    gw = make_gateway(httpx.ASGITransport(app=fake), upstream_api_key="sk-upstream")

    response = await gw.post(REQUEST)

    assert response.status_code == 200
    assert fake.state.counters["rejected"] == 0
