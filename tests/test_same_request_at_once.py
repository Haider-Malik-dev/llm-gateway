"""Several clients send the same cacheable request before the first one has its answer."""

import asyncio

import httpx
import pytest
from fakes import REQUEST, MakeGateway, failure, message, ok


class SlowUpstream:
    """Holds every answer until all the clients have sent their request."""

    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        self.calls = 0
        self.release = asyncio.Event()

    async def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        await self.release.wait()
        return httpx.Response(self.response.status_code, content=self.response.content)


async def send_together(gw, upstream: SlowUpstream, requests: list) -> list[httpx.Response]:
    tasks = [asyncio.create_task(send) for send in requests]
    await asyncio.sleep(0.05)
    upstream.release.set()
    return await asyncio.gather(*tasks)


async def test_one_call_answers_them_all(make_gateway: MakeGateway):
    upstream = SlowUpstream(ok())
    gw = make_gateway(httpx.MockTransport(upstream.handler))

    responses = await send_together(gw, upstream, [gw.post(REQUEST) for _ in range(5)])

    assert upstream.calls == 1
    assert {r.json()["content"][0]["text"] for r in responses} == {"Paris"}
    assert sorted(r.headers["x-gateway-cache"] for r in responses) == ["hit"] * 4 + ["miss"]
    assert gw.gateway.keys.usage_today(gw.key.id) == (12, 5)
    assert gw.gateway._in_flight == {}


@pytest.mark.parametrize(
    ("answer", "status"), [(ok(message(stop_reason="refusal")), 200), (failure(400), 400)]
)
async def test_an_answer_that_is_not_stored_is_not_shared(
    make_gateway: MakeGateway, answer: httpx.Response, status: int
):
    upstream = SlowUpstream(answer)
    gw = make_gateway(httpx.MockTransport(upstream.handler))

    responses = await send_together(gw, upstream, [gw.post(REQUEST) for _ in range(3)])

    assert upstream.calls == 3
    assert [(r.status_code, r.headers["x-gateway-cache"]) for r in responses] == [
        (status, "miss")
    ] * 3


async def test_other_requests_and_other_clients_do_not_wait(make_gateway: MakeGateway):
    upstream = SlowUpstream(ok())
    gw = make_gateway(httpx.MockTransport(upstream.handler))
    _, other = gw.gateway.keys.create("other-app")
    bypass = {"x-gateway-cache": "bypass"}
    requests = [
        gw.post(REQUEST),
        gw.post({**REQUEST, "max_tokens": 65}),
        gw.post(REQUEST, **{"x-api-key": other}),
        gw.post(REQUEST, **bypass),
    ]

    await send_together(gw, upstream, requests)

    assert upstream.calls == 4
