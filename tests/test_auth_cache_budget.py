import anthropic
import httpx2
import pytest
from fakes import REQUEST, MakeGateway, ScriptedUpstream, failure, message, ok


def prompt(text: str) -> dict:
    return {**REQUEST, "messages": [{"role": "user", "content": text}]}


# --- authentication ---------------------------------------------------------------------


async def test_missing_key_is_401(make_gateway: MakeGateway):
    upstream = ScriptedUpstream()
    gw = make_gateway(upstream.transport)

    response = await gw.post(REQUEST, **{"x-api-key": ""})

    assert response.status_code == 401
    assert response.json()["error"]["type"] == "authentication_error"
    assert "x-api-key" in response.json()["error"]["message"]
    assert upstream.requests == []


async def test_unknown_and_revoked_keys_are_401(make_gateway: MakeGateway):
    upstream = ScriptedUpstream()
    gw = make_gateway(upstream.transport)

    assert (await gw.post(REQUEST, **{"x-api-key": "gw-made-up"})).status_code == 401
    gw.gateway.keys.revoke(gw.key.id)
    assert (await gw.post(REQUEST)).status_code == 401
    assert upstream.requests == []


async def test_bearer_token_is_accepted(make_gateway: MakeGateway):
    gw = make_gateway(ScriptedUpstream().transport)

    response = await gw.post(REQUEST, **{"x-api-key": "", "authorization": f"Bearer {gw.secret}"})

    assert response.status_code == 200


# --- cache ------------------------------------------------------------------------------


async def test_identical_request_is_served_from_the_cache(make_gateway: MakeGateway):
    upstream = ScriptedUpstream(ok(message("first")), ok(message("second")))
    gw = make_gateway(upstream.transport)

    miss = await gw.post(REQUEST)
    hit = await gw.post(REQUEST)

    assert miss.headers["x-gateway-cache"] == "miss"
    assert hit.headers["x-gateway-cache"] == "hit"
    assert hit.content == miss.content
    assert hit.json()["content"][0]["text"] == "first"
    assert len(upstream.requests) == 1


async def test_equivalent_spelling_hits(make_gateway: MakeGateway):
    upstream = ScriptedUpstream()
    gw = make_gateway(upstream.transport)
    blocks = {
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Capital of France?"}]}],
        "max_tokens": 64,
        "model": REQUEST["model"],
    }

    await gw.post(REQUEST)
    response = await gw.post(blocks)

    assert response.headers["x-gateway-cache"] == "hit"


async def test_keys_do_not_share_entries_unless_configured(make_gateway: MakeGateway):
    for shared, expected in [(False, "miss"), (True, "hit")]:
        upstream = ScriptedUpstream()
        gw = make_gateway(upstream.transport, cache_shared=shared)
        _, other_secret = gw.gateway.keys.create("other-app")

        await gw.post(REQUEST)
        response = await gw.post(REQUEST, **{"x-api-key": other_secret})

        assert response.headers["x-gateway-cache"] == expected


@pytest.mark.parametrize(
    ("body", "headers"),
    [
        ({**REQUEST, "temperature": 0.8}, {}),
        (REQUEST, {"x-gateway-cache": "bypass"}),
        (REQUEST, {"cache-control": "no-cache"}),
    ],
)
async def test_unsafe_requests_bypass_the_cache(make_gateway: MakeGateway, body, headers):
    upstream = ScriptedUpstream()
    gw = make_gateway(upstream.transport)

    first = await gw.post(body, **headers)
    second = await gw.post(body, **headers)

    assert first.headers["x-gateway-cache"] == second.headers["x-gateway-cache"] == "bypass"
    assert len(upstream.requests) == 2


async def test_a_document_behind_a_url_is_read_again(make_gateway: MakeGateway):
    upstream = ScriptedUpstream(ok(message("Monday's figures")), ok(message("Tuesday's figures")))
    gw = make_gateway(upstream.transport)
    report = {"type": "document", "source": {"type": "url", "url": "https://dash.example/r.pdf"}}
    body = {**REQUEST, "messages": [{"role": "user", "content": [report]}]}

    await gw.post(body)
    response = await gw.post(body)

    assert response.headers["x-gateway-cache"] == "bypass"
    assert response.json()["content"][0]["text"] == "Tuesday's figures"


async def test_temperature_zero_is_cached(make_gateway: MakeGateway):
    upstream = ScriptedUpstream()
    gw = make_gateway(upstream.transport)

    await gw.post({**REQUEST, "temperature": 0})
    response = await gw.post({**REQUEST, "temperature": 0})

    assert response.headers["x-gateway-cache"] == "hit"


async def test_refusals_and_errors_are_not_cached(make_gateway: MakeGateway):
    upstream = ScriptedUpstream(
        ok(message("", stop_reason="refusal")), failure(400, "invalid_request_error"), ok()
    )
    gw = make_gateway(upstream.transport)

    for _ in range(3):
        await gw.post(REQUEST)
    response = await gw.post(REQUEST)

    assert response.headers["x-gateway-cache"] == "hit"
    assert len(upstream.requests) == 3


async def test_ttl_zero_turns_the_cache_off(make_gateway: MakeGateway):
    upstream = ScriptedUpstream()
    gw = make_gateway(upstream.transport, cache_ttl_s=0)

    await gw.post(REQUEST)
    response = await gw.post(REQUEST)

    assert response.headers["x-gateway-cache"] == "bypass"
    assert len(upstream.requests) == 2


async def test_api_version_is_part_of_the_key(make_gateway: MakeGateway):
    upstream = ScriptedUpstream()
    gw = make_gateway(upstream.transport)

    await gw.post(REQUEST, **{"anthropic-version": "2023-06-01"})
    response = await gw.post(REQUEST, **{"anthropic-version": "2026-10-21"})

    assert response.headers["x-gateway-cache"] == "miss"


# --- budgets ----------------------------------------------------------------------------


async def test_output_budget_returns_429_once_used_up(make_gateway: MakeGateway):
    upstream = ScriptedUpstream(ok(message(output_tokens=8)))
    gw = make_gateway(upstream.transport, daily_output=10)

    assert (await gw.post(prompt("one"))).status_code == 200  # 8 used
    assert (await gw.post(prompt("two"))).status_code == 200  # 16 used: crossed, allowed
    blocked = await gw.post(prompt("three"))

    assert blocked.status_code == 429
    assert blocked.headers["x-should-retry"] == "false"
    assert int(blocked.headers["retry-after"]) > 0
    error = blocked.json()["error"]
    assert error["type"] == "rate_limit_error"
    assert "has used 16 of its 10 daily output tokens" in error["message"]
    assert error["budget"]["kind"] == "output"
    assert error["budget"]["used"] == 16 and error["budget"]["limit"] == 10
    assert error["budget"]["key_id"] == gw.key.id
    assert len(upstream.requests) == 2


async def test_a_raised_budget_applies_to_the_next_request(make_gateway: MakeGateway):
    gw = make_gateway(ScriptedUpstream(ok(message(output_tokens=10))).transport, daily_output=10)
    assert (await gw.post(prompt("one"))).status_code == 200
    assert (await gw.post(prompt("two"))).status_code == 429

    gw.gateway.keys.set_budgets(gw.key.id, daily_input_tokens=None, daily_output_tokens=20)

    assert (await gw.post(prompt("two"))).status_code == 200  # same key, same day
    assert (await gw.post(prompt("three"))).status_code == 429


async def test_input_budget_counts_cached_prompt_tokens(make_gateway: MakeGateway):
    body = message(
        usage={
            "input_tokens": 10,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 90,
            "output_tokens": 1,
        }
    )
    gw = make_gateway(ScriptedUpstream(ok(body)).transport, daily_input=100)

    assert (await gw.post(prompt("one"))).status_code == 200
    blocked = await gw.post(prompt("two"))

    assert blocked.status_code == 429
    assert blocked.json()["error"]["budget"]["kind"] == "input"


async def test_logged_cost_uses_the_prompt_cache_prices(make_gateway: MakeGateway):
    body = message(
        usage={
            "input_tokens": 1_000,
            "cache_creation_input_tokens": 2_000,
            "cache_creation": {
                "ephemeral_5m_input_tokens": 0,
                "ephemeral_1h_input_tokens": 2_000,
            },
            "cache_read_input_tokens": 100_000,
            "output_tokens": 500,
        }
    )
    gw = make_gateway(ScriptedUpstream(ok(body)).transport)

    assert (await gw.post(REQUEST)).status_code == 200

    # Opus 5.5 per 1M: $4 input, $8 one-hour write, $0.20 cache read, $20 output.
    expected = (1_000 * 4 + 2_000 * 8 + 100_000 * 0.20 + 500 * 20) / 1_000_000
    assert gw.gateway.log.recent(1)[0].cost_usd == pytest.approx(expected)


async def test_cache_hits_do_not_spend_budget(make_gateway: MakeGateway):
    gw = make_gateway(ScriptedUpstream(ok(message(output_tokens=8))).transport, daily_output=10)

    await gw.post(REQUEST)
    for _ in range(3):
        assert (await gw.post(REQUEST)).headers["x-gateway-cache"] == "hit"

    assert gw.gateway.keys.usage_today(gw.key.id) == (12, 8)


async def test_failed_requests_do_not_spend_budget(make_gateway: MakeGateway):
    gw = make_gateway(ScriptedUpstream(failure(400, "invalid_request_error")).transport)

    await gw.post(REQUEST)

    assert gw.gateway.keys.usage_today(gw.key.id) == (0, 0)


async def test_sdk_raises_rate_limit_error_without_retrying(make_gateway: MakeGateway):
    upstream = ScriptedUpstream(ok(message(output_tokens=50)))
    gw = make_gateway(upstream.transport, daily_output=10)
    client = anthropic.AsyncAnthropic(
        base_url="http://gw",
        api_key=gw.secret,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.ASGITransport(app=gw.app)),
    )
    await client.messages.create(**prompt("spend it"))

    with pytest.raises(anthropic.RateLimitError) as caught:
        await client.messages.create(**prompt("one more"))

    assert "daily output tokens" in caught.value.message
    assert len(upstream.requests) == 1
