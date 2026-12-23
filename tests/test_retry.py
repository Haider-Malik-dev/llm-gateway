import random
from datetime import UTC, datetime
from email.utils import format_datetime

import httpx
import pytest

from llmgateway.retry import (
    RetryPolicy,
    is_retryable_status,
    parse_retry_after,
    send_with_retries,
)


class FakeClock:
    """A monotonic clock that only moves when the code under test sleeps."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def scripted(*steps):
    """A client whose transport answers with each step in turn (a status, or an exception)."""
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        step = steps[min(len(sent), len(steps)) - 1]
        if isinstance(step, type) and issubclass(step, Exception):
            raise step("boom", request=request)
        status, headers = step if isinstance(step, tuple) else (step, {})
        return httpx.Response(status, headers=headers, json={"status": status})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://up")
    return client, sent


async def run(client, policy, clock=None, stream=False):
    clock = clock or FakeClock()
    result = await send_with_retries(
        client,
        lambda: client.build_request("POST", "/v1/messages", json={}),
        policy,
        stream=stream,
        rng=random.Random(7),
        sleep=clock.sleep,
        clock=clock,
    )
    return result, clock


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504, 529])
def test_retryable_statuses(status: int):
    assert is_retryable_status(status)


@pytest.mark.parametrize("status", [200, 400, 401, 403, 404, 409, 413, 422])
def test_other_statuses_are_not_retryable(status: int):
    assert not is_retryable_status(status)


def test_full_jitter_stays_inside_the_exponential_ceiling():
    policy = RetryPolicy(base_delay_s=0.5, max_delay_s=4.0)
    rng = random.Random(1)
    for retry_number, ceiling in [(0, 0.5), (1, 1.0), (2, 2.0), (3, 4.0), (6, 4.0)]:
        delays = [policy.backoff(retry_number, rng) for _ in range(2000)]
        assert all(0 <= d <= ceiling for d in delays)
        # Spread over the whole window, not bunched at the top like plain exponential backoff.
        assert min(delays) < ceiling * 0.05
        assert max(delays) > ceiling * 0.95


def test_parse_retry_after():
    assert parse_retry_after({"retry-after": "3"}) == 3.0
    assert parse_retry_after({"retry-after": "0.25"}) == 0.25
    assert parse_retry_after({"retry-after-ms": "1500", "retry-after": "9"}) == 1.5
    assert parse_retry_after({"retry-after": "soon"}) is None
    assert parse_retry_after({}) is None
    now = datetime(2026, 12, 23, 12, 0, 0, tzinfo=UTC)
    later = format_datetime(datetime(2026, 12, 23, 12, 0, 10, tzinfo=UTC), usegmt=True)
    assert parse_retry_after({"retry-after": later}, now=now.timestamp()) == 10.0


async def test_retries_529_then_succeeds():
    client, sent = scripted(529, 529, 200)
    policy = RetryPolicy(max_retries=4, base_delay_s=0.5, max_delay_s=8)

    result, clock = await run(client, policy)

    assert result.response is not None and result.response.status_code == 200
    assert result.retries == 2 and len(sent) == 3
    assert not result.gave_up
    assert 0 <= clock.sleeps[0] <= 0.5 and 0 <= clock.sleeps[1] <= 1.0


async def test_retry_after_is_honoured():
    client, _ = scripted((429, {"retry-after": "3"}), 200)

    result, clock = await run(client, RetryPolicy(max_retries=2, base_delay_s=0.1))

    assert result.response.status_code == 200
    assert clock.sleeps == [3.0]


@pytest.mark.parametrize("status", [400, 401, 403, 404, 413])
async def test_other_4xx_is_never_retried(status: int):
    client, sent = scripted(status, 200)

    result, clock = await run(client, RetryPolicy(max_retries=4))

    assert result.response.status_code == status
    assert len(sent) == 1 and clock.sleeps == []


async def test_gives_up_after_max_retries_and_returns_the_last_response():
    client, sent = scripted(529)

    result, _ = await run(client, RetryPolicy(max_retries=3, base_delay_s=0.01))

    assert result.response.status_code == 529
    assert result.retries == 3 and len(sent) == 4
    assert result.gave_up


async def test_retries_off_means_one_attempt():
    client, sent = scripted(529, 200)

    result, _ = await run(client, RetryPolicy(max_retries=0))

    assert result.response.status_code == 529
    assert len(sent) == 1 and result.gave_up


async def test_total_retry_time_is_capped():
    client, sent = scripted(503)
    policy = RetryPolicy(max_retries=20, base_delay_s=1, max_delay_s=1, total_timeout_s=5)

    result, clock = await run(client, policy)

    assert result.gave_up and result.response.status_code == 503
    assert sum(clock.sleeps) <= 5
    assert len(sent) == len(clock.sleeps) + 1 < 21


async def test_retry_after_longer_than_the_cap_returns_immediately():
    client, sent = scripted((429, {"retry-after": "60"}), 200)

    result, clock = await run(client, RetryPolicy(max_retries=4, total_timeout_s=30))

    assert result.response.status_code == 429
    assert result.response.headers["retry-after"] == "60"
    assert clock.sleeps == [] and len(sent) == 1


async def test_connection_errors_are_retried():
    client, sent = scripted(httpx.ConnectError, httpx.RemoteProtocolError, 200)

    result, _ = await run(client, RetryPolicy(max_retries=4, base_delay_s=0.01))

    assert result.response.status_code == 200
    assert result.retries == 2 and len(sent) == 3


async def test_connection_error_after_last_retry_is_reported():
    client, _ = scripted(httpx.ConnectError)

    result, _ = await run(client, RetryPolicy(max_retries=2, base_delay_s=0.01))

    assert result.response is None
    assert isinstance(result.error, httpx.ConnectError)
    assert result.retries == 2 and result.gave_up


async def test_read_timeout_is_not_retried():
    client, sent = scripted(httpx.ReadTimeout, 200)

    result, _ = await run(client, RetryPolicy(max_retries=4))

    assert isinstance(result.error, httpx.ReadTimeout)
    assert len(sent) == 1 and not result.gave_up


async def test_upstream_can_veto_retries():
    client, sent = scripted((503, {"x-should-retry": "false"}), 200)

    result, _ = await run(client, RetryPolicy(max_retries=4))

    assert result.response.status_code == 503 and len(sent) == 1


async def test_streamed_attempts_are_closed_before_retrying():
    client, sent = scripted(529, 200)

    result, _ = await run(client, RetryPolicy(max_retries=2, base_delay_s=0.01), stream=True)

    assert result.response.status_code == 200
    assert len(sent) == 2
    await result.response.aread()
    await result.response.aclose()
