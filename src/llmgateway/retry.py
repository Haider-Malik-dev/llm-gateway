"""Calling the upstream with exponential backoff, full jitter and retry-after."""

from __future__ import annotations

import asyncio
import email.utils
import random
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass

import httpx

# Failures where the request never reached the model, or the connection broke before a
# response: safe to send again. ReadTimeout is deliberately absent: the upstream accepted
# the request and may still be generating, so a retry could pay for the same output twice.
RETRYABLE_ERRORS: tuple[type[Exception], ...] = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadError,
    httpx.WriteError,
    httpx.RemoteProtocolError,
)


def is_retryable_status(status: int) -> bool:
    """429 (rate limited), 529 (overloaded) and other 5xx. Never any other 4xx."""
    return status == 429 or 500 <= status <= 599


def parse_retry_after(headers: Mapping[str, str], now: float | None = None) -> float | None:
    """Seconds to wait from `retry-after-ms`, or `retry-after` as seconds or an HTTP date."""
    raw_ms = headers.get("retry-after-ms")
    if raw_ms:
        try:
            return max(0.0, float(raw_ms) / 1000)
        except ValueError:
            pass
    raw = headers.get("retry-after")
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    return max(0.0, when.timestamp() - (time.time() if now is None else now))


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 4
    base_delay_s: float = 0.5
    max_delay_s: float = 8.0
    total_timeout_s: float = 30.0

    def backoff(self, retry_number: int, rng: random.Random) -> float:
        """Full jitter: uniform in [0, min(max_delay, base * 2^n)] for the n-th retry (0-based).

        Spreading retries over the whole window, instead of all clients waiting the same
        exponential delay, stops a burst of failures from coming back as a synchronised burst.
        """
        ceiling = min(self.max_delay_s, self.base_delay_s * 2**retry_number)
        return rng.uniform(0, ceiling)


@dataclass
class UpstreamResult:
    """The last attempt's response, or the transport error if no attempt got a response."""

    response: httpx.Response | None
    error: Exception | None
    retries: int
    # Wall time from the first attempt to the final response headers (or body, when not
    # streaming), including the waits between attempts.
    upstream_ms: float
    # True when the gateway stopped retrying with retries left (deadline or retry-after too
    # long), or ran out of retries; False when the final answer was not retryable.
    gave_up: bool = False


async def send_with_retries(
    client: httpx.AsyncClient,
    build_request: Callable[[], httpx.Request],
    policy: RetryPolicy,
    *,
    stream: bool = False,
    rng: random.Random | None = None,
    sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> UpstreamResult:
    """Send a request, retrying on 429, 5xx and connection errors.

    With `stream=True` only the headers are awaited; the caller reads or streams the body of
    the returned response and must close it. Retries happen only before that point, so a
    streamed response is never retried once the client has received any of it.
    """
    rng = rng or random.Random()
    started = clock()
    deadline = started + policy.total_timeout_s
    retries = 0
    while True:
        response: httpx.Response | None = None
        error: Exception | None = None
        try:
            response = await client.send(build_request(), stream=stream)
        except RETRYABLE_ERRORS as exc:
            error = exc
        except httpx.TransportError as exc:
            # Read timeouts and the like: reported, never retried.
            return UpstreamResult(None, exc, retries, _ms(clock() - started))
        else:
            if not is_retryable_status(response.status_code):
                return UpstreamResult(response, None, retries, _ms(clock() - started))
            if response.headers.get("x-should-retry") == "false":
                return UpstreamResult(response, None, retries, _ms(clock() - started), True)

        if retries >= policy.max_retries:
            return UpstreamResult(response, error, retries, _ms(clock() - started), True)
        retry_after = parse_retry_after(response.headers) if response is not None else None
        delay = retry_after if retry_after is not None else policy.backoff(retries, rng)
        if clock() + delay > deadline:
            # Waiting would blow the cap; hand the last answer (and its retry-after) back now.
            return UpstreamResult(response, error, retries, _ms(clock() - started), True)
        if response is not None:
            await response.aclose()
        await sleep(delay)
        retries += 1


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 3)
