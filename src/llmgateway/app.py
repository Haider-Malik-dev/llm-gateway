from __future__ import annotations

import asyncio
import json
import logging
import math
import random
import secrets
import sqlite3
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import anyio
import httpx
from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from llmgateway import __version__
from llmgateway.cache import ResponseCache, cache_key, response_is_cacheable, skip_reason
from llmgateway.config import Settings, load_env_file
from llmgateway.db import connect
from llmgateway.errors import error_body, error_response
from llmgateway.keys import ApiKey, KeyStore, OverBudget
from llmgateway.requestlog import LogEntry, RequestLog
from llmgateway.retry import RetryPolicy, UpstreamResult, send_with_retries
from llmgateway.usage import SSEUsageTracker, Usage, estimate_cost

log = logging.getLogger("uvicorn.error")

# After a write failed, others wait this long before the database is tried again. A locked
# file makes each attempt take the whole busy timeout, and nothing else runs meanwhile.
WRITE_PAUSE_S = 10.0
# Writes kept in memory while the database does not take them. The oldest go first.
MAX_UNSAVED = 10_000

FORWARD_RESPONSE_HEADERS = ("request-id", "retry-after", "retry-after-ms", "x-should-retry")


@dataclass
class _Call:
    """What is known about one request so far, for its log row."""

    started: float
    key: ApiKey | None = None
    model: str | None = None
    stream: bool = False


class Gateway:
    """Everything one POST /v1/messages needs: settings, the upstream client, the stores."""

    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self.settings = settings
        self.policy = RetryPolicy(
            max_retries=settings.max_retries,
            base_delay_s=settings.retry_base_delay_s,
            max_delay_s=settings.retry_max_delay_s,
            total_timeout_s=settings.retry_total_timeout_s,
        )
        self.rng = rng or random.Random()
        self.http = httpx.AsyncClient(
            base_url=settings.upstream_url,
            timeout=httpx.Timeout(settings.upstream_timeout_s, connect=10.0),
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=100),
            transport=transport,
        )
        self.db = connect(settings.db_path)
        self.keys = KeyStore(self.db)
        self.cache = ResponseCache(self.db, settings.cache_ttl_s)
        self.log = RequestLog(self.db, keep_days=settings.log_days)
        # Cacheable requests that are upstream now, by cache key.
        self._in_flight: dict[str, asyncio.Event] = {}
        self._unsaved: deque[Callable[[], object]] = deque(maxlen=MAX_UNSAVED)
        self._write_again_at = 0.0

    async def aclose(self) -> None:
        await self.http.aclose()
        self._write_again_at = 0.0
        self._flush()
        self.db.close()

    def _save(self, write: Callable[[], object]) -> None:
        """Write to the database now, or later if it is locked or the disk is full.

        By this point the answer is there and paid for. An error here would keep it from the
        client, whose SDK would then pay for it again.
        """
        self._unsaved.append(write)
        if time.monotonic() >= self._write_again_at:
            self._flush()

    def _flush(self) -> None:
        while self._unsaved:
            try:
                self._unsaved[0]()
            except sqlite3.OperationalError as exc:
                self.db.rollback()  # or this connection keeps reading the data of this moment
                self._write_again_at = time.monotonic() + WRITE_PAUSE_S
                log.warning("database: %s; %d writes are waiting", exc, len(self._unsaved))
                return
            except Exception:  # such as a token count too large for SQLite
                self.db.rollback()
                log.exception("database: dropped a write that can never succeed")
            self._unsaved.popleft()

    async def messages(self, request: Request) -> Response:
        call = _Call(started=time.perf_counter())
        key = self._authenticate(request)
        if isinstance(key, Response):
            return self._finish(call, key, error="authentication_error")
        call.key = key
        raw = await request.body()
        body = _parse_body(raw)
        if isinstance(body, Response):
            return self._finish(call, body, error="invalid_request_error")
        call.model = _storable(body["model"]) if isinstance(body.get("model"), str) else None
        call.stream = body.get("stream") is True
        over = self.keys.check_budget(key)
        if over is not None:
            return self._finish(call, self._over_budget(key, over), error="budget_exceeded")

        if not self.cache.enabled or skip_reason(body, request.headers) is not None:
            return await self._ask_upstream(call, request, raw)
        key_for_cache = self._cache_key(key, body, request)
        if (hit := self._from_cache(call, key_for_cache)) is not None:
            return hit
        if (same := self._in_flight.get(key_for_cache)) is not None:
            # The same question is upstream already. Its answer will do for both, unless it is
            # one that may not be stored; then this request asks for itself.
            await same.wait()
            if (hit := self._from_cache(call, key_for_cache)) is not None:
                return hit
            return await self._ask_upstream(call, request, raw, key_for_cache)
        self._in_flight[key_for_cache] = done = asyncio.Event()
        try:
            return await self._ask_upstream(call, request, raw, key_for_cache)
        finally:
            del self._in_flight[key_for_cache]
            done.set()

    def _from_cache(self, call: _Call, key: str) -> Response | None:
        hit = self.cache.get(key)
        if hit is None:
            return None
        response = Response(
            hit.body, media_type="application/json", headers={"x-gateway-cache": "hit"}
        )
        usage = Usage(input_tokens=hit.input_tokens, output_tokens=hit.output_tokens)
        return self._finish(call, response, usage=usage, model=hit.model, cache_hit=True)

    async def _ask_upstream(
        self, call: _Call, request: Request, raw: bytes, key_for_cache: str | None = None
    ) -> Response:
        result = await send_with_retries(
            self.http,
            lambda: self._upstream_request(request, raw),
            self.policy,
            stream=call.stream,
            rng=self.rng,
        )
        if call.stream and (opened := result.response) is not None:
            if opened.status_code == 200:
                return self._stream(call, opened, result)
            try:
                await opened.aread()  # an error answer is one small JSON body, no stream
            except httpx.HTTPError as exc:  # the connection broke inside it
                result = replace(result, response=None, error=exc)
            finally:
                await opened.aclose()
        if result.response is None:
            error = "timeout" if isinstance(result.error, httpx.TimeoutException) else "connection"
            return self._finish(call, self._transport_failure(result), result=result, error=error)
        upstream = result.response

        usage = model = error = None
        if upstream.status_code == 200:
            message = _json_object(upstream.content)
            usage = Usage.from_message(message)
            model = message.get("model") if message else None
            if key_for_cache and message is not None and response_is_cacheable(message):
                self._save(partial(self.cache.put, key_for_cache, upstream.content, model, usage))
        else:
            error = _error_type(upstream.content)
        response = self._relay(upstream, result)
        response.headers["x-gateway-cache"] = "miss" if key_for_cache else "bypass"
        return self._finish(call, response, result=result, usage=usage, model=model, error=error)

    async def count_tokens(self, request: Request) -> Response:
        """Relay POST /v1/messages/count_tokens. It is free, so no budget, cache or log row."""
        key = self._authenticate(request)
        if isinstance(key, Response):
            return key
        raw = await request.body()
        path = "/v1/messages/count_tokens"
        result = await send_with_retries(
            self.http,
            lambda: self._upstream_request(request, raw, path),
            self.policy,
            rng=self.rng,
        )
        if result.response is None:
            return self._transport_failure(result)
        return self._relay(result.response, result)

    def _stream(
        self, call: _Call, upstream: httpx.Response, result: UpstreamResult
    ) -> StreamingResponse:
        """Pass the event stream through as it arrives, reading usage on the way past."""
        tracker = SSEUsageTracker()
        headers = _passthrough_headers(upstream.headers)
        headers.update(self._gateway_headers(result))
        headers["x-gateway-cache"] = "bypass"

        async def relay() -> AsyncIterator[bytes]:
            error: str | None = None
            try:
                async for chunk in upstream.aiter_bytes():
                    tracker.feed(chunk)
                    yield chunk
            except httpx.HTTPError as exc:
                # Too late for a status code; an error event makes SDK clients raise
                # instead of treating a cut-off stream as a complete answer.
                error = "upstream_stream_broken"
                body = error_body("api_error", f"upstream stream broke: {type(exc).__name__}")
                yield f"event: error\ndata: {json.dumps(body)}\n\n".encode()
            except BaseException:
                error = "client_disconnected"
                raise
            finally:
                self._record(
                    call,
                    upstream.status_code,
                    result=result,
                    usage=tracker.usage,
                    model=tracker.model,
                    error=error or tracker.error_type,
                )
                # Shielded: after a client disconnect the surrounding scope is cancelled,
                # and the upstream connection still has to be released.
                with anyio.CancelScope(shield=True):
                    await upstream.aclose()

        return StreamingResponse(
            relay(),
            headers=headers,
            media_type=upstream.headers.get("content-type", "text/event-stream"),
        )

    def _finish(
        self,
        call: _Call,
        response: Response,
        *,
        result: UpstreamResult | None = None,
        usage: Usage | None = None,
        model: str | None = None,
        cache_hit: bool = False,
        error: str | None = None,
    ) -> Response:
        self._record(
            call,
            response.status_code,
            result=result,
            usage=usage,
            model=model,
            cache_hit=cache_hit,
            error=error,
        )
        return response

    def _record(
        self,
        call: _Call,
        status: int,
        *,
        result: UpstreamResult | None,
        usage: Usage | None,
        model: str | None,
        cache_hit: bool = False,
        error: str | None = None,
    ) -> None:
        """Write the log row and, for tokens the upstream actually spent, charge the key."""
        usage = usage or Usage()
        model = model or call.model
        if cache_hit:
            cost: float | None = 0.0
        elif usage.total_input_tokens or usage.output_tokens:
            cost = estimate_cost(self.settings.prices, model, usage)
            if call.key is not None:
                tokens = (usage.total_input_tokens, usage.output_tokens)
                self._save(partial(self.keys.add_usage, call.key.id, *tokens))
        else:
            cost = None if status == 200 else 0.0
        entry = LogEntry(
            ts=time.time(),
            key_id=call.key.id if call.key else None,
            client=call.key.name if call.key else None,
            model=model,
            stream=call.stream,
            status=status,
            latency_ms=round((time.perf_counter() - call.started) * 1000, 3),
            upstream_ms=result.upstream_ms if result else None,
            retries=result.retries if result else 0,
            cache_hit=cache_hit,
            input_tokens=usage.total_input_tokens,
            output_tokens=usage.output_tokens,
            cost_usd=cost,
            error=error,
        )
        self._save(partial(self.log.record, entry))

    def _authenticate(self, request: Request) -> ApiKey | Response:
        # The SDK sends api_key as x-api-key; a bearer token works for other clients.
        secret = request.headers.get("x-api-key")
        if not secret:
            scheme, _, token = request.headers.get("authorization", "").partition(" ")
            secret = token.strip() if scheme.lower() == "bearer" else None
        if not secret:
            return error_response(
                401, "missing API key: send the key issued by the gateway in x-api-key"
            )
        key = self.keys.authenticate(secret)
        if key is None:
            return error_response(401, "invalid or revoked API key")
        return key

    def _over_budget(self, key: ApiKey, over: OverBudget) -> Response:
        seconds_left = max(1, math.ceil(over.resets_at.timestamp() - time.time()))
        return error_response(
            429,
            over.message(key),
            # Retrying before the reset can't succeed, so tell SDK clients not to try.
            headers={"retry-after": str(seconds_left), "x-should-retry": "false"},
            budget={
                "key_id": key.id,
                "kind": over.kind,
                "limit": over.limit,
                "used": over.used,
                "resets_at": over.resets_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
        )

    def _cache_key(self, key: ApiKey, body: dict[str, Any], request: Request) -> str:
        return cache_key(
            body,
            scope="shared" if self.settings.cache_shared else key.id,
            upstream_url=self.settings.upstream_url,
            anthropic_version=request.headers.get("anthropic-version"),
            anthropic_beta=_betas(request),
            query=request.url.query,
        )

    def _upstream_request(
        self, request: Request, raw: bytes, url: str = "/v1/messages"
    ) -> httpx.Request:
        headers = {"content-type": "application/json"}
        # The client headers that change what the API does. Everything else, including the
        # client's own credentials, stays at the gateway.
        if version := request.headers.get("anthropic-version"):
            headers["anthropic-version"] = version
        if betas := _betas(request):
            headers["anthropic-beta"] = betas
        if self.settings.upstream_api_key:
            headers["x-api-key"] = self.settings.upstream_api_key
        if query := request.url.query:  # some clients call /v1/messages?beta=true
            url += f"?{query}"
        # The original bytes go upstream untouched; parsing was only for the gateway's checks.
        return self.http.build_request("POST", url, content=raw, headers=headers)

    def _gateway_headers(self, result: UpstreamResult) -> dict[str, str]:
        headers = {
            "x-gateway-retries": str(result.retries),
            "x-gateway-upstream-ms": f"{result.upstream_ms:.1f}",
        }
        # The gateway already retried, or didn't because the upstream may still be generating
        # the answer. Either way, stop the SDK from sending the request again on top.
        final = result.gave_up or isinstance(result.error, httpx.ReadTimeout)
        if final and self.policy.max_retries > 0:
            headers["x-should-retry"] = "false"
        return headers

    def _relay(self, upstream: httpx.Response, result: UpstreamResult) -> Response:
        headers = _passthrough_headers(upstream.headers)
        headers.update(self._gateway_headers(result))
        return Response(
            content=upstream.content,
            status_code=upstream.status_code,
            headers=headers,
            media_type=upstream.headers.get("content-type"),
        )

    def _transport_failure(self, result: UpstreamResult) -> Response:
        error = result.error
        timed_out = isinstance(error, httpx.TimeoutException)
        message = (
            f"upstream {'timed out' if timed_out else 'connection failed'} "
            f"after {result.retries} retries: {type(error).__name__}"
        )
        return error_response(
            504 if timed_out else 502, message, headers=self._gateway_headers(result)
        )

    def stats_allowed(self, request: Request) -> bool:
        token = self.settings.admin_token
        if not token:
            return True
        scheme, _, given = request.headers.get("authorization", "").partition(" ")
        given = given.strip() if scheme.lower() == "bearer" else request.headers.get("x-api-key")
        return bool(given) and secrets.compare_digest(given.encode(), token.encode())


def _betas(request: Request) -> str:
    """Every beta the client asked for. The API takes one list or one header per beta."""
    return ",".join(filter(None, request.headers.getlist("anthropic-beta")))


def _parse_body(raw: bytes) -> dict[str, Any] | Response:
    try:
        body = json.loads(raw)
    except (ValueError, RecursionError):  # also a number or nesting beyond Python's limits
        return error_response(400, "request body is not valid JSON")
    if not isinstance(body, dict):
        return error_response(400, "request body must be a JSON object")
    return body


def _storable(text: str) -> str:
    """Text SQLite accepts. JSON may carry half of an emoji (\\ud83d), which has no UTF-8 form."""
    return text.encode("utf-8", "replace").decode("utf-8")


def _json_object(raw: bytes) -> dict[str, Any] | None:
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _error_type(raw: bytes) -> str:
    error = (_json_object(raw) or {}).get("error")
    return error.get("type", "unknown") if isinstance(error, dict) else "unknown"


def _passthrough_headers(upstream: httpx.Headers) -> dict[str, str]:
    return {
        name: value
        for name, value in upstream.items()
        if name in FORWARD_RESPONSE_HEADERS or name.startswith("anthropic-ratelimit-")
    }


def create_app(
    settings: Settings | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    rng: random.Random | None = None,
) -> FastAPI:
    """Build the gateway app. `transport` replaces the network, for tests and benchmarks."""
    if settings is None:
        load_env_file()
        settings = Settings.from_env()
    gateway = Gateway(settings, transport=transport, rng=rng)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        await gateway.aclose()

    app = FastAPI(title="llm-gateway", version=__version__, lifespan=lifespan)
    app.state.gateway = gateway

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        # Unknown paths and methods get the Messages API error shape too.
        return error_response(exc.status_code, str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        return error_response(400, problems)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "upstream": settings.upstream_url}

    @app.post("/v1/messages")
    async def messages(request: Request) -> Response:
        return await gateway.messages(request)

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request) -> Response:
        return await gateway.count_tokens(request)

    @app.get("/stats", response_model=None)
    async def stats(
        request: Request, hours: float = Query(default=24.0, gt=0, le=24 * 365)
    ) -> dict[str, Any] | JSONResponse:
        if not gateway.stats_allowed(request):
            return error_response(401, "GET /stats needs the admin token as a bearer token")
        return gateway.log.stats(hours)

    return app
