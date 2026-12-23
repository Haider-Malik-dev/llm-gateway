from __future__ import annotations

import json
import math
import random
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from llmgateway import __version__
from llmgateway.cache import ResponseCache, cache_key, response_is_cacheable, skip_reason
from llmgateway.config import Settings
from llmgateway.db import connect
from llmgateway.errors import error_response
from llmgateway.keys import ApiKey, KeyStore, OverBudget
from llmgateway.retry import RetryPolicy, UpstreamResult, send_with_retries
from llmgateway.usage import Usage

# Client headers that change what the API does. Everything else, including the client's
# own credentials, stays at the gateway.
FORWARD_REQUEST_HEADERS = ("anthropic-version", "anthropic-beta")
FORWARD_RESPONSE_HEADERS = ("request-id", "retry-after", "retry-after-ms", "x-should-retry")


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

    async def aclose(self) -> None:
        await self.http.aclose()
        self.db.close()

    async def messages(self, request: Request) -> Response:
        key = self._authenticate(request)
        if isinstance(key, Response):
            return key
        raw = await request.body()
        body = _parse_body(raw)
        if isinstance(body, Response):
            return body
        over = self.keys.check_budget(key)
        if over is not None:
            return self._over_budget(key, over)

        key_for_cache: str | None = None
        cache_state = "bypass"
        if self.cache.enabled and skip_reason(body, request.headers) is None:
            key_for_cache = self._cache_key(key, body, request)
            hit = self.cache.get(key_for_cache)
            if hit is not None:
                return Response(
                    hit.body, media_type="application/json", headers={"x-gateway-cache": "hit"}
                )
            cache_state = "miss"

        result = await send_with_retries(
            self.http,
            lambda: self._upstream_request(request, raw),
            self.policy,
            rng=self.rng,
        )
        if result.response is None:
            return self._transport_failure(result)
        upstream = result.response
        if upstream.status_code == 200:
            message = _json_object(upstream.content)
            usage = Usage.from_message(message)
            self.keys.add_usage(key.id, usage.total_input_tokens, usage.output_tokens)
            if key_for_cache and message is not None and response_is_cacheable(message):
                self.cache.put(key_for_cache, upstream.content, message.get("model"), usage)
        response = self._relay(upstream, result)
        response.headers["x-gateway-cache"] = cache_state
        return response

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
            anthropic_beta=request.headers.get("anthropic-beta"),
        )

    def _upstream_request(self, request: Request, raw: bytes) -> httpx.Request:
        headers = {"content-type": "application/json"}
        for name in FORWARD_REQUEST_HEADERS:
            value = request.headers.get(name)
            if value:
                headers[name] = value
        if self.settings.upstream_api_key:
            headers["x-api-key"] = self.settings.upstream_api_key
        # The original bytes go upstream untouched; parsing was only for the gateway's checks.
        return self.http.build_request("POST", "/v1/messages", content=raw, headers=headers)

    def _gateway_headers(self, result: UpstreamResult) -> dict[str, str]:
        headers = {
            "x-gateway-retries": str(result.retries),
            "x-gateway-upstream-ms": f"{result.upstream_ms:.1f}",
        }
        if result.gave_up and self.policy.max_retries > 0:
            # The gateway already retried; stop the SDK from multiplying attempts on top.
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


def _parse_body(raw: bytes) -> dict[str, Any] | Response:
    try:
        body = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return error_response(400, "request body is not valid JSON")
    if not isinstance(body, dict):
        return error_response(400, "request body must be a JSON object")
    return body


def _json_object(raw: bytes) -> dict[str, Any] | None:
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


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
        load_dotenv()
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

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "upstream": settings.upstream_url}

    @app.post("/v1/messages")
    async def messages(request: Request) -> Response:
        return await gateway.messages(request)

    return app
