from __future__ import annotations

import json
import random
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from llmgateway import __version__
from llmgateway.config import Settings
from llmgateway.errors import error_response
from llmgateway.retry import RetryPolicy, UpstreamResult, send_with_retries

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

    async def aclose(self) -> None:
        await self.http.aclose()

    async def messages(self, request: Request) -> Response:
        raw = await request.body()
        body = _parse_body(raw)
        if isinstance(body, Response):
            return body

        result = await send_with_retries(
            self.http,
            lambda: self._upstream_request(request, raw),
            self.policy,
            rng=self.rng,
        )
        if result.response is None:
            return self._transport_failure(result)
        return self._relay(result.response, result)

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
