"""A scripted upstream for gateway tests: answers from a list and records every request."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx
from fastapi import FastAPI

from llmgateway.app import Gateway
from llmgateway.keys import ApiKey

API_VERSION = "2023-06-01"
MODEL = "claude-opus-5-5"
REQUEST: dict[str, Any] = {
    "model": MODEL,
    "max_tokens": 64,
    "messages": [{"role": "user", "content": "Capital of France?"}],
}


def message(
    text: str = "Paris",
    *,
    input_tokens: int = 12,
    output_tokens: int = 5,
    stop_reason: str = "end_turn",
    **overrides: Any,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
    }
    body.update(overrides)
    return body


def ok(body: dict[str, Any] | None = None, **headers: str) -> httpx.Response:
    return httpx.Response(200, json=body or message(), headers=headers)


def failure(status: int, error_type: str = "overloaded_error", **headers: str) -> httpx.Response:
    body = {"type": "error", "error": {"type": error_type, "message": f"HTTP {status}"}}
    return httpx.Response(status, json=body, headers=headers)


def sse(*events: dict[str, Any]) -> httpx.Response:
    """A 200 text/event-stream response made of the given events."""
    text = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    return httpx.Response(200, content=text.encode(), headers={"content-type": "text/event-stream"})


Step = httpx.Response | type[Exception] | Callable[[httpx.Request], httpx.Response]


class ScriptedUpstream:
    """Answers each request with the next step; the last step repeats once the list runs out.

    A step is a response, an httpx exception class (raised as a transport failure), or a
    function of the request.
    """

    def __init__(self, *steps: Step) -> None:
        self.steps = list(steps) or [ok()]
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        step = self.steps[min(len(self.requests), len(self.steps)) - 1]
        if isinstance(step, type) and issubclass(step, Exception):
            raise step("scripted failure", request=request)
        if isinstance(step, httpx.Response):
            # A Response can only be read once; hand out a fresh copy each time.
            return httpx.Response(step.status_code, headers=step.headers, content=step.content)
        return step(request)

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests]


@dataclass
class Harness:
    """An in-process gateway, a client key, and an httpx client that sends that key."""

    app: FastAPI
    client: httpx.AsyncClient
    key: ApiKey
    secret: str

    @property
    def gateway(self) -> Gateway:
        return self.app.state.gateway

    async def post(self, body: dict[str, Any], **headers: str) -> httpx.Response:
        headers.setdefault("anthropic-version", API_VERSION)
        return await self.client.post("/v1/messages", json=body, headers=headers)


MakeGateway = Callable[..., Harness]
