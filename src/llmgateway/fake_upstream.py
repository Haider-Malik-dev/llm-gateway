"""A stand-in for the Messages API with configurable latency and injected failures.

Used by the tests and the benchmark, and handy for trying the gateway without an API key.
Answers are canned text chosen by a hash of the request, so the same request always gets
the same answer, and token counts are rough estimates (about 4 characters per input token,
one output token per word).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from llmgateway.errors import error_response

# Vocabulary for the canned answers.
_VOCABULARY = """
the gateway cache retry budget token stream latency request response model upstream
client key limit error result answer summary ticket invoice order customer report
status update service queue worker batch record field value check
"""
WORDS = _VOCABULARY.split()


@dataclass(frozen=True)
class FakeConfig:
    latency_ms: float = 200.0
    # Uniform extra latency in [0, jitter_ms] on top of latency_ms.
    jitter_ms: float = 0.0
    # Share of requests (0-100) answered with 529 overloaded_error / 429 rate_limit_error.
    # Injected failures return at once, without the latency.
    fail_529_pct: float = 0.0
    fail_429_pct: float = 0.0
    retry_after_s: float = 1.0
    # Pause between streamed text deltas.
    chunk_delay_ms: float = 0.0
    seed: int | None = None
    # When set, requests must send this as x-api-key.
    api_key: str | None = None

    def __post_init__(self) -> None:
        if not (0 <= self.fail_529_pct <= 100 and 0 <= self.fail_429_pct <= 100):
            raise ValueError("failure percentages must be between 0 and 100")
        if self.fail_529_pct + self.fail_429_pct > 100:
            raise ValueError("fail_529_pct + fail_429_pct must not exceed 100")
        if min(self.latency_ms, self.jitter_ms, self.retry_after_s, self.chunk_delay_ms) < 0:
            raise ValueError("latencies and retry_after_s must be >= 0")


def _validate(body: Any, needs_max_tokens: bool = True) -> str | None:
    if not isinstance(body, dict):
        return "request body must be a JSON object"
    if not isinstance(body.get("model"), str):
        return "model: field required"
    max_tokens = body.get("max_tokens") if needs_max_tokens else 1
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
        return "max_tokens: must be an integer >= 1"
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return "messages: at least one message is required"
    return None


def fake_reply(body: dict[str, Any]) -> tuple[list[str], int]:
    """Words of the answer and the input token estimate; both depend only on the prompt."""
    prompt = json.dumps([body.get("system"), body["messages"]], sort_keys=True)
    digest = hashlib.sha256(prompt.encode("utf-8")).digest()
    count = 8 + digest[0] % 33
    words = [WORDS[digest[(i % 31) + 1] % len(WORDS)] for i in range(count)]
    words[0] = words[0].capitalize()
    words[-1] += "."
    return words, len(prompt) // 4 + 1


def create_fake_upstream(config: FakeConfig | None = None) -> FastAPI:
    config = config or FakeConfig()
    rng = random.Random(config.seed)
    counters = {"requests": 0, "ok": 0, "injected_529": 0, "injected_429": 0, "rejected": 0}
    app = FastAPI(title="llm-gateway fake upstream")
    app.state.config = config
    app.state.counters = counters

    async def wait() -> None:
        delay = config.latency_ms + rng.uniform(0, config.jitter_ms)
        if delay:
            await asyncio.sleep(delay / 1000)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/fake/stats")
    async def stats() -> dict[str, int]:
        return counters

    @app.post("/v1/messages")
    async def messages(request: Request) -> Response:
        counters["requests"] += 1
        if config.api_key is not None and request.headers.get("x-api-key") != config.api_key:
            counters["rejected"] += 1
            return error_response(401, "invalid x-api-key")
        if not request.headers.get("anthropic-version"):
            counters["rejected"] += 1
            return error_response(400, "anthropic-version: header is required")

        roll = rng.random() * 100
        if roll < config.fail_529_pct:
            counters["injected_529"] += 1
            return error_response(529, "Overloaded", error_type="overloaded_error")
        if roll < config.fail_529_pct + config.fail_429_pct:
            counters["injected_429"] += 1
            return error_response(
                429,
                "Rate limited (injected by the fake upstream)",
                headers={"retry-after": f"{config.retry_after_s:g}"},
            )

        try:
            body = json.loads(await request.body())
        except (UnicodeDecodeError, json.JSONDecodeError):
            body = None
        problem = _validate(body)
        if problem is not None:
            counters["rejected"] += 1
            return error_response(400, problem)

        words, input_tokens = fake_reply(body)
        stop_reason = "end_turn"
        if len(words) > body["max_tokens"]:
            words, stop_reason = words[: body["max_tokens"]], "max_tokens"
        message_id = "msg_fake_" + hashlib.sha256(" ".join(words).encode()).hexdigest()[:20]
        counters["ok"] += 1

        if body.get("stream") is True:
            events = _events(body["model"], message_id, words, stop_reason, input_tokens)
            return StreamingResponse(events, media_type="text/event-stream")
        await wait()
        return JSONResponse(
            {
                "id": message_id,
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "content": [{"type": "text", "text": " ".join(words)}],
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {"input_tokens": input_tokens, "output_tokens": len(words)},
            }
        )

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request) -> Response:
        if config.api_key is not None and request.headers.get("x-api-key") != config.api_key:
            return error_response(401, "invalid x-api-key")
        try:
            body = json.loads(await request.body())
        except (UnicodeDecodeError, json.JSONDecodeError):
            body = None
        if problem := _validate(body, needs_max_tokens=False):
            return error_response(400, problem)
        return JSONResponse({"input_tokens": fake_reply(body)[1]})

    async def _events(
        model: str, message_id: str, words: list[str], stop_reason: str, input_tokens: int
    ) -> AsyncIterator[bytes]:
        await wait()  # time to first token
        start = {
            "id": message_id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": 1},
        }
        yield _sse({"type": "message_start", "message": start})
        block = {"type": "text", "text": ""}
        yield _sse({"type": "content_block_start", "index": 0, "content_block": block})
        yield _sse({"type": "ping"})
        for i, word in enumerate(words):
            if config.chunk_delay_ms:
                await asyncio.sleep(config.chunk_delay_ms / 1000)
            delta = {"type": "text_delta", "text": word if i == 0 else " " + word}
            yield _sse({"type": "content_block_delta", "index": 0, "delta": delta})
        yield _sse({"type": "content_block_stop", "index": 0})
        yield _sse(
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": len(words)},
            }
        )
        yield _sse({"type": "message_stop"})

    return app


def _sse(event: dict[str, Any]) -> bytes:
    return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()
