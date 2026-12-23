"""Real sockets: the official SDK -> gateway -> fake upstream, each on its own localhost port."""

import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import anthropic
import httpx
import uvicorn
from fastapi import FastAPI

from llmgateway.app import create_app
from llmgateway.config import Settings
from llmgateway.fake_upstream import FakeConfig, create_fake_upstream


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextmanager
def serving(app: FastAPI) -> Iterator[str]:
    port = free_port()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="on")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError("server did not start")
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def test_sdk_through_gateway_over_http(tmp_path: Path):
    fake = create_fake_upstream(
        FakeConfig(latency_ms=20, chunk_delay_ms=5, fail_529_pct=30, seed=2)
    )
    with serving(fake) as upstream_url:
        settings = Settings(
            upstream_url=upstream_url,
            db_path=tmp_path / "gw.sqlite3",
            retry_base_delay_s=0.01,
            retry_max_delay_s=0.05,
        )
        gateway_app = create_app(settings)
        _, secret = gateway_app.state.gateway.keys.create("e2e")
        with serving(gateway_app) as gateway_url:
            client = anthropic.Anthropic(base_url=gateway_url, api_key=secret, max_retries=0)
            request = {
                "model": "claude-opus-5-5",
                "max_tokens": 200,
                "messages": [{"role": "user", "content": "Summarise ticket 4521."}],
            }

            first = client.messages.with_raw_response.create(**request)
            second = client.messages.with_raw_response.create(**request)
            with client.messages.stream(**request) as stream:
                streamed_text = "".join(stream.text_stream)
                final = stream.get_final_message()
            stats = httpx.get(f"{gateway_url}/stats").json()

    assert first.headers["x-gateway-cache"] == "miss"
    assert second.headers["x-gateway-cache"] == "hit"
    assert first.parse().content[0].text == second.parse().content[0].text
    assert streamed_text == first.parse().content[0].text  # same prompt, same canned answer
    assert final.usage.output_tokens == len(streamed_text.split())
    assert stats["requests"] == 3 and stats["cache_hits"] == 1 and stats["ok"] == 3
    stream_row = next(c for c in stats["by_client"] if c["client"] == "e2e")
    assert stream_row["output_tokens"] == 3 * final.usage.output_tokens
