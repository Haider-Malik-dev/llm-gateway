from pathlib import Path

import pytest

from llmgateway.cache import (
    PURGE_EVERY,
    ResponseCache,
    cache_key,
    normalise,
    response_is_cacheable,
    skip_reason,
)
from llmgateway.db import connect
from llmgateway.usage import Usage

BODY = {
    "model": "claude-opus-5-5",
    "max_tokens": 100,
    "messages": [{"role": "user", "content": "hi"}],
}


def key_for(body, **overrides):
    params = {
        "scope": "key_a",
        "upstream_url": "https://api.anthropic.com",
        "anthropic_version": "2023-06-01",
        "anthropic_beta": None,
    }
    params.update(overrides)
    return cache_key(body, **params)


CHART = {"type": "image", "source": {"type": "url", "url": "https://dash.example/today.png"}}


def test_plain_request_is_cacheable():
    assert skip_reason(BODY, {}) is None
    assert skip_reason({**BODY, "temperature": 0}, {}) is None
    assert skip_reason({**BODY, "stream": False}, {}) is None
    client_tool = {"name": "lookup", "input_schema": {"type": "object"}}
    assert skip_reason({**BODY, "tools": [client_tool]}, {}) is None
    inline = {"type": "image", "source": {"type": "base64", "data": "aGk="}}
    assert skip_reason({**BODY, "messages": [{"role": "user", "content": [inline]}]}, {}) is None


@pytest.mark.parametrize(
    ("extra", "headers", "reason"),
    [
        ({"stream": True}, {}, "stream"),
        ({}, {"x-gateway-cache": "bypass"}, "client_opt_out"),
        ({}, {"cache-control": "no-cache"}, "client_opt_out"),
        ({}, {"cache-control": "private, no-store"}, "client_opt_out"),
        ({"temperature": 0.7}, {}, "temperature"),
        ({"top_p": 0.9}, {}, "sampling"),
        ({"top_k": 5}, {}, "sampling"),
        ({"tools": [{"type": "web_search_20260318", "name": "web_search"}]}, {}, "server_tool"),
        (
            {"tools": [{"type": "code_execution_20260521", "name": "code_execution"}]},
            {},
            "server_tool",
        ),
        ({"mcp_servers": [{"type": "url", "url": "https://x", "name": "x"}]}, {}, "external_state"),
        ({"container": "container_123"}, {}, "external_state"),
        ({"messages": [{"role": "user", "content": [CHART]}]}, {}, "url_source"),
        (
            {
                "messages": [
                    {"role": "user", "content": [{"type": "tool_result", "content": [CHART]}]}
                ]
            },
            {},
            "url_source",
        ),
        (
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "document", "source": {"type": "content", "content": [CHART]}}
                        ],
                    }
                ]
            },
            {},
            "url_source",
        ),
    ],
)
def test_unsafe_requests_are_not_cached(extra, headers, reason):
    assert skip_reason({**BODY, **extra}, headers) == reason


def test_equivalent_spellings_share_a_key():
    reordered = {"messages": BODY["messages"], "max_tokens": 100, "model": "claude-opus-5-5"}
    blocks = {**BODY, "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}
    assert (
        key_for(BODY) == key_for(reordered) == key_for(blocks) == key_for({**BODY, "stream": False})
    )
    assert key_for({**BODY, "system": "Be brief."}) == key_for(
        {**BODY, "system": [{"type": "text", "text": "Be brief."}]}
    )
    assert key_for(BODY, anthropic_beta="b, a") == key_for(BODY, anthropic_beta="a,b")


def test_anything_that_changes_the_answer_changes_the_key():
    base = key_for(BODY)
    assert key_for({**BODY, "max_tokens": 101}) != base
    assert key_for({**BODY, "messages": [{"role": "user", "content": "hi "}]}) != base
    assert key_for(BODY, scope="key_b") != base
    assert key_for(BODY, upstream_url="http://localhost:9000") != base
    assert key_for(BODY, anthropic_version="2026-10-21") != base
    assert key_for(BODY, anthropic_beta="some-beta") != base


def test_normalise_leaves_the_input_alone():
    body = {**BODY, "system": "x"}
    normalise(body)
    assert body["system"] == "x" and body["messages"][0]["content"] == "hi"


@pytest.mark.parametrize(
    ("stop_reason", "cacheable"),
    [("end_turn", True), ("tool_use", True), ("stop_sequence", True),
     ("max_tokens", False), ("refusal", False), ("pause_turn", False)],
)  # fmt: skip
def test_only_complete_answers_are_stored(stop_reason, cacheable):
    assert response_is_cacheable({"type": "message", "stop_reason": stop_reason}) is cacheable


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


def test_entries_expire_after_the_ttl(tmp_path: Path):
    clock = Clock()
    cache = ResponseCache(connect(tmp_path / "c.sqlite3"), ttl_s=60, clock=clock)
    cache.put("k", b'{"x": 1}', "claude-opus-5-5", Usage(input_tokens=10, output_tokens=3))

    hit = cache.get("k")
    assert hit is not None and hit.body == b'{"x": 1}'
    assert (hit.model, hit.input_tokens, hit.output_tokens) == ("claude-opus-5-5", 10, 3)

    clock.now += 59
    assert cache.get("k") is not None
    clock.now += 1
    assert cache.get("k") is None
    assert cache.purge_expired() == 1


def test_expired_rows_are_purged_periodically(tmp_path: Path):
    clock = Clock()
    cache = ResponseCache(connect(tmp_path / "c.sqlite3"), ttl_s=10, clock=clock)
    cache.put("old", b"{}", None, Usage())
    clock.now += 11
    for i in range(PURGE_EVERY - 1):
        cache.put(f"k{i}", b"{}", None, Usage())
    (count,) = cache.db.execute("SELECT COUNT(*) FROM response_cache").fetchone()
    assert count == PURGE_EVERY - 1


def test_cache_survives_a_restart(tmp_path: Path):
    path = tmp_path / "c.sqlite3"
    ResponseCache(connect(path), ttl_s=60).put("k", b"{}", None, Usage())
    assert ResponseCache(connect(path), ttl_s=60).get("k") is not None
