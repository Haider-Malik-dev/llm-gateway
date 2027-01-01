"""Exact-match response cache in SQLite, keyed on the normalised request body."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from llmgateway.usage import Usage

SCHEMA = """
CREATE TABLE IF NOT EXISTS response_cache (
    key TEXT PRIMARY KEY,
    body BLOB NOT NULL,
    model TEXT,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS response_cache_expires ON response_cache (expires_at);
"""

# Server tools fetch from the web, run code or call MCP servers, so the same request can
# legitimately produce a different answer a minute later.
SERVER_TOOL_PREFIXES = ("web_search", "web_fetch", "code_execution", "mcp_toolset")

# Refusals, max_tokens truncation and pause_turn are not pinned for the whole TTL; the next
# identical request goes upstream again.
CACHEABLE_STOP_REASONS = frozenset({"end_turn", "stop_sequence", "tool_use"})

# Expired rows are ignored on read and deleted at startup and every this many writes.
PURGE_EVERY = 1000


def skip_reason(body: Mapping[str, Any], headers: Mapping[str, str]) -> str | None:
    """None if the request is safe to answer from the cache, else why it is not.

    No current Claude model is deterministic, so a cache hit always returns an earlier
    sample. That is acceptable for a plain request repeated verbatim; it is not when the
    client asked for sampling variety, wants a live stream, or the answer depends on
    something outside the request.
    """
    if body.get("stream") is True:
        return "stream"
    cache_control = headers.get("cache-control", "").lower()
    if (
        headers.get("x-gateway-cache", "").lower() == "bypass"
        or "no-store" in cache_control
        or "no-cache" in cache_control
    ):
        return "client_opt_out"
    temperature = body.get("temperature")
    if temperature is not None and temperature != 0:
        return "temperature"
    if body.get("top_p") is not None or body.get("top_k") is not None:
        return "sampling"
    tools = body.get("tools")
    for tool in tools if isinstance(tools, list) else []:
        if isinstance(tool, dict) and str(tool.get("type", "")).startswith(SERVER_TOOL_PREFIXES):
            return "server_tool"
    if body.get("mcp_servers") or body.get("container"):
        return "external_state"
    if _has_url_source(body.get("messages")):
        return "url_source"
    return None


def _has_url_source(messages: Any) -> bool:
    """Whether an image or document is given as a URL, which can serve something new each time."""
    pending = [messages]
    while pending:
        item = pending.pop()
        if isinstance(item, list):
            pending += item
        elif isinstance(item, dict):
            source = item.get("source")
            if isinstance(source, dict):
                if source.get("type") == "url":
                    return True
                pending.append(source.get("content"))  # a document made of blocks
            pending.append(item.get("content"))  # a message's blocks, or a tool result's
    return False


def normalise(body: Mapping[str, Any]) -> dict[str, Any]:
    """Rewrite equivalent spellings of the same request into one form.

    Key order and whitespace disappear when the key is serialised. Here: `stream: false` is
    the default, and string content is shorthand for a single text block.
    """
    out = {k: v for k, v in body.items() if not (k == "stream" and v is False)}
    if isinstance(out.get("system"), str):
        out["system"] = [{"type": "text", "text": out["system"]}]
    messages = out.get("messages")
    if isinstance(messages, list):
        out["messages"] = [
            {**m, "content": [{"type": "text", "text": m["content"]}]}
            if isinstance(m, dict) and isinstance(m.get("content"), str)
            else m
            for m in messages
        ]
    return out


def cache_key(
    body: Mapping[str, Any],
    *,
    scope: str,
    upstream_url: str,
    anthropic_version: str | None,
    anthropic_beta: str | None,
    query: str = "",
) -> str:
    """SHA-256 over the normalised body plus everything outside it that changes the answer."""
    betas = sorted(b.strip() for b in (anthropic_beta or "").split(",") if b.strip())
    payload = {
        "scope": scope,
        "upstream": upstream_url,
        "anthropic_version": anthropic_version,
        "anthropic_beta": betas,
        "query": query,
        "body": normalise(body),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    # surrogatepass: a client that cut a string inside an emoji sends half of it, as \ud83d.
    return hashlib.sha256(encoded.encode("utf-8", "surrogatepass")).hexdigest()


def response_is_cacheable(message: Mapping[str, Any]) -> bool:
    return message.get("type") == "message" and message.get("stop_reason") in (
        CACHEABLE_STOP_REASONS
    )


@dataclass(frozen=True)
class CachedResponse:
    body: bytes
    model: str | None
    input_tokens: int
    output_tokens: int


class ResponseCache:
    def __init__(
        self, db: sqlite3.Connection, ttl_s: int, clock: Callable[[], float] = time.time
    ) -> None:
        self.db = db
        self.ttl_s = ttl_s
        self.clock = clock
        self._writes = 0
        self.db.executescript(SCHEMA)
        self.purge_expired()

    @property
    def enabled(self) -> bool:
        return self.ttl_s > 0

    def get(self, key: str) -> CachedResponse | None:
        row = self.db.execute(
            "SELECT body, model, input_tokens, output_tokens FROM response_cache"
            " WHERE key = ? AND expires_at > ?",
            (key, self.clock()),
        ).fetchone()
        return CachedResponse(bytes(row[0]), row[1], row[2], row[3]) if row else None

    def put(self, key: str, body: bytes, model: str | None, usage: Usage) -> None:
        now = self.clock()
        tokens = (usage.total_input_tokens, usage.output_tokens)
        self.db.execute(
            "INSERT OR REPLACE INTO response_cache"
            " (key, body, model, input_tokens, output_tokens, created_at, expires_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (key, body, model, *tokens, now, now + self.ttl_s),
        )
        self.db.commit()
        self._writes += 1
        if self._writes % PURGE_EVERY == 0:
            self.purge_expired()

    def purge_expired(self) -> int:
        cursor = self.db.execute(
            "DELETE FROM response_cache WHERE expires_at <= ?", (self.clock(),)
        )
        self.db.commit()
        return cursor.rowcount
