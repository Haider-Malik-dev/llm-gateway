"""Token usage as the Messages API reports it, from a response or from a stream."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0

    @property
    def total_input_tokens(self) -> int:
        """Every prompt token the request processed, cached or not. Budgets count this."""
        return self.input_tokens + self.cache_creation_input_tokens + self.cache_read_input_tokens

    def update(self, data: Mapping[str, Any] | None) -> None:
        """Take the counts present in a `usage` object; missing or null fields are kept."""
        if not isinstance(data, Mapping):
            return
        for field in fields(self):
            value = data.get(field.name)
            if isinstance(value, int) and not isinstance(value, bool):
                setattr(self, field.name, value)

    @classmethod
    def from_message(cls, message: Mapping[str, Any] | None) -> Usage:
        usage = cls()
        if isinstance(message, Mapping):
            usage.update(message.get("usage"))
        return usage


# Prompt caching multipliers on the input price (5-minute cache writes, cache reads).
CACHE_WRITE_MULTIPLIER = 1.25
CACHE_READ_MULTIPLIER = 0.1


def estimate_cost(
    prices: Mapping[str, tuple[float, float]], model: str | None, usage: Usage
) -> float | None:
    """List-price cost in USD, or None when the model is not in the price table."""
    if model is None or model not in prices:
        return None
    input_price, output_price = prices[model]
    total = (
        usage.input_tokens * input_price
        + usage.cache_creation_input_tokens * input_price * CACHE_WRITE_MULTIPLIER
        + usage.cache_read_input_tokens * input_price * CACHE_READ_MULTIPLIER
        + usage.output_tokens * output_price
    )
    return total / 1_000_000


class SSEUsageTracker:
    """Watches a Messages API event stream go past and keeps the usage it reports.

    `message_start` carries the input counts, and `message_delta` the cumulative output
    count (and sometimes updated input counts). Only those events and `error` are parsed;
    the text deltas, which are nearly all of the bytes, are skipped by their event name.
    """

    WATCHED = frozenset({"message_start", "message_delta", "error"})

    def __init__(self) -> None:
        self.usage = Usage()
        self.model: str | None = None
        self.stop_reason: str | None = None
        self.error_type: str | None = None
        self._buffer = b""

    def feed(self, chunk: bytes) -> None:
        self._buffer += chunk
        if b"\r" in self._buffer:
            self._buffer = self._buffer.replace(b"\r\n", b"\n")
        while (end := self._buffer.find(b"\n\n")) >= 0:
            event, self._buffer = self._buffer[:end], self._buffer[end + 2 :]
            self._handle(event)

    def _handle(self, event: bytes) -> None:
        name: str | None = None
        data: list[bytes] = []
        for line in event.split(b"\n"):
            if line.startswith(b"event:"):
                name = line[6:].strip().decode("utf-8", "replace")
            elif line.startswith(b"data:"):
                data.append(line[5:])
        if not data or (name is not None and name not in self.WATCHED):
            return
        try:
            payload = json.loads(b"\n".join(data))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return
        if not isinstance(payload, dict):
            return
        kind = payload.get("type")
        if kind == "message_start":
            message = payload.get("message") or {}
            self.model = message.get("model") or self.model
            self.usage.update(message.get("usage"))
        elif kind == "message_delta":
            self.usage.update(payload.get("usage"))
            self.stop_reason = (payload.get("delta") or {}).get("stop_reason") or self.stop_reason
        elif kind == "error":
            self.error_type = (payload.get("error") or {}).get("type") or "error"
