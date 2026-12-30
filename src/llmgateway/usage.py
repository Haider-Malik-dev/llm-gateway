"""Token usage as the Messages API reports it, from a response or from a stream."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

from llmgateway.config import (
    CACHE_READ_MULTIPLIERS,
    CACHE_WRITE_1H_MULTIPLIER,
    CACHE_WRITE_5M_MULTIPLIER,
    DEFAULT_CACHE_READ_MULTIPLIER,
    LONG_PROMPT_MULTIPLIERS,
)

# The date in a pinned model id, as in claude-haiku-4-5-20251001.
_DATE_SUFFIX = re.compile(r"-20\d{6}$")


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    # The part of cache_creation_input_tokens written with a one-hour lifetime.
    cache_creation_1h_input_tokens: int = 0

    @property
    def total_input_tokens(self) -> int:
        """Every prompt token the request processed, cached or not. Budgets count this."""
        return self.input_tokens + self.cache_creation_input_tokens + self.cache_read_input_tokens

    def update(self, data: Mapping[str, Any] | None) -> None:
        """Take the counts present in a `usage` object; missing or null fields are kept."""
        if not isinstance(data, Mapping):
            return
        counts = dict(data)
        if isinstance(breakdown := data.get("cache_creation"), Mapping):
            counts["cache_creation_1h_input_tokens"] = breakdown.get("ephemeral_1h_input_tokens")
        for field in fields(self):
            value = counts.get(field.name)
            if isinstance(value, int) and not isinstance(value, bool):
                setattr(self, field.name, value)

    @classmethod
    def from_message(cls, message: Mapping[str, Any] | None) -> Usage:
        usage = cls()
        if isinstance(message, Mapping):
            usage.update(message.get("usage"))
        return usage


def estimate_cost(
    prices: Mapping[str, tuple[float, float]], model: str | None, usage: Usage
) -> float | None:
    """List-price cost in USD, or None when the model is not in the price table.

    The API reports the dated id of some models even when the request used the short name, so
    a dated id without a price of its own is looked up without the date.
    """
    if model is None:
        return None
    short_name = _DATE_SUFFIX.sub("", model)
    price = prices.get(model) or prices.get(short_name)
    if price is None:
        return None
    input_price, output_price = price
    written_1h = usage.cache_creation_1h_input_tokens
    written_5m = usage.cache_creation_input_tokens - written_1h
    # Everything on the input side, in units of one uncached input token.
    input_units = (
        usage.input_tokens
        + written_5m * CACHE_WRITE_5M_MULTIPLIER
        + written_1h * CACHE_WRITE_1H_MULTIPLIER
        + usage.cache_read_input_tokens
        * CACHE_READ_MULTIPLIERS.get(short_name, DEFAULT_CACHE_READ_MULTIPLIER)
    )
    cost = (input_units * input_price + usage.output_tokens * output_price) / 1_000_000
    if long_prompt := LONG_PROMPT_MULTIPLIERS.get(short_name):
        limit, multiplier = long_prompt
        if usage.total_input_tokens > limit:
            cost *= multiplier
    return cost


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
