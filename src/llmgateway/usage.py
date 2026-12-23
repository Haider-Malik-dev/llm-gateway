"""Token usage as the Messages API reports it."""

from __future__ import annotations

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
