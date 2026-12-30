"""Client API keys issued by the gateway, with daily input and output token budgets."""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

KEY_PREFIX = "gw-"

SCHEMA = """
CREATE TABLE IF NOT EXISTS api_keys (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    key_hash TEXT NOT NULL UNIQUE,
    daily_input_tokens INTEGER,
    daily_output_tokens INTEGER,
    created_at REAL NOT NULL,
    revoked_at REAL
);
CREATE TABLE IF NOT EXISTS usage_daily (
    key_id TEXT NOT NULL,
    day TEXT NOT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (key_id, day)
);
"""

_KEY_COLUMNS = "id, name, daily_input_tokens, daily_output_tokens, created_at, revoked_at"


@dataclass(frozen=True)
class ApiKey:
    id: str
    name: str
    # None means no limit.
    daily_input_tokens: int | None
    daily_output_tokens: int | None
    created_at: float
    revoked_at: float | None = None


@dataclass(frozen=True)
class OverBudget:
    kind: str  # "input" or "output"
    limit: int
    used: int
    resets_at: datetime

    def message(self, key: ApiKey) -> str:
        return (
            f"API key '{key.name}' ({key.id}) has used {self.used:,} of its {self.limit:,} "
            f"daily {self.kind} tokens. The budget resets at "
            f"{self.resets_at:%Y-%m-%dT%H:%M:%SZ} (midnight UTC)."
        )


def hash_secret(secret: str) -> str:
    # Keys are 192 random bits, so a fast hash is enough; nobody can brute-force the input.
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def _check_budgets(*limits: int | None) -> None:
    if any(limit is not None and limit < 0 for limit in limits):
        raise ValueError("daily budgets must be >= 0")


class KeyStore:
    def __init__(self, db: sqlite3.Connection, clock: Callable[[], float] = time.time) -> None:
        self.db = db
        self.clock = clock
        self.db.executescript(SCHEMA)

    def create(
        self,
        name: str,
        *,
        daily_input_tokens: int | None = None,
        daily_output_tokens: int | None = None,
    ) -> tuple[ApiKey, str]:
        """Issue a key. The secret is returned once; only its hash is stored."""
        _check_budgets(daily_input_tokens, daily_output_tokens)
        secret = KEY_PREFIX + secrets.token_urlsafe(24)
        key = ApiKey(
            id="key_" + secrets.token_hex(4),
            name=name,
            daily_input_tokens=daily_input_tokens,
            daily_output_tokens=daily_output_tokens,
            created_at=self.clock(),
        )
        row = (key.id, name, hash_secret(secret), daily_input_tokens, daily_output_tokens)
        self.db.execute(
            "INSERT INTO api_keys (id, name, key_hash, daily_input_tokens, daily_output_tokens,"
            " created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (*row, key.created_at),
        )
        self.db.commit()
        return key, secret

    def authenticate(self, secret: str) -> ApiKey | None:
        """The active key for this secret, or None if it is unknown or revoked."""
        row = self.db.execute(
            f"SELECT {_KEY_COLUMNS} FROM api_keys WHERE key_hash = ? AND revoked_at IS NULL",
            (hash_secret(secret),),
        ).fetchone()
        return ApiKey(*row) if row else None

    def get(self, key_id: str) -> ApiKey | None:
        row = self.db.execute(
            f"SELECT {_KEY_COLUMNS} FROM api_keys WHERE id = ?", (key_id,)
        ).fetchone()
        return ApiKey(*row) if row else None

    def list(self) -> list[ApiKey]:
        rows = self.db.execute(f"SELECT {_KEY_COLUMNS} FROM api_keys ORDER BY created_at")
        return [ApiKey(*row) for row in rows]

    def set_budgets(
        self, key_id: str, *, daily_input_tokens: int | None, daily_output_tokens: int | None
    ) -> bool:
        """Change both budgets of an active key. Its next request is checked against them."""
        _check_budgets(daily_input_tokens, daily_output_tokens)
        cursor = self.db.execute(
            "UPDATE api_keys SET daily_input_tokens = ?, daily_output_tokens = ?"
            " WHERE id = ? AND revoked_at IS NULL",
            (daily_input_tokens, daily_output_tokens, key_id),
        )
        self.db.commit()
        return cursor.rowcount == 1

    def revoke(self, key_id: str) -> bool:
        cursor = self.db.execute(
            "UPDATE api_keys SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL",
            (self.clock(), key_id),
        )
        self.db.commit()
        return cursor.rowcount == 1

    def today(self) -> str:
        return datetime.fromtimestamp(self.clock(), UTC).strftime("%Y-%m-%d")

    def usage_today(self, key_id: str) -> tuple[int, int]:
        row = self.db.execute(
            "SELECT input_tokens, output_tokens FROM usage_daily WHERE key_id = ? AND day = ?",
            (key_id, self.today()),
        ).fetchone()
        return (row[0], row[1]) if row else (0, 0)

    def add_usage(self, key_id: str, input_tokens: int, output_tokens: int) -> None:
        if not (input_tokens or output_tokens):
            return
        # One statement, so concurrent workers sharing the file never lose an increment.
        self.db.execute(
            "INSERT INTO usage_daily (key_id, day, input_tokens, output_tokens)"
            " VALUES (?, ?, ?, ?)"
            " ON CONFLICT (key_id, day) DO UPDATE SET"
            " input_tokens = input_tokens + excluded.input_tokens,"
            " output_tokens = output_tokens + excluded.output_tokens",
            (key_id, self.today(), input_tokens, output_tokens),
        )
        self.db.commit()

    def check_budget(self, key: ApiKey) -> OverBudget | None:
        """Whether the key has already used up a daily budget.

        Checked before a request is sent. The output size isn't known until the response,
        so the request that crosses a limit is allowed to finish.
        """
        if key.daily_input_tokens is None and key.daily_output_tokens is None:
            return None
        used_input, used_output = self.usage_today(key.id)
        now = datetime.fromtimestamp(self.clock(), UTC)
        resets_at = datetime(now.year, now.month, now.day, tzinfo=UTC) + timedelta(days=1)
        if key.daily_input_tokens is not None and used_input >= key.daily_input_tokens:
            return OverBudget("input", key.daily_input_tokens, used_input, resets_at)
        if key.daily_output_tokens is not None and used_output >= key.daily_output_tokens:
            return OverBudget("output", key.daily_output_tokens, used_output, resets_at)
        return None
