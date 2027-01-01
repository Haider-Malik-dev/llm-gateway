"""One row per request in SQLite, and the summary behind GET /stats."""

from __future__ import annotations

import math
import sqlite3
import time
from collections.abc import Callable, Sequence
from dataclasses import astuple, dataclass, fields
from datetime import UTC, datetime
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    key_id TEXT,
    client TEXT,
    model TEXT,
    stream INTEGER NOT NULL,
    status INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    upstream_ms REAL,
    retries INTEGER NOT NULL,
    cache_hit INTEGER NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd REAL,
    error TEXT
);
CREATE INDEX IF NOT EXISTS requests_ts ON requests (ts);
"""


# A stream has sent its 200 by the time it fails, so the status alone would count it as answered.
# A client that leaves before the end is nobody's error.
FAILED = "(status >= 400 OR COALESCE(error, 'client_disconnected') != 'client_disconnected')"

# With a limit on their age, old rows are deleted at startup and every this many requests.
PURGE_EVERY = 1000


@dataclass(frozen=True)
class LogEntry:
    ts: float
    key_id: str | None
    client: str | None
    model: str | None
    stream: bool
    status: int
    # Total time in the gateway; for a stream, until its last byte.
    latency_ms: float
    # Time waiting on the upstream, retries included; None when it was never called.
    upstream_ms: float | None
    retries: int
    cache_hit: bool
    input_tokens: int
    output_tokens: int
    # None when the model has no price; 0 for cache hits, which cost nothing upstream.
    cost_usd: float | None
    error: str | None = None


_COLUMNS = ", ".join(f.name for f in fields(LogEntry))


def percentile(values: Sequence[float], p: float) -> float | None:
    """Nearest-rank percentile of already sorted values."""
    if not values:
        return None
    rank = max(1, math.ceil(p / 100 * len(values)))
    return values[rank - 1]


class RequestLog:
    def __init__(
        self,
        db: sqlite3.Connection,
        clock: Callable[[], float] = time.time,
        keep_days: float = 0,
    ) -> None:
        self.db = db
        self.clock = clock
        self.keep_days = keep_days  # 0 keeps every row
        self._writes = 0
        self.db.executescript(SCHEMA)
        self.purge_old()

    def record(self, entry: LogEntry) -> None:
        # Before the insert: if the file is locked here, the gateway calls this again, and a row
        # that was already in would be written twice.
        if (self._writes + 1) % PURGE_EVERY == 0:
            self.purge_old()
        placeholders = ", ".join("?" * len(fields(LogEntry)))
        self.db.execute(
            f"INSERT INTO requests ({_COLUMNS}) VALUES ({placeholders})", astuple(entry)
        )
        self.db.commit()
        self._writes += 1

    def purge_old(self) -> int:
        """Delete rows older than `keep_days`. SQLite reuses their space for new ones."""
        if not self.keep_days:
            return 0
        oldest = self.clock() - self.keep_days * 24 * 3600
        cursor = self.db.execute("DELETE FROM requests WHERE ts < ?", (oldest,))
        self.db.commit()
        return cursor.rowcount

    def recent(self, limit: int = 100) -> list[LogEntry]:
        rows = self.db.execute(
            f"SELECT {_COLUMNS} FROM requests ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [_entry(row) for row in rows]

    def stats(self, hours: float = 24.0) -> dict[str, Any]:
        since = self.clock() - hours * 3600
        where = "FROM requests WHERE ts >= ?"
        totals = self.db.execute(
            f"SELECT COUNT(*), SUM(NOT {FAILED}), SUM(cache_hit), SUM(retries), SUM(retries > 0),"
            " SUM(input_tokens), SUM(output_tokens), SUM(cost_usd),"
            " SUM(status = 200 AND cache_hit = 0 AND cost_usd IS NULL) " + where,
            (since,),
        ).fetchone()
        count, ok, hits, retries, retried, tokens_in, tokens_out, cost, unpriced = (
            value or 0 for value in totals
        )
        by_status = dict(
            self.db.execute(
                f"SELECT CAST(status AS TEXT), COUNT(*) {where} GROUP BY status", (since,)
            ).fetchall()
        )
        return {
            "window_hours": hours,
            "since": datetime.fromtimestamp(since, UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "requests": count,
            "ok": ok,
            "errors": count - ok,
            "by_status": by_status,
            "cache_hits": hits,
            "cache_hit_rate": round(hits / count, 4) if count else 0.0,
            "retries": retries,
            "retried_requests": retried,
            "input_tokens": tokens_in,
            "output_tokens": tokens_out,
            "estimated_cost_usd": round(cost, 6),
            "unpriced_requests": unpriced,
            "latency_ms": self._latency(where, (since,)),
            "latency_ms_cache_miss": self._latency(
                where + " AND cache_hit = 0 AND upstream_ms IS NOT NULL", (since,)
            ),
            "latency_ms_cache_hit": self._latency(where + " AND cache_hit = 1", (since,)),
            "by_client": self._group("client", where, since),
            "by_model": self._group("model", where, since),
        }

    def _latency(self, where: str, params: tuple[Any, ...]) -> dict[str, float | None]:
        values = [
            row[0] for row in self.db.execute(f"SELECT latency_ms {where} ORDER BY 1", params)
        ]
        return {"p50": percentile(values, 50), "p95": percentile(values, 95)}

    def _group(self, column: str, where: str, since: float) -> list[dict[str, Any]]:
        rows = self.db.execute(
            f"SELECT {column}, COUNT(*), SUM({FAILED}), SUM(cache_hit), SUM(input_tokens),"
            f" SUM(output_tokens), SUM(cost_usd) {where} GROUP BY {column} ORDER BY 2 DESC",
            (since,),
        ).fetchall()
        return [
            {
                column: name,
                "requests": requests,
                "errors": errors,
                "cache_hits": hits,
                "input_tokens": tokens_in,
                "output_tokens": tokens_out,
                "estimated_cost_usd": round(cost or 0.0, 6),
            }
            for name, requests, errors, hits, tokens_in, tokens_out, cost in rows
        ]


def _entry(row: tuple[Any, ...]) -> LogEntry:
    values = dict(zip((f.name for f in fields(LogEntry)), row, strict=True))
    values["stream"] = bool(values["stream"])
    values["cache_hit"] = bool(values["cache_hit"])
    return LogEntry(**values)
