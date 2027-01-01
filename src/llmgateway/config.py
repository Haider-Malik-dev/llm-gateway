from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import find_dotenv, load_dotenv
from pydantic import BaseModel, Field, ValidationError, field_validator

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_UPSTREAM_URL = "https://api.anthropic.com"

# List prices from https://platform.claude.com/docs/en/about-claude/pricing. This is the one
# place to update when they change; GATEWAY_PRICES can add or override models without a release.

# USD per 1M tokens as (input, output), as listed on 2026-12-30.
DEFAULT_PRICES: dict[str, tuple[float, float]] = {
    "claude-fable-5-2": (8.00, 40.00),
    "claude-mythos-5-2": (8.00, 40.00),
    "claude-fable-5-1": (10.00, 50.00),
    "claude-mythos-5-1": (10.00, 50.00),
    "claude-fable-5": (10.00, 50.00),
    "claude-mythos-5": (10.00, 50.00),
    "claude-opus-5-6": (4.00, 20.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-5": (5.00, 25.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-opus-4-7": (5.00, 25.00),
    "claude-opus-4-6": (5.00, 25.00),
    "claude-opus-4-5": (5.00, 25.00),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1.00, 5.00),
}

# Models that charge a multiple of every price once the prompt is over this many tokens.
LONG_PROMPT_MULTIPLIERS: dict[str, tuple[int, float]] = {"claude-haiku-5-5": (100_000, 5.0)}

# Prompt caching prices, as multiples of the input price. Writes depend on how long the entry
# lives, reads on the model: those missing from CACHE_READ_MULTIPLIERS pay the default.
CACHE_WRITE_5M_MULTIPLIER = 1.25
CACHE_WRITE_1H_MULTIPLIER = 2.0
DEFAULT_CACHE_READ_MULTIPLIER = 0.1
CACHE_READ_MULTIPLIERS: dict[str, float] = {
    "claude-fable-5-2": 0.025,
    "claude-mythos-5-2": 0.025,
    "claude-fable-5-1": 0.025,
    "claude-mythos-5-1": 0.025,
    "claude-opus-5-6": 0.05,
    "claude-opus-5-5": 0.05,
    "claude-sonnet-5-6": 0.05,
    "claude-sonnet-5-5": 0.05,
}

# Settings field -> environment variable. Deliberately no ANTHROPIC_* names: those configure
# SDK clients (ANTHROPIC_BASE_URL, ANTHROPIC_API_KEY), and a shell or .env set up for a client
# must not redirect the gateway or lend it a key. GATEWAY_UPSTREAM_API_KEY is the real key the
# gateway sends upstream; clients never see it.
ENV_NAMES = {
    "upstream_url": "GATEWAY_UPSTREAM_URL",
    "upstream_api_key": "GATEWAY_UPSTREAM_API_KEY",
    "upstream_timeout_s": "GATEWAY_UPSTREAM_TIMEOUT",
    "db_path": "GATEWAY_DB",
    "cache_ttl_s": "GATEWAY_CACHE_TTL",
    "cache_shared": "GATEWAY_CACHE_SHARED",
    "max_retries": "GATEWAY_MAX_RETRIES",
    "retry_base_delay_s": "GATEWAY_RETRY_BASE_DELAY",
    "retry_max_delay_s": "GATEWAY_RETRY_MAX_DELAY",
    "retry_total_timeout_s": "GATEWAY_RETRY_TOTAL_TIMEOUT",
    "admin_token": "GATEWAY_ADMIN_TOKEN",
    "log_days": "GATEWAY_LOG_DAYS",
}


class Settings(BaseModel):
    upstream_url: str = DEFAULT_UPSTREAM_URL
    upstream_api_key: str | None = None
    upstream_timeout_s: float = Field(default=600.0, gt=0)
    db_path: Path = Path("gateway.sqlite3")
    # 0 turns the response cache off.
    cache_ttl_s: int = Field(default=3600, ge=0)
    # False keeps each client key's cache entries separate.
    cache_shared: bool = False
    # 0 turns retries off.
    max_retries: int = Field(default=4, ge=0, le=20)
    retry_base_delay_s: float = Field(default=0.5, gt=0)
    retry_max_delay_s: float = Field(default=8.0, gt=0)
    # Wall-clock cap on one request's retrying, measured from the first attempt.
    retry_total_timeout_s: float = Field(default=30.0, ge=0)
    # When set, GET /stats requires it as a bearer token.
    admin_token: str | None = None
    # Days a request stays in the log. 0 keeps everything.
    log_days: float = Field(default=0, ge=0)
    prices: dict[str, tuple[float, float]] = Field(default_factory=lambda: dict(DEFAULT_PRICES))

    @field_validator("upstream_url")
    @classmethod
    def _http_url(cls, value: str) -> str:
        parts = urlsplit(value)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"must start with http:// or https://, as in {DEFAULT_UPSTREAM_URL}")
        return value.rstrip("/")

    @classmethod
    def from_env(cls) -> Settings:
        values: dict[str, object] = {
            field: os.environ[name] for field, name in ENV_NAMES.items() if os.environ.get(name)
        }
        raw_prices = os.environ.get("GATEWAY_PRICES")
        if raw_prices:
            values["prices"] = {**DEFAULT_PRICES, **parse_prices(raw_prices)}
        try:
            return cls.model_validate(values)
        except ValidationError as exc:
            # Name what the user set. Pydantic only knows the field behind it.
            problems = [
                f"{ENV_NAMES[str(e['loc'][0])]}={e['input']!r}: "
                + e["msg"].removeprefix("Value error, ")
                for e in exc.errors()
            ]
            raise ValueError("; ".join(problems)) from exc


def load_env_file() -> None:
    """Load .env from the working directory or the nearest parent that has one.

    Plain load_dotenv() searches upwards from the calling module's file, which for an
    installed package is site-packages, not the directory the command was run in. Variables
    already set in the environment win.
    """
    path = find_dotenv(usecwd=True)
    try:
        load_dotenv(path)
    except UnicodeDecodeError as exc:  # what `echo ... > .env` writes in Windows PowerShell
        raise ValueError(f"{path} is not UTF-8 text; save it as UTF-8 and try again") from exc


def parse_prices(raw: str) -> dict[str, tuple[float, float]]:
    """Parse GATEWAY_PRICES, a JSON object of model -> [input, output] USD per 1M tokens."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"GATEWAY_PRICES is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("GATEWAY_PRICES must be a JSON object of model -> [input, output]")
    prices: dict[str, tuple[float, float]] = {}
    for model, pair in data.items():
        if not (isinstance(pair, list) and len(pair) == 2 and all(map(_is_price, pair))):
            raise ValueError(f"GATEWAY_PRICES[{model!r}] must be [input, output], both >= 0")
        prices[model] = (float(pair[0]), float(pair[1]))
    return prices


def _is_price(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and value >= 0
