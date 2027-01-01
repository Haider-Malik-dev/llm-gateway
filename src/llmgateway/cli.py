from __future__ import annotations

import argparse
import io
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path

from llmgateway.config import DEFAULT_UPSTREAM_URL, Settings, load_env_file
from llmgateway.db import connect
from llmgateway.fake_upstream import FakeConfig, create_fake_upstream
from llmgateway.keys import KeyStore

LOG_LEVELS = ["critical", "error", "warning", "info", "debug"]


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        # A pipe on Windows gets the local code page, which cannot hold every client name.
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    try:
        load_env_file()
        return args.handler(args)
    except (ValueError, sqlite3.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-gateway", description="Caching, retrying proxy for the Anthropic Messages API."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    serve = commands.add_parser("serve", help="run the gateway (settings come from the env)")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--workers", type=int, default=1)
    serve.add_argument(
        "--access-log", action="store_true", help="also print uvicorn's per-request log line"
    )
    serve.add_argument("--log-level", choices=LOG_LEVELS, default="info")
    serve.set_defaults(handler=cmd_serve)

    fake = commands.add_parser(
        "fake-upstream", help="run a fake Messages API with latency and failure injection"
    )
    fake.add_argument("--host", default="127.0.0.1")
    fake.add_argument("--port", type=int, default=9000)
    fake.add_argument("--latency-ms", type=float, default=200.0, help="delay before answering")
    fake.add_argument("--jitter-ms", type=float, default=0.0, help="extra uniform random delay")
    fake.add_argument("--fail-529-pct", type=float, default=0.0, help="share answered with 529")
    fake.add_argument(
        "--fail-429-pct", type=float, default=0.0, help="share answered with 429 + retry-after"
    )
    fake.add_argument("--retry-after", type=float, default=1.0, help="seconds, sent with 429s")
    fake.add_argument("--chunk-delay-ms", type=float, default=0.0, help="gap between deltas")
    fake.add_argument("--seed", type=int, help="seed for latency jitter and failure draws")
    fake.add_argument("--api-key", help="require this x-api-key on every request")
    fake.add_argument("--log-level", choices=LOG_LEVELS, default="warning")
    fake.set_defaults(handler=cmd_fake_upstream)

    keys = commands.add_parser("keys", help="issue, list and revoke client API keys")
    keys.add_argument("--db", type=Path, help="database file (default: GATEWAY_DB)")
    key_commands = keys.add_subparsers(dest="keys_command", required=True)

    create = key_commands.add_parser("create", help="issue a key; the secret is shown once")
    create.add_argument("name", help="who the key is for, e.g. billing-bot")
    create.add_argument("--daily-input", type=int, metavar="TOKENS", help="input token budget")
    create.add_argument("--daily-output", type=int, metavar="TOKENS", help="output token budget")
    create.set_defaults(handler=cmd_keys_create)

    budget = key_commands.add_parser(
        "set-budget", help="change a key's daily budgets; the app keeps its key"
    )
    budget.add_argument("key_id")
    for kind in ("input", "output"):
        budget.add_argument(
            f"--daily-{kind}",
            type=_tokens_or_unlimited,
            default=argparse.SUPPRESS,
            metavar="TOKENS",
            help=f"{kind} token budget, or 'unlimited' (default: unchanged)",
        )
    budget.set_defaults(handler=cmd_keys_set_budget)

    listing = key_commands.add_parser("list", help="show keys, budgets and today's usage")
    listing.set_defaults(handler=cmd_keys_list)

    revoke = key_commands.add_parser("revoke", help="stop accepting a key")
    revoke.add_argument("key_id")
    revoke.set_defaults(handler=cmd_keys_revoke)
    return parser


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    settings = Settings.from_env()  # fail here with a readable message, not inside a worker
    if settings.upstream_api_key is None and settings.upstream_url == DEFAULT_UPSTREAM_URL:
        # Every client would get "invalid x-api-key" and look for the fault in its own key.
        raise ValueError("set GATEWAY_UPSTREAM_API_KEY, the key the gateway sends to the API")
    uvicorn.run(
        "llmgateway.app:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        workers=args.workers,
        access_log=args.access_log,
        log_level=args.log_level,
    )
    return 0


def cmd_fake_upstream(args: argparse.Namespace) -> int:
    import uvicorn

    config = FakeConfig(
        latency_ms=args.latency_ms,
        jitter_ms=args.jitter_ms,
        fail_529_pct=args.fail_529_pct,
        fail_429_pct=args.fail_429_pct,
        retry_after_s=args.retry_after,
        chunk_delay_ms=args.chunk_delay_ms,
        seed=args.seed,
        api_key=args.api_key,
    )
    print(
        f"fake upstream on http://{args.host}:{args.port}: latency {config.latency_ms:g} ms"
        f" (+0-{config.jitter_ms:g} ms jitter), {config.fail_529_pct:g}% 529s,"
        f" {config.fail_429_pct:g}% 429s with retry-after {config.retry_after_s:g}s",
        file=sys.stderr,
    )
    uvicorn.run(
        create_fake_upstream(config),
        host=args.host,
        port=args.port,
        access_log=False,
        log_level=args.log_level,
    )
    return 0


def _key_store(args: argparse.Namespace, *, new: bool = False) -> KeyStore:
    path = args.db or Settings.from_env().db_path
    if not new and not path.exists():
        # SQLite would make an empty one here, and every key would seem to be gone.
        raise ValueError(
            f"no database at {path.absolute()}; check --db or GATEWAY_DB "
            "(only `keys create` makes a new one)"
        )
    try:
        return KeyStore(connect(path))
    except sqlite3.Error as exc:
        raise ValueError(f"cannot use {path}: {exc}") from exc


def _tokens_or_unlimited(text: str) -> int | None:
    try:
        return None if text == "unlimited" else int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number or 'unlimited'") from None


def _budget(value: int | None) -> str:
    return "unlimited" if value is None else f"{value:,}"


def cmd_keys_create(args: argparse.Namespace) -> int:
    store = _key_store(args, new=True)
    key, secret = store.create(
        args.name, daily_input_tokens=args.daily_input, daily_output_tokens=args.daily_output
    )
    # The secret alone goes to stdout so `KEY=$(llm-gateway keys create app)` works.
    print(
        f"Created {key.id} ({key.name}): daily input {_budget(key.daily_input_tokens)}, "
        f"daily output {_budget(key.daily_output_tokens)}. The secret is shown only once.",
        file=sys.stderr,
    )
    print(secret)
    return 0


def cmd_keys_set_budget(args: argparse.Namespace) -> int:
    given = vars(args)
    if not given.keys() & {"daily_input", "daily_output"}:
        raise ValueError("give --daily-input, --daily-output or both")
    store = _key_store(args)
    key = store.get(args.key_id)
    if key is None or not store.set_budgets(
        key.id,
        daily_input_tokens=given.get("daily_input", key.daily_input_tokens),
        daily_output_tokens=given.get("daily_output", key.daily_output_tokens),
    ):
        print(f"error: no active key with id {args.key_id}", file=sys.stderr)
        return 1
    key = store.get(key.id)
    print(
        f"{key.id} ({key.name}): daily input {_budget(key.daily_input_tokens)}, "
        f"daily output {_budget(key.daily_output_tokens)}."
    )
    return 0


def cmd_keys_list(args: argparse.Namespace) -> int:
    store = _key_store(args)
    keys = store.list()
    if not keys:
        print("No keys yet. Create one with: llm-gateway keys create NAME")
        return 0
    print(
        f"{'id':<13} {'name':<20} {'input today / budget':<28} {'output today / budget':<28} status"
    )
    for key in keys:
        used_in, used_out = store.usage_today(key.id)
        status = "active"
        if key.revoked_at is not None:
            status = "revoked " + datetime.fromtimestamp(key.revoked_at, UTC).strftime("%Y-%m-%d")
        print(
            f"{key.id:<13} {key.name:<20} "
            f"{f'{used_in:,} / {_budget(key.daily_input_tokens)}':<28} "
            f"{f'{used_out:,} / {_budget(key.daily_output_tokens)}':<28} {status}"
        )
    return 0


def cmd_keys_revoke(args: argparse.Namespace) -> int:
    if _key_store(args).revoke(args.key_id):
        print(f"Revoked {args.key_id}.")
        return 0
    print(f"error: no active key with id {args.key_id}", file=sys.stderr)
    return 1
