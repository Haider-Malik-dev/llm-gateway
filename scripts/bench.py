"""Load test: the fake upstream directly, then the same load through the gateway.

The fake upstream and the gateway run as separate processes on this machine (started
with `python -m llmgateway ...`); this script is the asyncio + httpx client. Phases:

1. direct     N unique requests straight to the fake upstream
2. miss       N unique requests through the gateway (each one a cache miss)
3. hit        the same N requests again (each one a cache hit)
4. the same three phases one request at a time, with N/5 requests each
5. failures   N requests through a gateway with retries off, then N through one with
              retries on, against a fake upstream that answers 20% of requests with 529

Usage: python scripts/bench.py [--requests 1000] [--concurrency 10] [--latency-ms 100]
"""

from __future__ import annotations

import argparse
import asyncio
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import httpx

from llmgateway.db import connect
from llmgateway.keys import KeyStore
from llmgateway.requestlog import percentile

MODEL = "claude-opus-5-5"
API_VERSION = "2023-06-01"


@dataclass
class Result:
    status: int
    latency_ms: float
    cache: str | None
    upstream_ms: float | None
    retries: int


@dataclass
class Phase:
    results: list[Result]
    seconds: float

    @property
    def latencies(self) -> list[float]:
        return [r.latency_ms for r in self.results]

    @property
    def ok(self) -> int:
        return sum(r.status == 200 for r in self.results)

    @property
    def throughput(self) -> float:
        return len(self.results) / self.seconds


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextmanager
def process(name: str, args: list[str], env: dict[str, str], cwd: Path) -> Iterator[str]:
    """Run `python -m llmgateway ARGS --port P` and wait until /health answers."""
    port = free_port()
    # Only what this script sets: no ANTHROPIC_* or GATEWAY_* settings from the shell, so the
    # gateway's upstream is always the fake one and no real key is ever sent anywhere.
    inherited = {
        name: value
        for name, value in os.environ.items()
        if not name.upper().startswith(("ANTHROPIC_", "GATEWAY_"))
    }
    full_env = {**inherited, **env}
    proc = subprocess.Popen(
        [sys.executable, "-m", "llmgateway", *args, "--port", str(port)],
        env=full_env,
        cwd=cwd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 120
    while True:
        try:
            if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        if proc.poll() is not None or time.monotonic() > deadline:
            proc.kill()
            raise RuntimeError(f"{name} did not start")
        time.sleep(0.2)
    log(f"  started {name} on {url}")
    try:
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=30)


def request_body(tag: str, i: int) -> dict:
    return {
        "model": MODEL,
        "max_tokens": 256,
        "messages": [{"role": "user", "content": f"[{tag}] Summarise support ticket #{i}."}],
    }


async def run_phase(client: httpx.AsyncClient, bodies: list[dict], concurrency: int) -> Phase:
    """Send every body with `concurrency` workers, each sending its next request when the
    previous one returns."""
    results: list[Result] = []
    queue = iter(bodies)

    async def worker() -> None:
        for body in queue:
            started = time.perf_counter()
            response = await client.post("/v1/messages", json=body)
            latency_ms = (time.perf_counter() - started) * 1000
            upstream = response.headers.get("x-gateway-upstream-ms")
            results.append(
                Result(
                    status=response.status_code,
                    latency_ms=latency_ms,
                    cache=response.headers.get("x-gateway-cache"),
                    upstream_ms=float(upstream) if upstream else None,
                    retries=int(response.headers.get("x-gateway-retries", 0)),
                )
            )

    started_phase = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    return Phase(results, time.perf_counter() - started_phase)


async def measure(
    url: str, phases: list[list[dict]], concurrency: int, api_key: str | None = None
) -> list[Phase]:
    """Run phases back to back on one client, so later phases reuse warm connections."""
    headers = {"anthropic-version": API_VERSION}
    if api_key:
        headers["x-api-key"] = api_key
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(
        base_url=url, headers=headers, limits=limits, timeout=120
    ) as client:
        return [await run_phase(client, bodies, concurrency) for bodies in phases]


def pct(values: list[float], p: float) -> float:
    value = percentile(sorted(values), p)
    assert value is not None
    return value


def latency_row(label: str, phase: Phase) -> str:
    return (
        f"  {label:<28}{len(phase.results):>6}{phase.ok:>6}"
        f"{pct(phase.latencies, 50):>9.1f}{pct(phase.latencies, 95):>9.1f}"
        f"{phase.throughput:>9.1f}"
    )


def overhead_rows(label: str, direct: Phase, miss: Phase) -> list[str]:
    per_request = [r.latency_ms - r.upstream_ms for r in miss.results if r.upstream_ms is not None]
    gap50 = pct(miss.latencies, 50) - pct(direct.latencies, 50)
    gap95 = pct(miss.latencies, 95) - pct(direct.latencies, 95)
    return [
        f"  {label + ', per request (a)':<40}{pct(per_request, 50):>9.1f}"
        f"{pct(per_request, 95):>9.1f}",
        f"  {label + ', percentile gap (b)':<40}{gap50:>9.1f}{gap95:>9.1f}",
    ]


def failure_row(label: str, phase: Phase) -> str:
    total = len(phase.results)
    success = f"{phase.ok}/{total} ({100 * phase.ok / total:.1f}%)"
    retries = sum(r.retries for r in phase.results)
    failed = Counter(r.status for r in phase.results if r.status != 200)
    statuses = ", ".join(f"{count} x {status}" for status, count in sorted(failed.items()))
    return (
        f"  {label:<14}{success:<20}{pct(phase.latencies, 50):>9.1f}"
        f"{pct(phase.latencies, 95):>9.1f}{retries:>9}   {statuses or '-'}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--requests", type=int, default=1000, help="requests per phase")
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--latency-ms", type=float, default=100.0, help="fake upstream latency")
    parser.add_argument("--warmup", type=int, default=30, help="unmeasured requests per target")
    parser.add_argument("--fail-529-pct", type=float, default=20.0)
    args = parser.parse_args()
    n, c, n_seq = args.requests, args.concurrency, max(1, args.requests // 5)
    began = time.perf_counter()

    def bodies(tag: str, count: int) -> list[dict]:
        return [request_body(tag, i) for i in range(count)]

    # Windows can hold the SQLite -shm file for a moment after a process exits.
    with tempfile.TemporaryDirectory(
        prefix="llm-gateway-bench-", ignore_cleanup_errors=True
    ) as tmp:
        workdir = Path(tmp)
        db_path = workdir / "gateway.sqlite3"
        store = KeyStore(connect(db_path))
        _, secret = store.create("bench")
        store.db.close()
        fake_args = ["fake-upstream", "--latency-ms", f"{args.latency_ms:g}", "--seed", "1"]
        serve_args = ["serve", "--log-level", "warning"]

        log("no failures")
        with process("fake upstream", fake_args, {}, workdir) as upstream:
            gateway_env = {"GATEWAY_UPSTREAM_URL": upstream, "GATEWAY_DB": str(db_path)}
            with process("gateway", serve_args, gateway_env, workdir) as gateway:
                log(f"  direct, concurrency {c} and 1")
                warm = bodies("warm-d", args.warmup)
                _, direct = asyncio.run(measure(upstream, [warm, bodies("d", n)], c))
                (direct_seq,) = asyncio.run(measure(upstream, [bodies("ds", n_seq)], 1))
                log(f"  gateway miss then hit, concurrency {c} and 1")
                same, same_seq = bodies("g", n), bodies("gs", n_seq)
                _, miss, hit = asyncio.run(
                    measure(gateway, [bodies("warm-g", args.warmup), same, same], c, secret)
                )
                miss_seq, hit_seq = asyncio.run(measure(gateway, [same_seq, same_seq], 1, secret))

        log(f"{args.fail_529_pct:g}% injected 529s")
        failing_args = [*fake_args, "--fail-529-pct", f"{args.fail_529_pct:g}"]
        with process("failing fake upstream", failing_args, {}, workdir) as upstream:
            failures = {}
            for label, retries in [("off", "0"), ("on", "4")]:
                env = {
                    "GATEWAY_UPSTREAM_URL": upstream,
                    "GATEWAY_DB": str(db_path),
                    "GATEWAY_CACHE_TTL": "0",
                    "GATEWAY_MAX_RETRIES": retries,
                }
                with process(f"gateway, retries {label}", serve_args, env, workdir) as gateway:
                    log(f"  retries {label}")
                    phases = [bodies(f"warm-{label}", args.warmup), bodies(f"f-{label}", n)]
                    _, failures[label] = asyncio.run(measure(gateway, phases, c, secret))

    for phase in (miss, miss_seq):
        assert all(r.cache == "miss" for r in phase.results), "miss phase had a non-miss"
    for phase in (hit, hit_seq):
        assert all(r.cache == "hit" for r in phase.results), "hit phase had a non-hit"

    print("llm-gateway benchmark")
    machine = f"{platform.platform()}, Python {platform.python_version()}"
    print(f"machine: {machine}, {os.cpu_count()} logical CPUs")
    print(f"setup: fake upstream latency {args.latency_ms:g} ms (no jitter)")
    print(f"       {n} requests per phase at concurrency {c}, {n_seq} per phase at concurrency 1")
    print(f"       {args.warmup} unmeasured warm-up requests per target")
    print("       load generator, gateway and fake upstream run as separate processes here")
    print()
    print(f"  {'client-side latency (ms)':<28}{'n':>6}{'ok':>6}{'p50':>9}{'p95':>9}{'req/s':>9}")
    for label, concurrency, phases in [
        ("concurrency", c, (direct, miss, hit)),
        ("concurrency", 1, (direct_seq, miss_seq, hit_seq)),
    ]:
        print(f"  {label} {concurrency}")
        print(latency_row("direct to fake upstream", phases[0]))
        print(latency_row("gateway, cache miss", phases[1]))
        print(latency_row("gateway, cache hit", phases[2]))
    print()
    print(f"  {'added by the gateway on a cache miss (ms)':<40}{'p50':>9}{'p95':>9}")
    for row in overhead_rows(f"concurrency {c}", direct, miss):
        print(row)
    for row in overhead_rows("concurrency 1", direct_seq, miss_seq):
        print(row)
    print("  (a) client latency minus the gateway's own upstream wait (x-gateway-upstream-ms);")
    print("      includes the load generator's send/receive time, so it overstates the cost")
    print("  (b) gateway cache-miss percentile minus direct percentile")
    print()
    print(f"  {args.fail_529_pct:g}% injected 529s, {n} requests each, concurrency {c}, cache off")
    print(f"  {'gateway':<14}{'success':<20}{'p50 ms':>9}{'p95 ms':>9}{'retries':>9}   failed")
    print(failure_row("retries off", failures["off"]))
    print(failure_row("retries on", failures["on"]))
    print("  retries on: up to 4 per request, full jitter from a 0.5 s base, 8 s cap, 30 s total")
    print()
    print(f"total run time {time.perf_counter() - began:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
