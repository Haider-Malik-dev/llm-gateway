# llm-gateway

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

A caching, retrying, budget-enforcing proxy for the Anthropic Messages API.

Once a few internal apps call Claude, the same problems turn up in each of them: every team
writes its own retry loop for 529 overloaded errors, nobody can say which app spent what, one
runaway batch job eats the month's budget, and identical requests (the same nightly report, the
same test fixture) get paid for again and again. `llm-gateway` sits between those apps and
`api.anthropic.com` and handles it in one place. Apps keep using the official SDK; they change
`base_url` and use a key the gateway issued instead of the real Anthropic key.

It is deliberately small: one FastAPI app, one SQLite file, about 2,000 lines of Python in
`src/`. It proxies `POST /v1/messages` with the same request and response shapes, including
streaming, and `POST /v1/messages/count_tokens`. It ships a fake upstream with failure injection, so the tests and the benchmark
below run without an API key.

## What it does

- **Exact-match response cache.** A repeated request is answered from SQLite without calling
  the API, and identical requests that arrive together share one call. Only requests that are safe
  to replay are cached (see "Design notes"); streams are never cached. The TTL is configurable.
- **Retries.** 429, 529, other 5xx and connection errors are retried with exponential backoff
  and full jitter, honouring `retry-after`, with a cap on total retry time. Other 4xx errors
  are never retried.
- **Per-client keys with daily token budgets.** The gateway issues its own keys
  (`gw-...`), each with an optional daily input and output token budget. Over budget, a client
  gets a 429 whose body says which budget, how much was used and when it resets.
- **Streaming passthrough.** Server-sent events are relayed as they arrive, and token usage is
  read from the `message_start` and `message_delta` events on the way past.
- **Request log and stats.** Every request gets a row in SQLite: client, model, latency,
  status, retries, cache hit, input and output tokens, estimated cost. `GET /stats` summarises
  a time window.
- **Fake upstream.** `llm-gateway fake-upstream` speaks enough of the Messages API for the SDK,
  with configurable latency and a percentage of 529s and 429s (with `retry-after`).

## How it works

```mermaid
flowchart LR
    A["internal app<br/>Anthropic SDK, base_url = gateway"] -->|"POST /v1/messages<br/>x-api-key: gw-..."| K
    subgraph gateway [llm-gateway]
        K["keys.py<br/>authenticate, budget check"] --> C{"cache.py<br/>cacheable? stored?"}
        C -->|miss or bypass| T["retry.py<br/>backoff, full jitter,<br/>retry-after, time cap"]
        T --> U["usage.py<br/>tokens from JSON or SSE"]
        C -->|hit| L
        U --> L["requestlog.py<br/>one row per request"]
    end
    T -->|"x-api-key: real key"| API["api.anthropic.com<br/>or the fake upstream"]
    L --> DB[("gateway.sqlite3<br/>cache, keys, usage, log")]
```

| Module | Responsibility |
| --- | --- |
| `app.py` | The FastAPI app and the request flow below; Anthropic-shaped error bodies for everything |
| `retry.py` | Sends one request upstream with backoff, full jitter, `retry-after` and the total time cap |
| `cache.py` | Which requests may be cached, request normalisation, the cache key, the SQLite store |
| `keys.py` | Issuing, hashing and revoking client keys; daily usage per key; the budget check |
| `usage.py` | Token counts from a response or an SSE stream; cost estimate from the price table |
| `requestlog.py` | The request log table and the `/stats` summary |
| `config.py` | Settings from environment variables, and the price table |
| `fake_upstream.py` | The fake Messages API used by tests and the benchmark |
| `cli.py` | `serve`, `fake-upstream` and `keys create / set-budget / list / revoke` |
| `scripts/bench.py` | The load generator used for the numbers in "Benchmark" |

One `POST /v1/messages` goes through these steps:

1. **Authenticate.** The client key comes from `x-api-key` (what the SDK sends) or
   `Authorization: Bearer`. Keys are stored as SHA-256 hashes. Missing, unknown or revoked
   keys get a 401.
2. **Parse.** The body must be a JSON object, or the client gets a 400. The gateway does not
   validate the Messages schema itself; the API does, and its 400 is relayed.
3. **Budget.** If the key has already used its daily input or output budget, the client gets a
   429 and nothing is sent upstream.
4. **Cache.** If the request is cacheable and a live entry exists, the stored response is
   returned with `x-gateway-cache: hit`. If the same request is upstream at that moment, this one
   waits for its answer instead of paying for a second one.
5. **Upstream.** The original request bytes and query string go upstream with the client's
   `anthropic-version` and `anthropic-beta` headers and the gateway's own key (`GATEWAY_UPSTREAM_API_KEY`). No
   other client header is forwarded. Retries happen here.
6. **Respond.** A JSON response is relayed with its status code; a stream is passed through
   chunk by chunk. A complete answer to a cacheable request is stored.
7. **Record.** One row goes into the request log, and the tokens the upstream actually spent
   are added to the key's usage for the day.

`POST /v1/messages/count_tokens` goes the same way with fewer steps: the key is checked, the
request is sent with retries, and the count comes back. Counting is free, so it works for a client
that is over budget, and it is not cached or logged.

The gateway adds three headers to every proxied response and passes through `request-id`,
`retry-after`, `retry-after-ms`, `x-should-retry` and the `anthropic-ratelimit-*` headers:

| Header | Value |
| --- | --- |
| `x-gateway-cache` | Not on token counts. `hit`, `miss` (cacheable, not stored yet) or `bypass` (not cacheable) |
| `x-gateway-retries` | How many times the gateway retried this request |
| `x-gateway-upstream-ms` | Time from the first upstream attempt to the final response, including waits between attempts |

## Usage

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### Try it without an API key

Run the fake upstream, issue a key, and point the gateway at the fake:

```bash
llm-gateway fake-upstream --port 9000 --latency-ms 200 &
KEY=$(llm-gateway keys create billing-bot --daily-output 200000)
GATEWAY_UPSTREAM_URL=http://127.0.0.1:9000 llm-gateway serve --port 8000 &
```

`keys create` prints the secret on stdout and a description on stderr:

```text
Created key_6a84dd65 (billing-bot): daily input unlimited, daily output 200,000. The secret is shown only once.
```

The same request twice (response headers trimmed to the gateway's own):

```text
$ curl -s -i localhost:8000/v1/messages -H "x-api-key: $KEY" -H "anthropic-version: 2023-06-01" \
    -H "content-type: application/json" \
    -d '{"model": "claude-opus-5-5", "max_tokens": 256, "messages": [{"role": "user", "content": "Summarise ticket 4521."}]}'
HTTP/1.1 200 OK
x-gateway-retries: 0
x-gateway-upstream-ms: 295.4
x-gateway-cache: miss

{"id":"msg_fake_899fba198c94d0af93a9","type":"message","role":"assistant","model":"claude-opus-5-5","content":[{"type":"text","text":"Retry cache check limit client value error queue."}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":16,"output_tokens":8}}

$ curl ... (same request)
HTTP/1.1 200 OK
x-gateway-cache: hit
```

The fake upstream's replies are words picked deterministically from the prompt; they only
need to have the right shape.

### Against the real API

```bash
cp .env.example .env                 # set GATEWAY_UPSTREAM_API_KEY, the gateway's own key
llm-gateway keys create billing-bot --daily-input 2000000 --daily-output 200000
llm-gateway serve                    # http://127.0.0.1:8000
```

`serve` reads `.env` from the working directory, and stops with a message when the key for the real
API is missing or the upstream URL is not one. The real key never leaves the gateway; each
app gets its own `gw-...` key.

### The Anthropic SDK through the gateway

Change `base_url` and the key; nothing else:

```python
import anthropic

client = anthropic.Anthropic(
    base_url="http://localhost:8000",
    api_key="gw-...",  # issued by `llm-gateway keys create`, not an Anthropic key
)

message = client.messages.create(
    model="claude-opus-5-5",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Summarise ticket 4521."}],
)
print(message.content[0].text)

with client.messages.stream(
    model="claude-opus-5-5",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Draft a reply to ticket 4522."}],
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
```

Apps that build the client with no arguments can be switched with environment variables
alone: `ANTHROPIC_BASE_URL=http://localhost:8000` and `ANTHROPIC_API_KEY=gw-...`.

The gateway's headers are available through the SDK's raw response:

```python
raw = client.messages.with_raw_response.create(...)
print(raw.headers["x-gateway-cache"], raw.parse().content[0].text)
```

Beta features work too, because `anthropic-beta` is forwarded (and is part of the cache key).
For example, server-side refusal fallbacks:

```python
message = client.beta.messages.create(
    model="claude-opus-5-5",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Summarise ticket 4523."}],
    betas=["server-side-fallback-2026-07-01"],
    fallbacks="default",
)
```

These calls were run through the gateway against the fake upstream, and
`tests/test_end_to_end.py` runs the SDK against a gateway and a fake upstream listening on real
ports.

### Budgets

Over budget, the client gets a 429 with the error type the SDK maps to `RateLimitError`,
`retry-after` set to the seconds until midnight UTC, and `x-should-retry: false`, because
retrying before the reset cannot work. From a key with a 20-token daily output budget, after
three requests:

```json
{
  "type": "error",
  "error": {
    "type": "rate_limit_error",
    "message": "API key 'billing-bot' (key_90f18f1b) has used 44 of its 20 daily output tokens. The budget resets at 2026-12-24T00:00:00Z (midnight UTC).",
    "budget": {
      "key_id": "key_90f18f1b",
      "kind": "output",
      "limit": 20,
      "used": 44,
      "resets_at": "2026-12-24T00:00:00Z"
    }
  }
}
```

44 of 20 is not a typo. The budget is checked before a request is sent, and the output size is
not known until the answer arrives, so the request that crosses the limit is allowed to finish
(here the third, which used 27 tokens after the first two used 17).

### Keys

```text
$ llm-gateway keys list
id            name                 input today / budget         output today / budget        status
key_6a84dd65  billing-bot          66 / unlimited               64 / 200,000                 active

$ llm-gateway keys set-budget key_6a84dd65 --daily-output 300000
key_6a84dd65 (billing-bot): daily input unlimited, daily output 300,000.

$ llm-gateway keys revoke key_6a84dd65
```

`set-budget` changes only the budgets it is given (`unlimited` removes one). The app keeps its
key and the running gateway uses the new budget from the next request, so a client that ran out
at noon can go on without a redeploy.

The `keys` commands work on the database file directly (`--db`, or `GATEWAY_DB`), so they need
to run where that file is. Only `keys create` makes a new file; the others stop when there is none,
so a mistyped path doesn't look like a gateway without keys. A revoked key is rejected on its next
request.

### Stats

`GET /stats?hours=24` (default 24). Set `GATEWAY_ADMIN_TOKEN` to require it as a bearer token.
After the requests above (trimmed; `by_model` has the same fields as `by_client`):

```json
{
    "window_hours": 24.0,
    "since": "2026-12-22T17:15:45Z",
    "requests": 5,
    "ok": 5,
    "errors": 0,
    "by_status": {"200": 5},
    "cache_hits": 1,
    "cache_hit_rate": 0.2,
    "retries": 0,
    "retried_requests": 0,
    "input_tokens": 82,
    "output_tokens": 72,
    "estimated_cost_usd": 0.001544,
    "unpriced_requests": 0,
    "latency_ms": {"p50": 214.343, "p95": 297.429},
    "latency_ms_cache_miss": {"p50": 214.343, "p95": 297.429},
    "latency_ms_cache_hit": {"p50": 0.585, "p95": 0.585},
    "by_client": [
        {"client": "billing-bot", "requests": 5, "errors": 0, "cache_hits": 1,
         "input_tokens": 82, "output_tokens": 72, "estimated_cost_usd": 0.001544}
    ]
}
```

Token totals in the log include responses served from the cache, at zero cost, which is why
they are higher than the key's usage in `keys list`: cache hits do not count against budgets.
`unpriced_requests` counts successful requests for a model missing from the price table.
`errors` also counts streams that failed after their 200 was sent; `by_status` has the status the
client saw.

### Docker

```bash
docker build -t llm-gateway .
docker run --rm -v gw-data:/data llm-gateway llm-gateway keys create billing-bot
docker run --env-file .env -v gw-data:/data -p 8000:8000 llm-gateway
```

The image keeps the database at `/data/gateway.sqlite3`; mount a volume there so keys, cache
and log survive restarts.

## Configuration

All settings are environment variables (or `.env`). `GATEWAY_UPSTREAM_API_KEY` is the only
one needed against the real API.

The gateway reads no `ANTHROPIC_*` variables. Those configure SDK clients, and a client set up
with `ANTHROPIC_BASE_URL=http://localhost:8000` and `ANTHROPIC_API_KEY=gw-...` in the same shell
or `.env` would otherwise point the gateway at itself and hand it a gateway key as its upstream
key. `test_sdk_client_variables_are_ignored` checks this.

| Variable | Default | Meaning |
| --- | --- | --- |
| `GATEWAY_UPSTREAM_API_KEY` | unset | The real Anthropic key the gateway sends upstream. Clients never see it |
| `GATEWAY_UPSTREAM_URL` | `https://api.anthropic.com` | Where requests go; the fake upstream in tests |
| `GATEWAY_UPSTREAM_TIMEOUT` | `600` | Seconds per upstream attempt (connect timeout is 10) |
| `GATEWAY_DB` | `gateway.sqlite3` | The SQLite file for cache, keys, usage and log |
| `GATEWAY_CACHE_TTL` | `3600` | Seconds a cached response stays valid; `0` turns the cache off |
| `GATEWAY_CACHE_SHARED` | `false` | `true` lets all client keys share cache entries |
| `GATEWAY_MAX_RETRIES` | `4` | Retries per request; `0` turns retries off |
| `GATEWAY_RETRY_BASE_DELAY` | `0.5` | Seconds; the n-th retry waits up to `base * 2^n` |
| `GATEWAY_RETRY_MAX_DELAY` | `8` | Seconds; cap on a single backoff wait |
| `GATEWAY_RETRY_TOTAL_TIMEOUT` | `30` | Seconds; cap on all retrying for one request, from the first attempt |
| `GATEWAY_LOG_DAYS` | `0` | Days a request stays in the log; `0` keeps every row |
| `GATEWAY_ADMIN_TOKEN` | unset | Bearer token required by `GET /stats`; unset means open |
| `GATEWAY_PRICES` | built in | JSON `{"model": [input, output]}` in USD per 1M tokens, merged over the built-in table |

The built-in price table in `config.py` has the
[list prices](https://platform.claude.com/docs/en/about-claude/pricing) of 30 December 2026 for
every model that page did not mark as retired, for example `claude-opus-5-6` ($4 / $20),
`claude-sonnet-5-6` ($2 / $10) and `claude-haiku-5-5` ($0.10 / $0.50, and five times that when
the prompt is over 100,000 tokens) per 1M input / output tokens. Prompt cache writes cost 1.25x
the input rate, or 2x with a one-hour lifetime. Cache reads cost 0.1x, or 0.05x on Opus and
Sonnet 5.5 and 5.6, or 0.025x on Fable and Mythos 5.1 and 5.2. A model added through
`GATEWAY_PRICES` gets its read rate from `CACHE_READ_MULTIPLIERS` in `config.py`, and 0.1x if it
is not listed there. A dated id such as `claude-haiku-4-5-20251001` uses the price of the short
name unless it has its own.

`llm-gateway serve` takes `--host` (default `127.0.0.1`), `--port` (8000), `--workers`,
`--access-log` and `--log-level`. `llm-gateway fake-upstream --help` lists the failure
injection options.

## Benchmark

`scripts/bench.py` starts the fake upstream and the gateway as separate processes, then drives
them with an asyncio + httpx load generator: first straight at the fake upstream, then the
same kind of load through the gateway. Each "concurrency 10" phase runs 10 workers that send
their next request as soon as the previous one returns.

Setup for the run below, all on one machine:

- Laptop: Intel Core i5-4300M (2 cores, 4 threads, 2.60 GHz), 11.9 GB RAM visible to Windows,
  no GPU, Windows 10, Python 3.13.7, one gateway worker.
- Fake upstream latency 100 ms, no jitter.
- 1000 requests per phase at concurrency 10, and 200 per phase at concurrency 1. 30 warm-up
  requests per target, not measured.
- Phases: direct to the fake upstream; through the gateway with 1000 unique requests (all cache
  misses); the same 1000 requests again (all cache hits); the same three at concurrency 1.
  Then a fake upstream that answers 20% of requests with 529, behind a gateway with retries off
  and then one with retries on (default settings), cache off.
- The machine was not idle. A browser and other projects' test suites were running; total CPU
  load read 82% in the samples taken just before the run.

```text
$ python scripts/bench.py
llm-gateway benchmark
machine: Windows-10-10.0.19045-SP0, Python 3.13.7, 4 logical CPUs
setup: fake upstream latency 100 ms (no jitter)
       1000 requests per phase at concurrency 10, 200 per phase at concurrency 1
       30 unmeasured warm-up requests per target
       load generator, gateway and fake upstream run as separate processes here

  client-side latency (ms)         n    ok      p50      p95    req/s
  concurrency 10
  direct to fake upstream       1000  1000    118.8    142.7     81.6
  gateway, cache miss           1000  1000    127.5    147.1     77.3
  gateway, cache hit            1000  1000     24.8     37.0    184.7
  concurrency 1
  direct to fake upstream        200   200    115.8    123.0      8.6
  gateway, cache miss            200   200    117.5    128.3      8.4
  gateway, cache hit             200   200      5.1      7.5    183.1

  added by the gateway on a cache miss (ms)      p50      p95
  concurrency 10, per request (a)               9.9     20.1
  concurrency 10, percentile gap (b)            8.6      4.4
  concurrency 1, per request (a)                5.6      7.5
  concurrency 1, percentile gap (b)             1.7      5.3
  (a) client latency minus the gateway's own upstream wait (x-gateway-upstream-ms);
      includes the load generator's send/receive time, so it overstates the cost
  (b) gateway cache-miss percentile minus direct percentile

  20% injected 529s, 1000 requests each, concurrency 10, cache off
  gateway       success                p50 ms   p95 ms  retries   failed
  retries off   815/1000 (81.5%)        122.4    147.8        0   185 x 529
  retries on    1000/1000 (100.0%)      124.2    611.9      250   -
  retries on: up to 4 per request, full jitter from a 0.5 s base, 8 s cap, 30 s total

total run time 141 s
```

How to read it:

- **Cache miss.** The fake upstream's 100 ms sleep shows up as 118.8 ms (concurrency 10) and
  115.8 ms (concurrency 1) at p50 even when called directly, so everything above 100 ms there
  is the test setup itself: two Python processes, HTTP and Windows timers. There are two ways
  of measuring what the gateway adds: (a) per request, subtracting the time the gateway itself
  spent waiting on the upstream, and (b) the difference between the gateway and direct
  percentiles. (b) is noisy because the two phases ran at different moments on a busy machine
  (at concurrency 10 its p95 gap is smaller than its p50 gap), so (a) is the better number:
  p50 9.9 ms and p95 20.1 ms at concurrency 10, p50 5.6 ms and p95 7.5 ms one request at a
  time. That includes authentication, the budget check, the cache lookup, a second HTTP hop
  and the SQLite writes for the cache, the log and the key's usage.
- **Cache hit.** One request at a time, a hit took 5.1 ms at p50. Hit throughput was the same
  at concurrency 10 and 1 (184.7 and 183.1 req/s), which suggests the single gateway worker was
  CPU-bound at that rate, sharing two cores with the load generator; the higher hit latency at
  concurrency 10 would then be queueing.
- **529s.** With retries off, 185 of 1000 requests failed, close to the 20% injected. With
  retries on, all 1000 succeeded, with 250 retries in total. That is what a 20% independent
  failure rate predicts: 0.2 + 0.04 + 0.008 + 0.0016 = 0.2496 retries per request.
  The cost is in the tail: p95 went from 147.8 ms to 611.9 ms, because a retried request waits
  a random backoff of up to 0.5 s, then up to 1 s, and so on. Retries make failures rarer,
  not impossible: in an earlier 500-request run of the same load, before the script gained the
  concurrency-1 phases, 499 of 500 succeeded with retries on.

None of this includes network latency to the API or the model's generation time; the
overheads above come on top of those. The numbers are from the fake upstream on an old, busy
laptop. Run `python scripts/bench.py` on your own hardware before relying on them (`--requests`,
`--concurrency`, `--latency-ms` and `--fail-529-pct` change the setup).

## Design notes

**Cache only what is safe to replay.** No current Claude model is deterministic, so a cache hit
always returns an earlier sample. That is fine for a plain request repeated verbatim, which is
the case worth caching (fixtures, scheduled reports, retried jobs). It is not fine when the
answer should differ, so these bypass the cache: `stream: true`; a client opt-out
(`x-gateway-cache: bypass`, or `cache-control: no-cache` / `no-store`); `temperature` other
than 0; `top_p` or `top_k`; server tools (web search, web fetch, code execution, MCP toolsets);
`mcp_servers` or `container`; an image or document given as a URL, because what the URL serves can
change. Only complete answers are stored (`stop_reason` of `end_turn`,
`stop_sequence` or `tool_use`), so a refusal or a `max_tokens` cut-off is not served back for
an hour.

**The cache key covers everything that changes the answer.** It is a SHA-256 over the
normalised body plus the upstream URL, the query string, `anthropic-version` and the sorted
`anthropic-beta` values. Normalising means key order and whitespace do not matter, `stream: false` equals no
`stream`, and string `content` or `system` equals the single text block it is shorthand for.
By default the key also includes the client key's id, so one app can never be served another
app's answer, which matters when prompts carry customer data. `GATEWAY_CACHE_SHARED=true`
drops that for a higher hit rate.

**Retry what can succeed, and nothing else.** 429, 529, other 5xx and connection failures
(connect errors and timeouts, broken connections) are retried. A read timeout is not: the API
accepted the request and may still be generating, so a retry could pay for the same output
twice. Other 4xx answers are the client's problem and go straight back. When the upstream sends
`retry-after` (or `retry-after-ms`), the gateway waits exactly that instead of its own backoff.
When waiting would go past the total time cap, it stops and returns the last answer, with its
`retry-after`, so the client can decide. An upstream `x-should-retry: false` is respected.

**Full jitter.** The n-th retry waits a uniformly random time between 0 and
`min(8 s, 0.5 s * 2^n)`. When many requests fail at once, as they do when the API is overloaded,
fixed exponential delays bring them back as one synchronised burst; random waits spread them
over the window.

**Do not stack retries.** The SDK retries 429 and 5xx on its own. After the gateway has
retried and given up, it adds `x-should-retry: false`, which the SDK honours, so one call does
not turn into (1 + SDK retries) x (1 + gateway retries) attempts.
`test_sdk_does_not_stack_its_retries_on_the_gateways` checks this. The 504 for a read timeout
carries the header too, so the SDK does not send again what the gateway chose not to. With
`GATEWAY_MAX_RETRIES=0` the upstream's headers pass through unchanged and the SDK's own
retries work as before.

**Streams are retried only before the first byte.** Once part of a stream has reached the
client, a retry would duplicate text. If the upstream connection breaks mid-stream, the gateway
ends the stream with an SSE `error` event, so the SDK raises instead of returning half an
answer as if it were complete. Usage comes from `message_start` (input tokens) and the last
`message_delta` (output tokens); the parser looks only at those and `error` events, and copes
with events split across chunks at any byte. If the client disconnects, the row is logged as
`client_disconnected` and the upstream connection is closed.

**Budgets count what was spent upstream.** Input usage is input tokens plus prompt cache
creation and read tokens, since all three are billed. Cache hits and failed requests cost
nothing and count for nothing. Days are UTC. The check happens before sending because the
output size is unknown until the answer arrives, so a budget can be overshot by the request
that crosses it (the example above) and by requests already in flight.

**One SQLite file, synchronous calls.** Cache, keys, usage and log share one WAL-mode
database. The calls are single-row inserts, upserts and primary-key lookups made directly on
the event loop; the benchmark's per-request overhead includes them. That keeps the code short
and is fine for one process; it is the first thing to change for a busy multi-worker setup.

**A database problem does not cost an answer.** When a write fails because the file is locked (a
backup, another program) or the disk is full, the client still gets its answer: with an error
instead, its SDK would send the request again and pay for it again. The cache entry, the usage and
the log row wait in memory, up to 10,000 of them, and are written once the database takes them, at
the latest when the gateway stops. Until then a budget can be overshot by the requests that wait.

**Errors look like the API's errors.** Everything the gateway itself rejects (bad key, bad
JSON, over budget, unknown path, upstream unreachable as 502, upstream timeout as 504) uses the
Messages API error shape, so SDK clients raise the usual exception types.

## Limitations

- Only `POST /v1/messages` and token counting are proxied. Message Batches, the Files API and the
  Models API are not.
- Budgets are soft limits: the request that crosses a limit finishes, and concurrent requests
  that passed the check before it are not stopped.
- The cache is exact-match only. A hit returns the same sample for the whole TTL. Prompts and
  responses are stored unencrypted in the SQLite file.
- Identical requests that arrive together share one upstream call, but only within one worker
  process, and only if the answer can be stored. After a refusal or an error, the ones that waited
  ask for themselves, so they can take twice as long. Their waiting time counts in
  `latency_ms_cache_hit`.
- When a client disconnects mid-stream, the output tokens generated so far are usually not
  counted: the API reports them in the final `message_delta`, which never arrives. Budgets and
  cost estimates undercount by that much.
- The request log grows without limit unless `GATEWAY_LOG_DAYS` is set. Old rows are deleted at
  startup and every 1,000 requests; the file does not shrink, SQLite fills the space again. `/stats`
  computes percentiles in Python over every row in the window, which gets slow on a large log.
- `/stats` is open unless `GATEWAY_ADMIN_TOKEN` is set. Keys are managed with the CLI on the
  database file; there is no admin API.
- Tested with one worker process. `--workers` exists and SQLite's WAL mode allows several
  processes on one file, but that has not been load-tested, and a SQLite file does not span
  several hosts.
- Cost estimates use list prices from the table. They ignore fast mode, data residency and
  server-tool fees, and a model missing from the table is logged with no cost.
- No TLS. Run it behind a reverse proxy, or on a private network, if clients are not on the
  same host.
- The benchmark uses the fake upstream on one machine, so it measures the gateway's own
  overhead, not behaviour against the real API.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

The tests run offline. Most drive the app in process against a scripted upstream or the fake
upstream; `tests/test_end_to_end.py` runs both on real ports and calls them with the SDK.

## License

MIT
