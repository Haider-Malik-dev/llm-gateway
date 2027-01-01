from pathlib import Path

import pytest
from fakes import REQUEST, MakeGateway, ScriptedUpstream, failure, message, ok

from llmgateway.db import connect
from llmgateway.requestlog import LogEntry, RequestLog, percentile


def test_percentile_is_nearest_rank():
    values = [float(v) for v in range(1, 101)]
    assert percentile(values, 50) == 50
    assert percentile(values, 95) == 95
    assert percentile(values, 100) == 100
    assert percentile([7.0], 95) == 7.0
    assert percentile([], 50) is None


def entry(**overrides) -> LogEntry:
    values = {
        "ts": 9_000.0,
        "key_id": "key_a",
        "client": "app-a",
        "model": "claude-opus-5-5",
        "stream": False,
        "status": 200,
        "latency_ms": 100.0,
        "upstream_ms": 95.0,
        "retries": 0,
        "cache_hit": False,
        "input_tokens": 10,
        "output_tokens": 5,
        "cost_usd": 0.001,
        "error": None,
    }
    values.update(overrides)
    return LogEntry(**values)


def test_stats_summarise_the_window(tmp_path: Path):
    log = RequestLog(connect(tmp_path / "log.sqlite3"), clock=lambda: 10_000.0)
    log.record(entry(ts=1.0))  # older than the window
    log.record(entry(latency_ms=200.0, retries=2))
    log.record(entry(cache_hit=True, latency_ms=2.0, upstream_ms=None, cost_usd=0.0))
    log.record(entry(client="app-b", key_id="key_b", status=529, output_tokens=0, error="x"))
    log.record(entry(model="claude-mystery", cost_usd=None))

    stats = log.stats(hours=1)

    assert stats["requests"] == 4
    assert (stats["ok"], stats["errors"]) == (3, 1)
    assert stats["by_status"] == {"200": 3, "529": 1}
    assert stats["cache_hits"] == 1 and stats["cache_hit_rate"] == 0.25
    assert (stats["retries"], stats["retried_requests"]) == (2, 1)
    assert (stats["input_tokens"], stats["output_tokens"]) == (40, 15)
    assert stats["estimated_cost_usd"] == pytest.approx(0.002)
    assert stats["unpriced_requests"] == 1
    assert stats["latency_ms_cache_hit"] == {"p50": 2.0, "p95": 2.0}
    assert stats["latency_ms_cache_miss"]["p95"] == 200.0
    clients = {row["client"]: row for row in stats["by_client"]}
    assert clients["app-a"]["requests"] == 3 and clients["app-b"]["errors"] == 1
    assert {row["model"] for row in stats["by_model"]} == {"claude-opus-5-5", "claude-mystery"}


def test_a_client_that_leaves_is_not_an_error(tmp_path: Path):
    log = RequestLog(connect(tmp_path / "log.sqlite3"), clock=lambda: 10_000.0)
    log.record(entry(stream=True, error="client_disconnected"))
    log.record(entry(stream=True, error="upstream_stream_broken"))
    stats = log.stats(hours=1)
    assert (stats["ok"], stats["errors"]) == (1, 1)


def test_empty_log(tmp_path: Path):
    stats = RequestLog(connect(tmp_path / "log.sqlite3")).stats()
    assert stats["requests"] == 0 and stats["cache_hit_rate"] == 0.0
    assert stats["latency_ms"] == {"p50": None, "p95": None}


async def test_every_request_gets_a_row(make_gateway: MakeGateway):
    upstream = ScriptedUpstream(
        failure(529),
        ok(message(input_tokens=12, output_tokens=5)),
        failure(400, "invalid_request_error"),
    )
    gw = make_gateway(upstream.transport)

    await gw.post(REQUEST)  # 529 retried, then 200
    await gw.post(REQUEST)  # cache hit
    await gw.post({**REQUEST, "max_tokens": 1})  # upstream 400
    await gw.post(REQUEST, **{"x-api-key": "gw-wrong"})  # rejected locally

    rejected, bad, hit, miss = gw.gateway.log.recent(4)
    assert (miss.status, miss.retries, miss.cache_hit) == (200, 1, False)
    assert (miss.client, miss.key_id, miss.model) == ("test-client", gw.key.id, "claude-opus-5-5")
    assert (miss.input_tokens, miss.output_tokens) == (12, 5)
    assert miss.cost_usd == pytest.approx((12 * 4.00 + 5 * 20.00) / 1_000_000)
    assert miss.upstream_ms is not None and miss.latency_ms >= miss.upstream_ms
    assert (hit.status, hit.cache_hit, hit.cost_usd, hit.upstream_ms) == (200, True, 0.0, None)
    assert (hit.input_tokens, hit.output_tokens) == (12, 5)
    assert (bad.status, bad.error, bad.cost_usd) == (400, "invalid_request_error", 0.0)
    assert (rejected.status, rejected.client, rejected.error) == (401, None, "authentication_error")


async def test_stats_endpoint(make_gateway: MakeGateway):
    gw = make_gateway(ScriptedUpstream(ok(message(input_tokens=100, output_tokens=10))).transport)
    await gw.post(REQUEST)
    await gw.post(REQUEST)

    stats = (await gw.client.get("/stats")).json()

    assert stats["requests"] == 2 and stats["cache_hits"] == 1
    assert stats["input_tokens"] == 200 and stats["output_tokens"] == 20
    assert stats["estimated_cost_usd"] == pytest.approx((100 * 4.00 + 10 * 20.00) / 1_000_000)
    assert stats["by_client"][0]["client"] == "test-client"


async def test_a_dated_model_id_in_the_answer_is_priced(make_gateway: MakeGateway):
    # The API may answer a request for claude-haiku-4-5 with the dated id it resolved to.
    dated = message(model="claude-haiku-4-5-20251001", input_tokens=1000, output_tokens=100)
    gw = make_gateway(ScriptedUpstream(ok(dated)).transport, prices={"claude-haiku-4-5": (1, 5)})

    await gw.post({**REQUEST, "model": "claude-haiku-4-5"})

    row = gw.gateway.log.recent(1)[0]
    assert row.model == "claude-haiku-4-5-20251001"
    assert row.cost_usd == pytest.approx((1000 * 1 + 100 * 5) / 1_000_000)
    assert gw.gateway.log.stats()["unpriced_requests"] == 0


async def test_stats_need_the_admin_token_when_one_is_set(make_gateway: MakeGateway):
    gw = make_gateway(ScriptedUpstream().transport, admin_token="s3cret")

    assert (await gw.client.get("/stats")).status_code == 401
    wrong = await gw.client.get("/stats", headers={"authorization": "Bearer nope"})
    assert wrong.status_code == 401
    right = await gw.client.get("/stats", headers={"authorization": "Bearer s3cret"})
    assert right.status_code == 200


async def test_stats_window_is_validated(make_gateway: MakeGateway):
    gw = make_gateway(ScriptedUpstream().transport)
    response = await gw.client.get("/stats", params={"hours": 0})
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_old_rows_are_deleted_at_startup_and_while_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("llmgateway.requestlog.PURGE_EVERY", 2)
    day = 24 * 3600
    now = 100 * day
    db = connect(tmp_path / "log.sqlite3")
    for age in (8, 6.5, 1):
        RequestLog(db, clock=lambda: now).record(entry(ts=now - age * day))
    assert len(RequestLog(db, clock=lambda: now).recent()) == 3  # the default keeps everything

    log = RequestLog(db, clock=lambda: now, keep_days=7)
    assert [e.ts for e in log.recent()] == [now - day, now - 6.5 * day]

    now += day
    log.record(entry(ts=now))
    assert len(log.recent()) == 3
    log.record(entry(ts=now))
    assert [e.ts for e in log.recent()] == [now, now, now - 2 * day]


async def test_the_gateway_uses_the_setting(make_gateway: MakeGateway):
    gw = make_gateway(ScriptedUpstream().transport, log_days=30)
    assert gw.gateway.log.keep_days == 30
