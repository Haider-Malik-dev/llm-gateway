"""The database file is locked, for example by a backup, while requests come in."""

import sqlite3
from contextlib import closing

import pytest
from fakes import REQUEST, MakeGateway, ScriptedUpstream, message, ok, sse

from llmgateway import app


@pytest.mark.parametrize("stream", [False, True])
async def test_a_paid_answer_reaches_the_client_and_is_counted_later(
    make_gateway: MakeGateway, monkeypatch: pytest.MonkeyPatch, stream: bool
):
    monkeypatch.setattr(app, "WRITE_PAUSE_S", 0.0)
    gw = make_gateway(ScriptedUpstream(*([sse()] if stream else [])).transport)
    gw.gateway.db.execute("PRAGMA busy_timeout=20")
    body = {**REQUEST, "stream": stream}

    with closing(sqlite3.connect(gw.gateway.settings.db_path)) as other:
        other.execute("BEGIN IMMEDIATE")
        response = await gw.post(body)
    assert response.status_code == 200
    assert "Paris" in response.text
    assert gw.gateway.log.recent() == []

    assert (await gw.post({**body, "max_tokens": 65})).status_code == 200
    assert [entry.status for entry in gw.gateway.log.recent()] == [200, 200]
    assert gw.gateway.keys.usage_today(gw.key.id) == ((24, 8) if stream else (24, 10))


async def test_a_locked_database_is_not_tried_for_every_request(make_gateway: MakeGateway):
    gw = make_gateway(ScriptedUpstream().transport)
    gw.gateway.db.execute("PRAGMA busy_timeout=20")
    attempts = []
    gw.gateway.log.record = lambda entry: attempts.append(entry)

    with closing(sqlite3.connect(gw.gateway.settings.db_path)) as other:
        other.execute("BEGIN IMMEDIATE")
        for _ in range(3):
            assert (await gw.post(REQUEST)).status_code == 200
    assert attempts == []

    await gw.gateway.aclose()  # stopping the gateway writes what is left
    assert len(attempts) == 3


async def test_a_row_that_does_not_fit_does_not_hold_up_the_others(make_gateway: MakeGateway):
    odd = ok(message(output_tokens=2**70))
    gw = make_gateway(ScriptedUpstream(odd, ok()).transport)
    assert (await gw.post(REQUEST)).status_code == 200
    assert (await gw.post({**REQUEST, "max_tokens": 65})).status_code == 200
    assert [entry.output_tokens for entry in gw.gateway.log.recent()] == [5]


async def test_a_lock_while_old_rows_are_deleted_does_not_log_a_request_twice(
    make_gateway: MakeGateway, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(app, "WRITE_PAUSE_S", 0.0)
    monkeypatch.setattr("llmgateway.requestlog.PURGE_EVERY", 1)
    gw = make_gateway(ScriptedUpstream().transport, log_days=30)
    log, purge = gw.gateway.log, gw.gateway.log.purge_old
    errors = [sqlite3.OperationalError("database is locked")]

    def locked_once() -> int:
        if errors:
            raise errors.pop()
        return purge()

    monkeypatch.setattr(log, "purge_old", locked_once)
    assert (await gw.post(REQUEST)).status_code == 200
    assert (await gw.post({**REQUEST, "max_tokens": 65})).status_code == 200
    assert len(log.recent()) == 2
