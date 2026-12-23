from datetime import UTC, datetime
from pathlib import Path

import pytest

from llmgateway.db import connect
from llmgateway.keys import KEY_PREFIX, KeyStore, hash_secret


class Clock:
    def __init__(self, when: datetime) -> None:
        self.now = when.timestamp()

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock(datetime(2026, 12, 23, 22, 0, tzinfo=UTC))


@pytest.fixture
def store(tmp_path: Path, clock: Clock) -> KeyStore:
    return KeyStore(connect(tmp_path / "keys.sqlite3"), clock=clock)


def test_issued_secret_is_stored_only_as_a_hash(store: KeyStore):
    key, secret = store.create("billing-bot", daily_input_tokens=1000)

    assert secret.startswith(KEY_PREFIX) and len(secret) > 30
    assert key.id.startswith("key_") and key.name == "billing-bot"
    dump = "\n".join(store.db.iterdump())
    assert secret not in dump
    assert hash_secret(secret) in dump


def test_authenticate_and_revoke(store: KeyStore):
    key, secret = store.create("a")
    other, _ = store.create("b")

    assert store.authenticate(secret) == key
    assert store.authenticate(secret + "x") is None
    assert store.revoke(key.id)
    assert store.authenticate(secret) is None
    assert not store.revoke(key.id)  # already revoked
    assert store.get(key.id).revoked_at is not None
    assert [k.id for k in store.list()] == [key.id, other.id]


def test_negative_budgets_are_rejected(store: KeyStore):
    with pytest.raises(ValueError):
        store.create("x", daily_output_tokens=-1)


def test_usage_accumulates_per_day(store: KeyStore, clock: Clock):
    key, _ = store.create("a")
    store.add_usage(key.id, 100, 10)
    store.add_usage(key.id, 50, 5)
    assert store.usage_today(key.id) == (150, 15)

    clock.now += 3 * 3600  # 01:00 UTC the next day
    assert store.usage_today(key.id) == (0, 0)


def test_unlimited_key_is_never_over_budget(store: KeyStore):
    key, _ = store.create("a")
    store.add_usage(key.id, 10**9, 10**9)
    assert store.check_budget(key) is None


def test_output_budget(store: KeyStore):
    key, _ = store.create("a", daily_input_tokens=1000, daily_output_tokens=100)
    store.add_usage(key.id, 10, 99)
    assert store.check_budget(key) is None

    store.add_usage(key.id, 10, 1)
    over = store.check_budget(key)
    assert over is not None
    assert (over.kind, over.limit, over.used) == ("output", 100, 100)
    assert over.resets_at == datetime(2026, 12, 24, tzinfo=UTC)
    assert "has used 100 of its 100 daily output tokens" in over.message(key)
    assert "2026-12-24T00:00:00Z" in over.message(key)


def test_input_budget_is_checked_first(store: KeyStore):
    key, _ = store.create("a", daily_input_tokens=500, daily_output_tokens=10)
    store.add_usage(key.id, 600, 20)
    assert store.check_budget(key).kind == "input"


def test_budget_resets_at_midnight_utc(store: KeyStore, clock: Clock):
    key, _ = store.create("a", daily_output_tokens=10)
    store.add_usage(key.id, 0, 10)
    assert store.check_budget(key) is not None

    clock.now = datetime(2026, 12, 24, 0, 0, 1, tzinfo=UTC).timestamp()
    assert store.check_budget(key) is None


def test_zero_budget_blocks_every_request(store: KeyStore):
    key, _ = store.create("paused", daily_output_tokens=0)
    assert store.check_budget(key) is not None
