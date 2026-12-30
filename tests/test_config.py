from pathlib import Path

import pytest

from llmgateway.config import DEFAULT_PRICES, Settings, parse_prices


def test_defaults():
    settings = Settings.from_env()
    assert settings.upstream_url == "https://api.anthropic.com"
    assert settings.upstream_api_key is None
    assert settings.db_path == Path("gateway.sqlite3")
    assert settings.cache_ttl_s == 3600
    assert settings.max_retries == 4
    assert settings.prices == DEFAULT_PRICES


def test_env_overrides(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GATEWAY_UPSTREAM_URL", "http://localhost:9000/")
    monkeypatch.setenv("GATEWAY_UPSTREAM_API_KEY", "sk-test")
    monkeypatch.setenv("GATEWAY_CACHE_TTL", "0")
    monkeypatch.setenv("GATEWAY_CACHE_SHARED", "true")
    monkeypatch.setenv("GATEWAY_MAX_RETRIES", "0")
    monkeypatch.setenv("GATEWAY_RETRY_TOTAL_TIMEOUT", "2.5")
    monkeypatch.setenv("GATEWAY_PRICES", '{"claude-opus-5": [4.5, 22.5], "my-model": [1, 2]}')

    settings = Settings.from_env()

    assert settings.upstream_url == "http://localhost:9000"
    assert settings.upstream_api_key == "sk-test"
    assert settings.cache_ttl_s == 0
    assert settings.cache_shared is True
    assert settings.max_retries == 0
    assert settings.retry_total_timeout_s == 2.5
    assert settings.prices["claude-opus-5"] == (4.5, 22.5)
    assert settings.prices["my-model"] == (1.0, 2.0)
    assert settings.prices["claude-opus-5-5"] == DEFAULT_PRICES["claude-opus-5-5"]


def test_sdk_client_variables_are_ignored(monkeypatch: pytest.MonkeyPatch):
    # The variables an SDK client reads must never become the gateway's upstream or its key.
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://localhost:8000")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "gw-client-key")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "client-token")

    settings = Settings.from_env()

    assert settings.upstream_url == "https://api.anthropic.com"
    assert settings.upstream_api_key is None


def test_empty_env_value_means_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GATEWAY_MAX_RETRIES", "")
    assert Settings.from_env().max_retries == 4


def test_invalid_values_are_rejected(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GATEWAY_MAX_RETRIES", "-1")
    with pytest.raises(ValueError, match="GATEWAY_MAX_RETRIES"):
        Settings.from_env()


@pytest.mark.parametrize("url", ["api.anthropic.com", "localhost:9000", "http://", "ftp://x.test"])
def test_an_upstream_url_that_cannot_work_is_rejected(monkeypatch: pytest.MonkeyPatch, url: str):
    monkeypatch.setenv("GATEWAY_UPSTREAM_URL", url)
    with pytest.raises(ValueError, match=r"GATEWAY_UPSTREAM_URL=.*: must start with http://"):
        Settings.from_env()


@pytest.mark.parametrize(
    "raw",
    ["not json", "[1, 2]", '{"m": [1]}', '{"m": [1, -2]}', '{"m": ["1", 2]}', '{"m": [true, 1]}'],
)
def test_bad_prices(raw: str):
    with pytest.raises(ValueError, match="GATEWAY_PRICES"):
        parse_prices(raw)
