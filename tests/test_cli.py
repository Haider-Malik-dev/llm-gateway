import os
import subprocess
import sys
from pathlib import Path

import pytest

from llmgateway.cli import main
from llmgateway.db import connect
from llmgateway.keys import KeyStore


def test_keys_create_list_revoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    db = str(tmp_path / "gw.sqlite3")

    assert main(["keys", "--db", db, "create", "billing-bot", "--daily-output", "200000"]) == 0
    created = capsys.readouterr()
    secret = created.out.strip()
    assert secret.startswith("gw-")
    assert "daily input unlimited, daily output 200,000" in created.err

    store = KeyStore(connect(db))
    key = store.authenticate(secret)
    assert key is not None and key.daily_output_tokens == 200_000
    store.add_usage(key.id, 1234, 567)

    assert main(["keys", "--db", db, "list"]) == 0
    listing = capsys.readouterr().out
    assert "billing-bot" in listing and "1,234 / unlimited" in listing
    assert "567 / 200,000" in listing and "active" in listing

    assert main(["keys", "--db", db, "revoke", key.id]) == 0
    assert store.authenticate(secret) is None
    assert main(["keys", "--db", db, "revoke", key.id]) == 1


def test_keys_set_budget(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    db = str(tmp_path / "gw.sqlite3")
    store = KeyStore(connect(db))
    key, secret = store.create("billing-bot", daily_input_tokens=1000, daily_output_tokens=500)

    def set_budget(*args: str) -> int:
        return main(["keys", "--db", db, "set-budget", *args])

    assert set_budget(key.id, "--daily-output", "800") == 0
    assert "(billing-bot): daily input 1,000, daily output 800." in capsys.readouterr().out
    assert set_budget(key.id, "--daily-input", "unlimited") == 0
    changed = store.authenticate(secret)  # the secret is still the same
    assert (changed.daily_input_tokens, changed.daily_output_tokens) == (None, 800)

    assert set_budget(key.id) == 2  # nothing to change
    assert set_budget(key.id, "--daily-output", "-1") == 2
    assert set_budget("key_missing", "--daily-output", "1") == 1
    store.revoke(key.id)
    assert set_budget(key.id, "--daily-output", "1") == 1
    assert store.get(key.id).daily_output_tokens == 800


def test_keys_use_gateway_db_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    db = tmp_path / "from-env.sqlite3"
    monkeypatch.setenv("GATEWAY_DB", str(db))

    assert main(["keys", "create", "app"]) == 0
    assert KeyStore(connect(db)).list()[0].name == "app"


def test_dotenv_is_read_from_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    (tmp_path / ".env").write_text("GATEWAY_DB=from-dotenv.sqlite3\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    # load_dotenv writes to os.environ; registering the name makes monkeypatch remove it again.
    monkeypatch.setenv("GATEWAY_DB", "")
    monkeypatch.delenv("GATEWAY_DB")

    assert main(["keys", "create", "app"]) == 0
    assert KeyStore(connect(tmp_path / "from-dotenv.sqlite3")).list()[0].name == "app"


@pytest.mark.parametrize("command", [["list"], ["revoke", "key_1"]])
def test_a_wrong_path_is_not_an_empty_list_of_keys(tmp_path: Path, capsys, command: list[str]):
    missing = tmp_path / "typo.sqlite3"
    assert main(["keys", "--db", str(missing), *command]) == 2
    assert f"no database at {missing}" in capsys.readouterr().err
    assert not missing.exists()


def test_a_file_that_is_no_database_is_reported(tmp_path: Path, capsys):
    notes = tmp_path / "notes.txt"
    notes.write_text("Ask billing for the key. " * 50, encoding="utf-8")
    assert main(["keys", "--db", str(notes), "list"]) == 2
    assert f"error: cannot use {notes}: file is not a database" in capsys.readouterr().err


def test_a_dotenv_file_in_utf16_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    (tmp_path / ".env").write_text("GATEWAY_DB=gw.sqlite3\n", encoding="utf-16")
    monkeypatch.chdir(tmp_path)
    assert main(["keys", "list"]) == 2
    assert ".env is not UTF-8 text" in capsys.readouterr().err


def test_negative_budget_is_a_usage_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    code = main(
        ["keys", "--db", str(tmp_path / "gw.sqlite3"), "create", "x", "--daily-input", "-5"]
    )
    assert code == 2
    assert "daily budgets must be >= 0" in capsys.readouterr().err


def test_bad_settings_are_reported(monkeypatch: pytest.MonkeyPatch, capsys):
    monkeypatch.setenv("GATEWAY_CACHE_TTL", "-1")
    monkeypatch.setenv("GATEWAY_MAX_RETRIES", "lots")
    assert main(["serve"]) == 2
    err = capsys.readouterr().err
    # The names the user set, not the names of the fields behind them.
    assert "GATEWAY_CACHE_TTL='-1': Input should be greater than or equal to 0" in err
    assert "GATEWAY_MAX_RETRIES='lots': Input should be a valid integer" in err
    assert "cache_ttl_s" not in err and "pydantic" not in err


def test_serve_needs_the_key_of_the_real_api(monkeypatch: pytest.MonkeyPatch, tmp_path, capsys):
    started = []
    monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: started.append(kwargs["port"]))
    monkeypatch.chdir(tmp_path)  # no .env here

    assert main(["serve"]) == 2
    assert "GATEWAY_UPSTREAM_API_KEY" in capsys.readouterr().err
    monkeypatch.setenv("GATEWAY_UPSTREAM_URL", "http://127.0.0.1:9000")  # the fake needs none
    assert main(["serve", "--port", "1"]) == 0
    monkeypatch.delenv("GATEWAY_UPSTREAM_URL")
    monkeypatch.setenv("GATEWAY_UPSTREAM_API_KEY", "sk-test")
    assert main(["serve", "--port", "2"]) == 0
    assert started == [1, 2]


def test_client_names_that_a_windows_code_page_cannot_hold(tmp_path: Path):
    KeyStore(connect(tmp_path / "gw.sqlite3")).create("\u0639\u0627\u0626\u0634\u06c1")
    KeyStore(connect(tmp_path / "gw.sqlite3")).create("billing-bot")
    done = subprocess.run(
        [sys.executable, "-m", "llmgateway", "keys", "--db", tmp_path / "gw.sqlite3", "list"],
        capture_output=True,
        env={**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"},
    )
    assert done.returncode == 0, done.stderr.decode()
    out = done.stdout.decode("utf-8")
    assert "\u0639\u0627\u0626\u0634\u06c1" in out and "billing-bot" in out
