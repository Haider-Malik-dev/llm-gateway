import pytest

from llmgateway.config import ENV_NAMES


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    # Tests never reach the real API and never pick up a developer's local settings.
    names = ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "GATEWAY_PRICES", *ENV_NAMES.values())
    for name in names:
        monkeypatch.delenv(name, raising=False)
