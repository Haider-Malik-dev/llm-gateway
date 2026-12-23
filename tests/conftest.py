import random
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fakes import Harness, MakeGateway

from llmgateway.app import create_app
from llmgateway.config import ENV_NAMES, Settings


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    # Tests never reach the real API and never pick up a developer's local settings.
    names = ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "GATEWAY_PRICES", *ENV_NAMES.values())
    for name in names:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
async def make_gateway(tmp_path: Path) -> AsyncIterator[MakeGateway]:
    """Build a gateway in-process whose upstream is the given httpx transport."""
    opened: list[Harness] = []

    def make(transport: httpx.AsyncBaseTransport, **overrides: Any) -> Harness:
        values: dict[str, Any] = {
            "db_path": tmp_path / "gateway.sqlite3",
            "upstream_url": "http://upstream.test",
            # Real sleeps between retries, but short enough not to slow the suite down.
            "retry_base_delay_s": 0.001,
            "retry_max_delay_s": 0.01,
        }
        values.update(overrides)
        app = create_app(Settings(**values), transport=transport, rng=random.Random(0))
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw")
        harness = Harness(app, client)
        opened.append(harness)
        return harness

    yield make
    for harness in opened:
        await harness.client.aclose()
        await harness.gateway.aclose()
