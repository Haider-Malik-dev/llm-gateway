import pytest
from fakes import sse_bytes, stream_events

from llmgateway.config import DEFAULT_PRICES
from llmgateway.usage import SSEUsageTracker, Usage, estimate_cost


def test_usage_from_a_message():
    usage = Usage.from_message(
        {"usage": {"input_tokens": 10, "output_tokens": 4, "cache_read_input_tokens": 90}}
    )
    assert usage == Usage(input_tokens=10, output_tokens=4, cache_read_input_tokens=90)
    assert usage.total_input_tokens == 100
    assert Usage.from_message(None) == Usage()
    assert Usage.from_message({"usage": {"input_tokens": None}}) == Usage()


def test_stream_usage_comes_from_start_and_delta_events():
    tracker = SSEUsageTracker()
    tracker.feed(sse_bytes(stream_events(input_tokens=30, output_tokens=7)))

    assert tracker.usage.input_tokens == 30
    assert tracker.usage.output_tokens == 7  # cumulative count from message_delta
    assert tracker.model == "claude-opus-5-5"
    assert tracker.stop_reason == "end_turn"
    assert tracker.error_type is None


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_events_split_across_chunks_at_any_byte(newline: str):
    data = sse_bytes(
        stream_events(input_tokens=30, output_tokens=7, cache_read_input_tokens=5), newline
    )
    tracker = SSEUsageTracker()
    for i in range(len(data)):
        tracker.feed(data[i : i + 1])

    assert tracker.usage == Usage(input_tokens=30, output_tokens=7, cache_read_input_tokens=5)


def test_delta_can_update_input_counts():
    events = stream_events(input_tokens=30)
    events[-2]["usage"]["input_tokens"] = 45
    tracker = SSEUsageTracker()
    tracker.feed(sse_bytes(events))
    assert tracker.usage.input_tokens == 45


def test_error_event_is_recorded():
    overloaded = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    events = [*stream_events()[:3], overloaded]
    tracker = SSEUsageTracker()
    tracker.feed(sse_bytes(events))
    assert tracker.error_type == "overloaded_error"
    assert tracker.usage.input_tokens == 12


def test_text_deltas_are_not_parsed():
    tracker = SSEUsageTracker()
    tracker.feed(b"event: content_block_delta\ndata: {not json\n\n")
    tracker.feed(b'data: {"type": "message_delta", "usage": {"output_tokens": 3}}\n\n')
    assert tracker.usage.output_tokens == 3


def test_cost_estimate_uses_the_price_table():
    usage = Usage(input_tokens=1_000_000, output_tokens=100_000)
    assert estimate_cost(DEFAULT_PRICES, "claude-opus-5-5", usage) == pytest.approx(4.0 + 2.0)
    assert estimate_cost(DEFAULT_PRICES, "unknown-model", usage) is None
    assert estimate_cost(DEFAULT_PRICES, None, usage) is None


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        # USD per 1M cache-read tokens, from the list prices at
        # https://platform.claude.com/docs/en/about-claude/pricing
        ("claude-opus-5-5", 0.20),
        ("claude-sonnet-5-5", 0.10),
        ("claude-haiku-5-5", 0.01),
    ],
)
def test_cache_reads_cost_the_list_price_of_the_model(model: str, expected: float):
    usage = Usage(cache_read_input_tokens=1_000_000)
    assert estimate_cost(DEFAULT_PRICES, model, usage) == pytest.approx(expected)


def test_cache_read_discount_of_models_added_by_the_user():
    prices = {"claude-fable-5-2": (8.0, 40.0), "claude-opus-5": (5.0, 25.0)}
    usage = Usage(cache_read_input_tokens=1_000_000)
    assert estimate_cost(prices, "claude-fable-5-2", usage) == pytest.approx(0.20)
    # Not in the discount table, so the usual 0.1x.
    assert estimate_cost(prices, "claude-opus-5", usage) == pytest.approx(0.50)


def test_dated_model_ids_are_priced_by_their_short_name():
    usage = Usage(input_tokens=1_000_000, cache_read_input_tokens=1_000_000)
    prices = {"claude-opus-5-5": (4.0, 20.0), "claude-haiku-4-5": (1.0, 5.0)}
    assert estimate_cost(prices, "claude-haiku-4-5-20251001", usage) == pytest.approx(1.0 + 0.10)
    # The discount on cache reads is looked up by the short name too.
    assert estimate_cost(prices, "claude-opus-5-5-20261001", usage) == pytest.approx(4.0 + 0.20)
    # A price for the exact id wins, and only a date is dropped.
    own = {**prices, "claude-haiku-4-5-20251001": (3.0, 5.0)}
    assert estimate_cost(own, "claude-haiku-4-5-20251001", usage) == pytest.approx(3.0 + 0.30)
    assert estimate_cost(prices, "claude-haiku-4-5-preview", usage) is None


def test_cache_writes_are_priced_by_how_long_they_live():
    usage = Usage.from_message(
        {
            "usage": {
                "input_tokens": 0,
                "cache_creation_input_tokens": 3_000_000,
                "cache_creation": {
                    "ephemeral_5m_input_tokens": 2_000_000,
                    "ephemeral_1h_input_tokens": 1_000_000,
                },
            }
        }
    )
    # The one-hour tokens are part of the total, so they must not be counted twice.
    assert usage.total_input_tokens == 3_000_000
    # Opus 5.5 lists $5 per 1M for five-minute writes and $8 for one-hour writes.
    assert estimate_cost(DEFAULT_PRICES, "claude-opus-5-5", usage) == pytest.approx(2 * 5.0 + 8.0)


def test_cache_writes_without_a_breakdown_are_five_minute_writes():
    for breakdown in ({}, {"cache_creation": None}, {"cache_creation": {}}):
        usage = Usage.from_message(
            {"usage": {"cache_creation_input_tokens": 1_000_000, **breakdown}}
        )
        assert estimate_cost(DEFAULT_PRICES, "claude-opus-5-5", usage) == pytest.approx(5.0)


def test_one_hour_cache_writes_are_read_from_a_stream():
    tracker = SSEUsageTracker()
    tracker.feed(
        b'event: message_start\ndata: {"type": "message_start", "message": {'
        b'"model": "claude-opus-5-5", "usage": {"input_tokens": 1, '
        b'"cache_creation_input_tokens": 10, '
        b'"cache_creation": {"ephemeral_1h_input_tokens": 10}}}}\n\n'
        b'event: message_delta\ndata: {"type": "message_delta", "usage": {"output_tokens": 2}}\n\n'
    )
    assert tracker.usage == Usage(
        input_tokens=1,
        output_tokens=2,
        cache_creation_input_tokens=10,
        cache_creation_1h_input_tokens=10,
    )
