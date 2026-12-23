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


def test_cache_reads_and_writes_are_priced_off_the_input_rate():
    usage = Usage(cache_creation_input_tokens=1_000_000, cache_read_input_tokens=1_000_000)
    # Opus 5.5 input is $4/MTok: writes at 1.25x, reads at 0.1x.
    assert estimate_cost(DEFAULT_PRICES, "claude-opus-5-5", usage) == pytest.approx(5.0 + 0.4)
