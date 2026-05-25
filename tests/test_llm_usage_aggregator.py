"""Tests for llm_usage_aggregator."""

from __future__ import annotations

import pytest

from llm_usage_aggregator import LLMUsageAggregator, UsageSample

# ---------------------------------------------------------------------------
# UsageSample
# ---------------------------------------------------------------------------


def test_sample_defaults():
    s = UsageSample()
    assert s.input_tokens == 0
    assert s.output_tokens == 0
    assert s.cache_read_tokens == 0
    assert s.cache_write_tokens == 0
    assert s.label is None


def test_sample_total_tokens():
    s = UsageSample(input_tokens=100, output_tokens=50)
    assert s.total_tokens == 150


def test_sample_to_dict():
    s = UsageSample(input_tokens=10, output_tokens=5, label="test")
    d = s.to_dict()
    assert d["input_tokens"] == 10
    assert d["output_tokens"] == 5
    assert d["label"] == "test"


# ---------------------------------------------------------------------------
# Empty aggregator
# ---------------------------------------------------------------------------


def test_empty_totals():
    agg = LLMUsageAggregator()
    assert agg.total_input() == 0
    assert agg.total_output() == 0
    assert agg.total_tokens() == 0
    assert agg.call_count() == 0


def test_empty_cache():
    agg = LLMUsageAggregator()
    assert agg.total_cache_read() == 0
    assert agg.total_cache_write() == 0


def test_empty_averages():
    agg = LLMUsageAggregator()
    assert agg.average_input() == 0.0
    assert agg.average_output() == 0.0
    assert agg.average_total() == 0.0


def test_empty_labels():
    assert LLMUsageAggregator().labels() == []


def test_empty_len():
    assert len(LLMUsageAggregator()) == 0


def test_repr_empty():
    r = repr(LLMUsageAggregator())
    assert "calls=0" in r
    assert "total_tokens=0" in r


# ---------------------------------------------------------------------------
# record()
# ---------------------------------------------------------------------------


def test_record_increments_totals():
    agg = LLMUsageAggregator()
    agg.record(100, 50)
    assert agg.total_input() == 100
    assert agg.total_output() == 50
    assert agg.total_tokens() == 150
    assert agg.call_count() == 1


def test_record_multiple():
    agg = LLMUsageAggregator()
    agg.record(100, 50)
    agg.record(200, 100)
    assert agg.total_input() == 300
    assert agg.total_output() == 150
    assert agg.call_count() == 2


def test_record_cache_tokens():
    agg = LLMUsageAggregator()
    agg.record(512, 128, cache_read=256, cache_write=64)
    assert agg.total_cache_read() == 256
    assert agg.total_cache_write() == 64


def test_record_accumulates_cache():
    agg = LLMUsageAggregator()
    agg.record(100, 50, cache_read=10)
    agg.record(200, 100, cache_read=20)
    assert agg.total_cache_read() == 30


def test_record_len():
    agg = LLMUsageAggregator()
    agg.record(10, 5)
    agg.record(10, 5)
    assert len(agg) == 2


# ---------------------------------------------------------------------------
# record_sample()
# ---------------------------------------------------------------------------


def test_record_sample():
    agg = LLMUsageAggregator()
    s = UsageSample(input_tokens=200, output_tokens=100, label="step1")
    agg.record_sample(s)
    assert agg.total_input() == 200
    assert agg.has_label("step1")


def test_record_sample_deep_copy():
    agg = LLMUsageAggregator()
    s = UsageSample(input_tokens=100, output_tokens=50)
    agg.record_sample(s)
    s.input_tokens = 999
    assert agg.total_input() == 100


# ---------------------------------------------------------------------------
# averages
# ---------------------------------------------------------------------------


def test_average_input():
    agg = LLMUsageAggregator()
    agg.record(100, 50)
    agg.record(200, 50)
    assert agg.average_input() == pytest.approx(150.0)


def test_average_output():
    agg = LLMUsageAggregator()
    agg.record(100, 40)
    agg.record(100, 60)
    assert agg.average_output() == pytest.approx(50.0)


def test_average_total():
    agg = LLMUsageAggregator()
    agg.record(100, 50)   # 150
    agg.record(200, 100)  # 300
    assert agg.average_total() == pytest.approx(225.0)


# ---------------------------------------------------------------------------
# labels
# ---------------------------------------------------------------------------


def test_label_creates_bucket():
    agg = LLMUsageAggregator()
    agg.record(100, 50, label="step1")
    assert agg.has_label("step1")


def test_labels_sorted():
    agg = LLMUsageAggregator()
    agg.record(1, 1, label="z")
    agg.record(1, 1, label="a")
    agg.record(1, 1, label="m")
    assert agg.labels() == ["a", "m", "z"]


def test_label_accumulates():
    agg = LLMUsageAggregator()
    agg.record(100, 50, label="search")
    agg.record(200, 100, label="search")
    lb = agg.by_label("search")
    assert lb["calls"] == 2
    assert lb["input_tokens"] == 300
    assert lb["output_tokens"] == 150


def test_by_label_missing_returns_zeros():
    agg = LLMUsageAggregator()
    lb = agg.by_label("nonexistent")
    assert lb["calls"] == 0
    assert lb["total_tokens"] == 0


def test_no_label_not_in_labels():
    agg = LLMUsageAggregator()
    agg.record(100, 50)  # no label
    assert agg.labels() == []


def test_multiple_labels():
    agg = LLMUsageAggregator()
    agg.record(100, 50, label="a")
    agg.record(200, 100, label="b")
    assert set(agg.labels()) == {"a", "b"}
    assert agg.by_label("a")["input_tokens"] == 100
    assert agg.by_label("b")["input_tokens"] == 200


def test_label_total_tokens_in_dict():
    agg = LLMUsageAggregator()
    agg.record(100, 50, label="x")
    lb = agg.by_label("x")
    assert lb["total_tokens"] == 150


def test_has_label_false():
    agg = LLMUsageAggregator()
    assert agg.has_label("missing") is False


# ---------------------------------------------------------------------------
# summary()
# ---------------------------------------------------------------------------


def test_summary_keys():
    agg = LLMUsageAggregator()
    agg.record(100, 50, label="a")
    s = agg.summary()
    assert "calls" in s
    assert "input_tokens" in s
    assert "output_tokens" in s
    assert "total_tokens" in s
    assert "cache_read_tokens" in s
    assert "cache_write_tokens" in s
    assert "average_input" in s
    assert "average_output" in s
    assert "by_label" in s


def test_summary_by_label():
    agg = LLMUsageAggregator()
    agg.record(100, 50, label="step1")
    s = agg.summary()
    assert "step1" in s["by_label"]


def test_summary_totals():
    agg = LLMUsageAggregator()
    agg.record(100, 50)
    s = agg.summary()
    assert s["total_tokens"] == 150
    assert s["calls"] == 1


# ---------------------------------------------------------------------------
# samples()
# ---------------------------------------------------------------------------


def test_samples_returns_list():
    agg = LLMUsageAggregator()
    agg.record(100, 50)
    agg.record(200, 100)
    assert len(agg.samples()) == 2


def test_samples_are_copies():
    agg = LLMUsageAggregator()
    agg.record(100, 50)
    samples = agg.samples()
    samples[0].input_tokens = 999
    assert agg.total_input() == 100


# ---------------------------------------------------------------------------
# reset()
# ---------------------------------------------------------------------------


def test_reset_clears_all():
    agg = LLMUsageAggregator()
    agg.record(100, 50, label="step1")
    agg.record(200, 100)
    agg.reset()
    assert agg.call_count() == 0
    assert agg.total_tokens() == 0
    assert agg.labels() == []
    assert len(agg.samples()) == 0


def test_reset_then_record():
    agg = LLMUsageAggregator()
    agg.record(100, 50)
    agg.reset()
    agg.record(10, 5)
    assert agg.total_input() == 10
    assert agg.call_count() == 1


# ---------------------------------------------------------------------------
# repr
# ---------------------------------------------------------------------------


def test_repr_with_data():
    agg = LLMUsageAggregator()
    agg.record(100, 50)
    r = repr(agg)
    assert "calls=1" in r
    assert "total_tokens=150" in r
