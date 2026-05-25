"""Aggregate token usage statistics across multiple LLM API calls.

Track cumulative input/output/cache token counts across many model calls,
optionally broken down by label (model name, step, feature, etc.).

Example::

    from llm_usage_aggregator import LLMUsageAggregator

    agg = LLMUsageAggregator()
    agg.record(512, 128, label="search")
    agg.record(1024, 256, cache_read=512, label="summarise")

    print(agg.total_tokens())    # 1920
    print(agg.call_count())      # 2
    print(agg.summary())         # full breakdown
    print(agg.by_label("search")) # label-scoped totals
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any


@dataclass
class UsageSample:
    """A single LLM call's token counts.

    Attributes:
        input_tokens:       Tokens in the prompt.
        output_tokens:      Tokens in the completion.
        cache_read_tokens:  Tokens served from the prompt cache.
        cache_write_tokens: Tokens written to the prompt cache.
        label:              Optional grouping label.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    label: str | None = None

    @property
    def total_tokens(self) -> int:
        """Sum of input and output tokens."""
        return self.input_tokens + self.output_tokens

    def to_dict(self) -> dict[str, Any]:
        """Return sample as a plain dict."""
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "label": self.label,
        }


@dataclass
class _LabelBucket:
    """Accumulated totals for one label."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def add(self, sample: UsageSample) -> None:
        self.calls += 1
        self.input_tokens += sample.input_tokens
        self.output_tokens += sample.output_tokens
        self.cache_read_tokens += sample.cache_read_tokens
        self.cache_write_tokens += sample.cache_write_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "total_tokens": self.input_tokens + self.output_tokens,
        }


class LLMUsageAggregator:
    """Aggregate token usage across multiple LLM calls.

    Example::

        agg = LLMUsageAggregator()
        agg.record(512, 128)
        agg.record(1024, 256, cache_read=512, label="stage2")
        print(agg.summary())
    """

    def __init__(self) -> None:
        self._total = _LabelBucket()
        self._by_label: dict[str, _LabelBucket] = {}
        self._samples: list[UsageSample] = []

    # ------------------------------------------------------------------
    # Record
    # ------------------------------------------------------------------

    def record(
        self,
        input_tokens: int,
        output_tokens: int,
        *,
        cache_read: int = 0,
        cache_write: int = 0,
        label: str | None = None,
    ) -> None:
        """Record token counts for one LLM call.

        Args:
            input_tokens:  Prompt tokens consumed.
            output_tokens: Completion tokens generated.
            cache_read:    Tokens served from cache (default 0).
            cache_write:   Tokens written to cache (default 0).
            label:         Optional grouping label.
        """
        sample = UsageSample(
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
            cache_read_tokens=int(cache_read),
            cache_write_tokens=int(cache_write),
            label=label,
        )
        self._add_sample(sample)

    def record_sample(self, sample: UsageSample) -> None:
        """Record a pre-built :class:`UsageSample`.

        Args:
            sample: Sample to add.
        """
        self._add_sample(sample)

    # ------------------------------------------------------------------
    # Totals
    # ------------------------------------------------------------------

    def total_input(self) -> int:
        """Total input tokens across all recorded calls."""
        return self._total.input_tokens

    def total_output(self) -> int:
        """Total output tokens across all recorded calls."""
        return self._total.output_tokens

    def total_cache_read(self) -> int:
        """Total cache-read tokens across all recorded calls."""
        return self._total.cache_read_tokens

    def total_cache_write(self) -> int:
        """Total cache-write tokens across all recorded calls."""
        return self._total.cache_write_tokens

    def total_tokens(self) -> int:
        """Total input + output tokens across all recorded calls."""
        return self._total.input_tokens + self._total.output_tokens

    def call_count(self) -> int:
        """Number of calls recorded."""
        return self._total.calls

    # ------------------------------------------------------------------
    # Averages
    # ------------------------------------------------------------------

    def average_input(self) -> float:
        """Average input tokens per call, or ``0.0`` if no calls recorded."""
        if self._total.calls == 0:
            return 0.0
        return self._total.input_tokens / self._total.calls

    def average_output(self) -> float:
        """Average output tokens per call, or ``0.0`` if no calls recorded."""
        if self._total.calls == 0:
            return 0.0
        return self._total.output_tokens / self._total.calls

    def average_total(self) -> float:
        """Average total tokens per call, or ``0.0`` if no calls recorded."""
        if self._total.calls == 0:
            return 0.0
        return self.total_tokens() / self._total.calls

    # ------------------------------------------------------------------
    # Labels
    # ------------------------------------------------------------------

    def labels(self) -> list[str]:
        """Sorted list of distinct labels that have been recorded."""
        return sorted(self._by_label)

    def by_label(self, label: str) -> dict[str, Any]:
        """Return aggregated totals for one label.

        Returns an all-zero dict if *label* has not been recorded.
        """
        bucket = self._by_label.get(label)
        if bucket is None:
            return _LabelBucket().to_dict()
        return bucket.to_dict()

    def has_label(self, label: str) -> bool:
        """``True`` if any calls with *label* have been recorded."""
        return label in self._by_label

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        """Return a comprehensive usage summary.

        Returns:
            Dict with ``calls``, ``input_tokens``, ``output_tokens``,
            ``cache_read_tokens``, ``cache_write_tokens``,
            ``total_tokens``, ``average_input``, ``average_output``, and
            ``by_label`` (a nested dict keyed by label).
        """
        result = self._total.to_dict()
        result["average_input"] = self.average_input()
        result["average_output"] = self.average_output()
        result["by_label"] = {
            lbl: bucket.to_dict()
            for lbl, bucket in sorted(self._by_label.items())
        }
        return result

    def samples(self) -> list[UsageSample]:
        """Return a copy of all recorded :class:`UsageSample` objects."""
        return list(self._samples)

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Clear all recorded data."""
        self._total = _LabelBucket()
        self._by_label.clear()
        self._samples.clear()

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self.call_count()

    def __repr__(self) -> str:
        return (
            f"LLMUsageAggregator(calls={self.call_count()}, "
            f"total_tokens={self.total_tokens()})"
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _add_sample(self, sample: UsageSample) -> None:
        self._samples.append(deepcopy(sample))
        self._total.add(sample)
        if sample.label is not None:
            if sample.label not in self._by_label:
                self._by_label[sample.label] = _LabelBucket()
            self._by_label[sample.label].add(sample)
