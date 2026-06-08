"""Tests for llm_usage_aggregator.

These tests use only the Python standard library (``unittest``) so they
run with zero third-party dependencies::

    python -m unittest discover -s tests
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

# Support running from a bare checkout (``src/`` layout) without installing the
# package, e.g. ``python -m unittest discover -s tests``.
_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from llm_usage_aggregator import LLMUsageAggregator, UsageSample  # noqa: E402

# ---------------------------------------------------------------------------
# UsageSample
# ---------------------------------------------------------------------------


class UsageSampleTests(unittest.TestCase):
    def test_defaults(self):
        s = UsageSample()
        self.assertEqual(s.input_tokens, 0)
        self.assertEqual(s.output_tokens, 0)
        self.assertEqual(s.cache_read_tokens, 0)
        self.assertEqual(s.cache_write_tokens, 0)
        self.assertIsNone(s.label)

    def test_total_tokens(self):
        s = UsageSample(input_tokens=100, output_tokens=50)
        self.assertEqual(s.total_tokens, 150)

    def test_total_tokens_ignores_cache(self):
        s = UsageSample(
            input_tokens=100,
            output_tokens=50,
            cache_read_tokens=999,
            cache_write_tokens=999,
        )
        self.assertEqual(s.total_tokens, 150)

    def test_to_dict(self):
        s = UsageSample(input_tokens=10, output_tokens=5, label="test")
        d = s.to_dict()
        self.assertEqual(d["input_tokens"], 10)
        self.assertEqual(d["output_tokens"], 5)
        self.assertEqual(d["label"], "test")

    def test_to_dict_keys(self):
        d = UsageSample().to_dict()
        self.assertEqual(
            set(d),
            {
                "input_tokens",
                "output_tokens",
                "cache_read_tokens",
                "cache_write_tokens",
                "label",
            },
        )


# ---------------------------------------------------------------------------
# Empty aggregator
# ---------------------------------------------------------------------------


class EmptyAggregatorTests(unittest.TestCase):
    def setUp(self):
        self.agg = LLMUsageAggregator()

    def test_totals(self):
        self.assertEqual(self.agg.total_input(), 0)
        self.assertEqual(self.agg.total_output(), 0)
        self.assertEqual(self.agg.total_tokens(), 0)
        self.assertEqual(self.agg.call_count(), 0)

    def test_cache(self):
        self.assertEqual(self.agg.total_cache_read(), 0)
        self.assertEqual(self.agg.total_cache_write(), 0)

    def test_averages(self):
        self.assertEqual(self.agg.average_input(), 0.0)
        self.assertEqual(self.agg.average_output(), 0.0)
        self.assertEqual(self.agg.average_total(), 0.0)

    def test_labels(self):
        self.assertEqual(self.agg.labels(), [])

    def test_len(self):
        self.assertEqual(len(self.agg), 0)

    def test_samples_empty(self):
        self.assertEqual(self.agg.samples(), [])

    def test_repr(self):
        r = repr(self.agg)
        self.assertIn("calls=0", r)
        self.assertIn("total_tokens=0", r)

    def test_summary_has_empty_by_label(self):
        s = self.agg.summary()
        self.assertEqual(s["by_label"], {})
        self.assertEqual(s["calls"], 0)
        self.assertEqual(s["total_tokens"], 0)


# ---------------------------------------------------------------------------
# record()
# ---------------------------------------------------------------------------


class RecordTests(unittest.TestCase):
    def test_increments_totals(self):
        agg = LLMUsageAggregator()
        agg.record(100, 50)
        self.assertEqual(agg.total_input(), 100)
        self.assertEqual(agg.total_output(), 50)
        self.assertEqual(agg.total_tokens(), 150)
        self.assertEqual(agg.call_count(), 1)

    def test_multiple(self):
        agg = LLMUsageAggregator()
        agg.record(100, 50)
        agg.record(200, 100)
        self.assertEqual(agg.total_input(), 300)
        self.assertEqual(agg.total_output(), 150)
        self.assertEqual(agg.call_count(), 2)

    def test_cache_tokens(self):
        agg = LLMUsageAggregator()
        agg.record(512, 128, cache_read=256, cache_write=64)
        self.assertEqual(agg.total_cache_read(), 256)
        self.assertEqual(agg.total_cache_write(), 64)

    def test_accumulates_cache(self):
        agg = LLMUsageAggregator()
        agg.record(100, 50, cache_read=10)
        agg.record(200, 100, cache_read=20)
        self.assertEqual(agg.total_cache_read(), 30)

    def test_len(self):
        agg = LLMUsageAggregator()
        agg.record(10, 5)
        agg.record(10, 5)
        self.assertEqual(len(agg), 2)

    def test_coerces_floats_to_int(self):
        # record() casts via int(); a float argument should be truncated.
        agg = LLMUsageAggregator()
        agg.record(100.9, 50.9)
        self.assertEqual(agg.total_input(), 100)
        self.assertEqual(agg.total_output(), 50)
        self.assertIsInstance(agg.total_input(), int)

    def test_zero_tokens(self):
        agg = LLMUsageAggregator()
        agg.record(0, 0)
        self.assertEqual(agg.call_count(), 1)
        self.assertEqual(agg.total_tokens(), 0)


# ---------------------------------------------------------------------------
# record_sample()
# ---------------------------------------------------------------------------


class RecordSampleTests(unittest.TestCase):
    def test_record_sample(self):
        agg = LLMUsageAggregator()
        s = UsageSample(input_tokens=200, output_tokens=100, label="step1")
        agg.record_sample(s)
        self.assertEqual(agg.total_input(), 200)
        self.assertTrue(agg.has_label("step1"))

    def test_deep_copy_isolates_caller(self):
        agg = LLMUsageAggregator()
        s = UsageSample(input_tokens=100, output_tokens=50)
        agg.record_sample(s)
        s.input_tokens = 999
        self.assertEqual(agg.total_input(), 100)

    def test_record_sample_with_cache(self):
        agg = LLMUsageAggregator()
        agg.record_sample(
            UsageSample(
                input_tokens=10,
                output_tokens=5,
                cache_read_tokens=3,
                cache_write_tokens=2,
            )
        )
        self.assertEqual(agg.total_cache_read(), 3)
        self.assertEqual(agg.total_cache_write(), 2)


# ---------------------------------------------------------------------------
# averages
# ---------------------------------------------------------------------------


class AverageTests(unittest.TestCase):
    def test_average_input(self):
        agg = LLMUsageAggregator()
        agg.record(100, 50)
        agg.record(200, 50)
        self.assertAlmostEqual(agg.average_input(), 150.0)

    def test_average_output(self):
        agg = LLMUsageAggregator()
        agg.record(100, 40)
        agg.record(100, 60)
        self.assertAlmostEqual(agg.average_output(), 50.0)

    def test_average_total(self):
        agg = LLMUsageAggregator()
        agg.record(100, 50)  # 150
        agg.record(200, 100)  # 300
        self.assertAlmostEqual(agg.average_total(), 225.0)

    def test_averages_return_float(self):
        agg = LLMUsageAggregator()
        agg.record(10, 5)
        self.assertIsInstance(agg.average_input(), float)
        self.assertIsInstance(agg.average_output(), float)
        self.assertIsInstance(agg.average_total(), float)


# ---------------------------------------------------------------------------
# labels
# ---------------------------------------------------------------------------


class LabelTests(unittest.TestCase):
    def test_label_creates_bucket(self):
        agg = LLMUsageAggregator()
        agg.record(100, 50, label="step1")
        self.assertTrue(agg.has_label("step1"))

    def test_labels_sorted(self):
        agg = LLMUsageAggregator()
        agg.record(1, 1, label="z")
        agg.record(1, 1, label="a")
        agg.record(1, 1, label="m")
        self.assertEqual(agg.labels(), ["a", "m", "z"])

    def test_label_accumulates(self):
        agg = LLMUsageAggregator()
        agg.record(100, 50, label="search")
        agg.record(200, 100, label="search")
        lb = agg.by_label("search")
        self.assertEqual(lb["calls"], 2)
        self.assertEqual(lb["input_tokens"], 300)
        self.assertEqual(lb["output_tokens"], 150)

    def test_by_label_missing_returns_zeros(self):
        agg = LLMUsageAggregator()
        lb = agg.by_label("nonexistent")
        self.assertEqual(lb["calls"], 0)
        self.assertEqual(lb["total_tokens"], 0)

    def test_by_label_missing_does_not_create_label(self):
        # Querying a missing label must not register it.
        agg = LLMUsageAggregator()
        agg.by_label("ghost")
        self.assertFalse(agg.has_label("ghost"))
        self.assertEqual(agg.labels(), [])

    def test_no_label_not_in_labels(self):
        agg = LLMUsageAggregator()
        agg.record(100, 50)  # no label
        self.assertEqual(agg.labels(), [])

    def test_multiple_labels(self):
        agg = LLMUsageAggregator()
        agg.record(100, 50, label="a")
        agg.record(200, 100, label="b")
        self.assertEqual(set(agg.labels()), {"a", "b"})
        self.assertEqual(agg.by_label("a")["input_tokens"], 100)
        self.assertEqual(agg.by_label("b")["input_tokens"], 200)

    def test_label_total_tokens_in_dict(self):
        agg = LLMUsageAggregator()
        agg.record(100, 50, label="x")
        self.assertEqual(agg.by_label("x")["total_tokens"], 150)

    def test_has_label_false(self):
        agg = LLMUsageAggregator()
        self.assertFalse(agg.has_label("missing"))

    def test_labeled_and_unlabeled_both_in_totals(self):
        # Unlabeled calls still count toward grand totals.
        agg = LLMUsageAggregator()
        agg.record(100, 50, label="a")
        agg.record(200, 100)  # unlabeled
        self.assertEqual(agg.total_input(), 300)
        self.assertEqual(agg.call_count(), 2)
        self.assertEqual(agg.by_label("a")["input_tokens"], 100)


# ---------------------------------------------------------------------------
# summary()
# ---------------------------------------------------------------------------


class SummaryTests(unittest.TestCase):
    def test_keys(self):
        agg = LLMUsageAggregator()
        agg.record(100, 50, label="a")
        s = agg.summary()
        for key in (
            "calls",
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "cache_read_tokens",
            "cache_write_tokens",
            "average_input",
            "average_output",
            "by_label",
        ):
            self.assertIn(key, s)

    def test_by_label(self):
        agg = LLMUsageAggregator()
        agg.record(100, 50, label="step1")
        s = agg.summary()
        self.assertIn("step1", s["by_label"])

    def test_totals(self):
        agg = LLMUsageAggregator()
        agg.record(100, 50)
        s = agg.summary()
        self.assertEqual(s["total_tokens"], 150)
        self.assertEqual(s["calls"], 1)

    def test_by_label_sorted(self):
        agg = LLMUsageAggregator()
        agg.record(1, 1, label="z")
        agg.record(1, 1, label="a")
        self.assertEqual(list(agg.summary()["by_label"]), ["a", "z"])

    def test_summary_is_independent_snapshot(self):
        # Mutating a returned summary must not affect later summaries.
        agg = LLMUsageAggregator()
        agg.record(100, 50, label="a")
        s = agg.summary()
        s["calls"] = 999
        s["by_label"]["a"]["input_tokens"] = 999
        s2 = agg.summary()
        self.assertEqual(s2["calls"], 1)
        self.assertEqual(s2["by_label"]["a"]["input_tokens"], 100)


# ---------------------------------------------------------------------------
# samples()
# ---------------------------------------------------------------------------


class SamplesTests(unittest.TestCase):
    def test_returns_list(self):
        agg = LLMUsageAggregator()
        agg.record(100, 50)
        agg.record(200, 100)
        self.assertEqual(len(agg.samples()), 2)

    def test_are_copies(self):
        agg = LLMUsageAggregator()
        agg.record(100, 50)
        samples = agg.samples()
        samples[0].input_tokens = 999
        self.assertEqual(agg.total_input(), 100)

    def test_list_is_a_copy(self):
        # Appending to the returned list must not change call_count.
        agg = LLMUsageAggregator()
        agg.record(100, 50)
        agg.samples().append(UsageSample(input_tokens=1))
        self.assertEqual(agg.call_count(), 1)

    def test_sample_order_preserved(self):
        agg = LLMUsageAggregator()
        agg.record(1, 0)
        agg.record(2, 0)
        agg.record(3, 0)
        self.assertEqual(
            [s.input_tokens for s in agg.samples()], [1, 2, 3]
        )


# ---------------------------------------------------------------------------
# reset()
# ---------------------------------------------------------------------------


class ResetTests(unittest.TestCase):
    def test_clears_all(self):
        agg = LLMUsageAggregator()
        agg.record(100, 50, label="step1")
        agg.record(200, 100)
        agg.reset()
        self.assertEqual(agg.call_count(), 0)
        self.assertEqual(agg.total_tokens(), 0)
        self.assertEqual(agg.labels(), [])
        self.assertEqual(len(agg.samples()), 0)

    def test_then_record(self):
        agg = LLMUsageAggregator()
        agg.record(100, 50)
        agg.reset()
        agg.record(10, 5)
        self.assertEqual(agg.total_input(), 10)
        self.assertEqual(agg.call_count(), 1)

    def test_clears_cache_totals(self):
        agg = LLMUsageAggregator()
        agg.record(10, 5, cache_read=3, cache_write=2)
        agg.reset()
        self.assertEqual(agg.total_cache_read(), 0)
        self.assertEqual(agg.total_cache_write(), 0)


# ---------------------------------------------------------------------------
# repr
# ---------------------------------------------------------------------------


class ReprTests(unittest.TestCase):
    def test_with_data(self):
        agg = LLMUsageAggregator()
        agg.record(100, 50)
        r = repr(agg)
        self.assertIn("calls=1", r)
        self.assertIn("total_tokens=150", r)


# ---------------------------------------------------------------------------
# End-to-end matching the README example
# ---------------------------------------------------------------------------


class ReadmeExampleTests(unittest.TestCase):
    def test_readme_walkthrough(self):
        agg = LLMUsageAggregator()
        agg.record(512, 128, label="search")
        agg.record(1024, 256, cache_read=512, label="summarise")
        agg.record(256, 64)  # no label

        self.assertEqual(agg.total_tokens(), 2240)
        self.assertEqual(agg.call_count(), 3)
        self.assertAlmostEqual(agg.average_input(), 1792 / 3)

        search = agg.by_label("search")
        self.assertEqual(search["calls"], 1)
        self.assertEqual(search["input_tokens"], 512)

        summary = agg.summary()
        self.assertEqual(summary["cache_read_tokens"], 512)
        self.assertEqual(set(summary["by_label"]), {"search", "summarise"})


if __name__ == "__main__":
    unittest.main()
