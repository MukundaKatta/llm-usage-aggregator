# llm-usage-aggregator

Aggregate token usage statistics across multiple LLM API calls. Track cumulative input/output/cache token counts, optionally broken down by label.

## Install

```bash
pip install llm-usage-aggregator
```

## Usage

```python
from llm_usage_aggregator import LLMUsageAggregator

agg = LLMUsageAggregator()

agg.record(512, 128, label="search")
agg.record(1024, 256, cache_read=512, label="summarise")
agg.record(256, 64)  # no label

print(agg.total_tokens())       # 2240
print(agg.call_count())         # 3
print(agg.average_input())      # ~597.3
print(agg.by_label("search"))   # {"calls": 1, "input_tokens": 512, ...}
print(agg.summary())            # full breakdown with by_label
```

## Methods

| Method | Description |
|--------|-------------|
| `.record(input, output, *, cache_read, cache_write, label)` | Record one call |
| `.record_sample(sample)` | Record a `UsageSample` |
| `.total_input()` | Total input tokens |
| `.total_output()` | Total output tokens |
| `.total_cache_read()` | Total cache-read tokens |
| `.total_cache_write()` | Total cache-write tokens |
| `.total_tokens()` | Total input + output |
| `.call_count()` | Number of calls recorded |
| `.average_input()` | Average input tokens per call |
| `.average_output()` | Average output tokens per call |
| `.average_total()` | Average total tokens per call |
| `.labels()` | Sorted list of labels seen |
| `.has_label(label)` | True if label has been recorded |
| `.by_label(label)` | Aggregated dict for one label |
| `.summary()` | Full breakdown dict |
| `.samples()` | Copy of all recorded `UsageSample` objects |
| `.reset()` | Clear all data |

## Development

The package is fully type-hinted and ships a `py.typed` marker, so type
checkers (mypy, pyright) pick up its types automatically when it is installed.

### Running the tests

The test suite uses only the Python standard library (`unittest`) — no
third-party packages are required to run it. From the repository root:

```bash
python -m unittest discover -s tests
```

### Linting

```bash
pip install -e ".[dev]"
ruff check src tests
```

## License

MIT
