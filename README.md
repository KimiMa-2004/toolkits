## Toolkit – Python Utility Collection

**Toolkit** is a small collection of self-contained Python utilities that you can vendor into any project or install as a package.  
Currently it contains four focused modules:

- ⏱ **`timer`**: Lightweight timing helper for benchmarking code blocks.
- 📝 **`logger`**: Opinionated wrapper around `logging` with console/file output and `.env` support.
- ✅ **`tasklog`**: Daily task execution tracker that prevents duplicate runs and records status in JSON.
- 🔧 **`production`**: Abstract data pipeline base classes for writing ETL-style data production scripts.

Each submodule has its own `README.md` with detailed usage and examples.

### Modules

- **`timer`** (`toolkits.timer`)
  - Context-manager and manual timer with units `ns`, `us`, `ms`, `s`.
  - Great for quick performance checks.

- **`logger`** (`toolkits.logger`)
  - `get_logger(...)` to log to console and/or file.
  - Configurable via environment variables `LOG_LEVEL` and `LOGGER_DIR` (supports `.env` through `python-dotenv`).

- **`tasklog`** (`toolkits.tasklog`)
  - Decorators and helpers to ensure a task runs at most once per day.
  - Tracks success/failure, timestamps, and optional error info in a JSON file.

- **`production`** (`toolkits.production`)
  - Abstract base classes (`ProductionConstant`, `ProductionTimeseries`, `ProductionTimeseriesIterative`) for building data pipelines.
  - Incremental append support with calendar-aware missing-date detection.
  - Helper `read_constant()` / `read_timeseries()` for reading back stored parquet data.

### Installation

You can either:

- **Vendor** the folders directly into your project (no extra tooling), or
- Turn this repo into a package (e.g. `pip install -e .`) and import via `toolkits.*`.

See `requirements.txt` for the full dependency list.

### Basic usage

```python
from toolkits.timer import Timer
from toolkits.logger import get_logger
from toolkits.tasklog import daily_run
from toolkits.production import ProductionTimeseriesIterative

logger = get_logger(name="example", filename="example")

@daily_run(logger=logger)
def daily_job():
    with Timer(unit="ms", message="do_work"):
        # ... your work here ...
        pass

if __name__ == "__main__":
    daily_job()
```

For more details, check:

- `timer/README.md`
- `logger/README.md`
- `tasklog/README.md`
- `production/README.md`