# 🔧 Production (`toolkits.production`)

A set of abstract base classes and helpers for building **ETL data pipelines** that produce parquet datasets. Designed for incremental append workflows with calendar-aware missing-date logic.

## 📦 Modules

| File | Purpose |
|---|---|
| `production.py` | Abstract base classes: `ProductionConstant`, `ProductionTimeseries`, `ProductionTimeseriesIterative` |
| `read.py` | Read-back helpers: `read_constant()`, `read_timeseries()` |
| `load_canlendar.py` | Fetches SSE trading calendar and quarter-end dates from Tushare, outputs `canlendar.csv` and `fundamental_canlendar.csv` |

## 📅 Calendar auto-load

On `import toolkits.production`, the trading calendar CSVs are refreshed automatically (at most **once per day**, guarded by `@daily_run` from `toolkits.tasklog`). Requires a Tushare API token in `.env`:

```env
TUSHARE_API=your_token_here
DATA_ROOT=./data
```

## 🏗 Base classes

### 🗂 `ProductionConstant`

For one-shot datasets that don't change over time (e.g. stock list, industry mapping).

```python
import pandas as pd
from toolkits.production import ProductionConstant

class StockList(ProductionConstant):
    def _load_data(self) -> pd.DataFrame:
        # fetch / build your DataFrame
        return pd.DataFrame({...})

StockList("reference", "stock_list.parquet").run()
```

### 📈 `ProductionTimeseries`

For time-series data with incremental append. It compares existing dates in the parquet file against a trading calendar, and only fetches/merges missing dates.

```python
from toolkits.production import ProductionTimeseries

class DailyPrices(ProductionTimeseries):
    def _append_data(self) -> pd.DataFrame:
        # self.missing_date is a list[date] of dates to fetch
        # return a DataFrame for those dates
        ...
```

### 🔄 `ProductionTimeseriesIterative`

Same as `ProductionTimeseries`, but processes each missing date **one at a time** (useful for rate-limited APIs). Subclass `_append_data_date(d: date)` instead of `_append_data()`.

```python
from toolkits.production import ProductionTimeseriesIterative

class DailyFinance(ProductionTimeseriesIterative):
    def _append_data_date(self, d: date) -> pd.DataFrame:
        # fetch data for a single date
        ...
```

## 📖 Reading data back

```python
from toolkits.production import read_constant, read_timeseries

# Read a constant dataset
df = read_constant("reference", "stock_list.parquet", mode="pandas")

# Read a time-series slice
df = read_timeseries(
    "market", "daily_prices.parquet",
    start="2024-01-01", end="2024-03-31",
    mode="polars", date_col="TradingDay",
    lazy=True,  # returns LazyFrame (polars only)
)
```

Modes: `"pandas"` (DataFrame), `"polars"` (DataFrame or LazyFrame), `"duckdb"` (registered table).

## 🗂 File layout

```
production/
├── __init__.py            # auto-loads calendars, exports run_production()
├── production.py          # ProductionConstant / ProductionTimeseries / ProductionTimeseriesIterative
├── read.py                # read_constant() / read_timeseries()
├── load_canlendar.py      # load_calendars() -- Tushare -> CSV
├── canlendar.csv          # auto-generated
└── fundamental_canlendar.csv  # auto-generated