"""
Load SSE trading calendar from Tushare and output two CSVs:
  - canlendar.csv            : all trading days
  - fundamental_canlendar.csv: calendar quarter-end dates (Mar 31 / Jun 30 / Sep 30 / Dec 31)
"""

import os
import csv
from datetime import date, timedelta

import tushare as ts
from dotenv import load_dotenv

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(__file__)          # .../toolkits/production
ENV_PATH = os.path.join(BASE_DIR, "..", ".env")  # .../toolkits/.env
CALENDAR_CSV = os.path.join(BASE_DIR, "canlendar.csv")
FUNDAMENTAL_CSV = os.path.join(BASE_DIR, "fundamental_canlendar.csv")

# ── Load token ─────────────────────────────────────────────────────────────
load_dotenv(ENV_PATH)
token = os.getenv("TUSHARE_API")
pro = ts.pro_api(token)

def load_calendars():
    """Fetch and write both calendar CSV files.  Called automatically on
    ``import toolkits.production`` (guarded by ``@daily_run`` so it runs at
    most once per day)."""
    df = pro.trade_cal(
        exchange="SSE",
        is_open="1",
        start_date="19900101",
        end_date=(date.today() - timedelta(days=1)).strftime("%Y%m%d"),
        fields="cal_date",
    )

    trading_days = sorted(df["cal_date"].tolist())  # e.g. ["20071228", "20080102", ...]

    # ── Write full calendar ────────────────────────────────────────────────
    with open(CALENDAR_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["TradingDay"])
        for d in trading_days:
            writer.writerow([d])

    print(f"[canlendar.csv] {len(trading_days)} trading days written.")

    # ── Derive years from the data ─────────────────────────────────────────
    if trading_days:
        first_year = int(trading_days[0][:4])
        last_year = int(trading_days[-1][:4])
    else:
        first_year = last_year = date.today().year

    # ── Generate quarter-end dates (calendar dates, NOT mapped to trading days)
    yesterday_str = (date.today() - timedelta(days=1)).strftime("%Y%m%d")
    quarter_ends = []
    for y in range(first_year, last_year + 1):
        for d in ("0331", "0630", "0930", "1231"):
            q_end = f"{y}{d}"
            if q_end <= yesterday_str:
                quarter_ends.append(q_end)

    # ── Write fundamental calendar ─────────────────────────────────────────
    with open(FUNDAMENTAL_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["TradingDay"])
        for d in quarter_ends:
            writer.writerow([d])

    print(f"[fundamental_canlendar.csv] {len(quarter_ends)} quarter-end dates written.")


# ── Standalone execution ────────────────────────────────────────────────────
if __name__ == "__main__":
    load_calendars()
